"""Hierarchical Looped Hex-CNN + Entity-Transformer + Macro GRU + Pointer Policy (~1.35M params).

Phase 1.5 / Phase 2 upgraded architecture:
  - Looped Hexagonal Map Encoder: 33-plane stem -> 7 weight-tied recurrent passes
    of (d=1 + d=2) 3x3 cylindrical/flat Conv2d blocks (96 channels, 22-hex radius
    = full 44x26 Duel map receptive field) with FP32 GroupNorm for RDNA2 FP16 AMP.
  - City (15-d) & Unit (14-d) encoders grounded with local 96-d map features.
  - Entity interactions: 3 Transformer Encoder layers (width 128, 4 heads).
  - Turn-Level Macro GRU (width 128, FP32): updates its hidden state only on
    turn transitions (`turn_tick`) so strategic memory spans dozens of turns
    without being diluted by intra-turn micro-actions.
  - Factorized hierarchical pointer head: scores every legal action by combining
    state-conditioned action-kind logits with entity- and target-hex-conditioned
    candidate logits (exact FP32 Categorical distribution over variable-length legal sets).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from civvis_rl import (
    ACTION_FEATURE_WIDTH,
    ACTION_KINDS,
    CHOICE_BUCKETS,
    CHOICE_EXTRA_DIM,
    CITY_FEATURE_DIM,
    GLOBAL_DIM,
    KIND_TO_INDEX,
    PLANES,
    UNIT_FEATURE_DIM,
)

NUM_PLANES = len(PLANES)  # 33
NUM_KINDS = len(ACTION_KINDS)  # 88
ENT_FEAT_DIM = max(UNIT_FEATURE_DIM, CITY_FEATURE_DIM)  # 15
END_TURN_KIND_IDX = KIND_TO_INDEX["end_turn"]

# Reversible / re-selectable action kinds that remain legal immediately after
# being executed on the same turn and cause pointless intra-turn undo loops
# (e.g. toggling link_units/unlink_units or re-clicking produce 40x/turn).
_SAME_TURN_ONCE_KINDS = frozenset(
    KIND_TO_INDEX[k]
    for k in (
        "research",
        "civic",
        "produce",
        "government",
        "slot_policy",
        "unslot_policy",
        "link_units",
        "unlink_units",
        "demand_gold",
        "denounce",
        "propose_deal",
    )
    if k in KIND_TO_INDEX
)
_LINK_KINDS = frozenset(
    KIND_TO_INDEX[k] for k in ("link_units", "unlink_units") if k in KIND_TO_INDEX
)
_POLICY_KINDS = frozenset(
    KIND_TO_INDEX[k] for k in ("slot_policy", "unslot_policy") if k in KIND_TO_INDEX
)
_UNSLOT_POLICY_KIND = KIND_TO_INDEX.get("unslot_policy", -1)
_PRODUCE_KIND = KIND_TO_INDEX.get("produce", -1)


class TurnCycleGuard:
    """Prevents pure same-turn undo/re-select loops, busy-city production
    thrashing, and cross-turn policy unslot/slot churn without encoding any
    strategic heuristics. Every action remains legal when appropriate, and
    `end_turn` is never masked."""

    def __init__(
        self,
        num_envs: int,
        mask_busy_city_produce: bool = True,
        policy_cooldown_turns: int = 8,
    ):
        self.num_envs = num_envs
        self.mask_busy_city_produce = mask_busy_city_produce
        self.policy_cooldown_turns = policy_cooldown_turns
        self._last_turn = [-1] * num_envs
        self._last_policy_turn = [-10_000] * num_envs
        self._seen: List[set[Tuple[int, int]]] = [set() for _ in range(num_envs)]

    def reset_env(self, env_idx: int) -> None:
        self._last_turn[env_idx] = -1
        self._last_policy_turn[env_idx] = -10_000
        self._seen[env_idx].clear()

    def filter_legal(
        self,
        env_idx: int,
        turn: int,
        legal: Dict[str, Any],
        obs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if turn != self._last_turn[env_idx]:
            self._last_turn[env_idx] = turn
            self._seen[env_idx].clear()
        seen = self._seen[env_idx]
        n = int(legal["count"])
        if n <= 1:
            return legal

        busy_cities: set[int] = set()
        if self.mask_busy_city_produce and obs is not None:
            c_ids = obs.get("city_ids")
            c_feats = obs.get("city_features")
            if c_ids is not None and c_feats is not None and len(c_ids) > 0:
                for j in range(len(c_ids)):
                    if float(c_feats[j, 7]) > 0.5:
                        busy_cities.add(int(c_ids[j]))

        on_policy_cooldown = (
            self.policy_cooldown_turns > 0
            and (turn - self._last_policy_turn[env_idx]) < self.policy_cooldown_turns
        )

        if not seen and not busy_cities and not on_policy_cooldown:
            return legal

        kinds = legal["kinds"]
        eids = legal["entity_ids"]
        keep = np.ones(n, dtype=np.bool_)
        for i in range(n):
            k = int(kinds[i])
            eid = int(eids[i])
            if k == _PRODUCE_KIND and eid in busy_cities:
                keep[i] = False
            elif on_policy_cooldown and k == _UNSLOT_POLICY_KIND:
                keep[i] = False
            elif k in _SAME_TURN_ONCE_KINDS and (k, eid) in seen:
                keep[i] = False
        if keep.all() or not keep.any():
            return legal
        idx = np.flatnonzero(keep)
        feats = legal["features"]
        c_ids = legal.get("choice_ids")
        c_ext = legal.get("choice_extras")
        c_toks = legal.get("choice_tokens")
        # Store original local indices so env.step(orig_idx) receives the exact Rust index.
        return {
            "count": int(len(idx)),
            "kinds": kinds[idx],
            "kind_mask": legal["kind_mask"],
            "features": feats[idx] if feats is not None else None,
            "entity_types": legal["entity_types"][idx],
            "entity_ids": eids[idx],
            "targets": legal["targets"][idx],
            "choice_ids": c_ids[idx] if c_ids is not None else None,
            "choice_extras": c_ext[idx] if c_ext is not None else None,
            "choice_tokens": [c_toks[int(i)] for i in idx] if c_toks is not None else None,
            "end_turn_idx": int(np.flatnonzero(kinds[idx] == END_TURN_KIND_IDX)[0])
            if np.any(kinds[idx] == END_TURN_KIND_IDX)
            else -1,
            "_orig_indices": idx,
        }

    def record_action(self, env_idx: int, legal_filtered: Dict[str, Any], chosen_pos: int) -> int:
        """Record the chosen action and return the original Rust `action_idx`."""
        n = int(legal_filtered["count"])
        if n == 0:
            return 0
        k = int(legal_filtered["kinds"][chosen_pos])
        eid = int(legal_filtered["entity_ids"][chosen_pos])
        if k in _SAME_TURN_ONCE_KINDS:
            self._seen[env_idx].add((k, eid))
            if k in _LINK_KINDS:
                for lk in _LINK_KINDS:
                    self._seen[env_idx].add((lk, eid))
            elif k in _POLICY_KINDS:
                self._last_policy_turn[env_idx] = self._last_turn[env_idx]
                for pk in _POLICY_KINDS:
                    self._seen[env_idx].add((pk, eid))
        orig = legal_filtered.get("_orig_indices")
        if orig is not None:
            return int(orig[chosen_pos])
        return int(chosen_pos)


def merge_batched_decisions(batches: List["BatchedDecision"]) -> "BatchedDecision":
    """Fuse multiple `BatchedDecision` snapshots into one large GPU batch so
    minibatches run in a single wide GPU kernel pass."""
    if len(batches) == 1:
        return batches[0]
    h = batches[0].height
    w = batches[0].width
    wraps = batches[0].wraps_east_west
    max_l = max(b.ent_types.shape[1] for b in batches)

    def _pad_l(t: torch.Tensor, pad_val: Any) -> torch.Tensor:
        cur_l = t.shape[1]
        if cur_l == max_l:
            return t
        pad_shape = list(t.shape)
        pad_shape[1] = max_l - cur_l
        pad = torch.full(pad_shape, pad_val, dtype=t.dtype, device=t.device)
        return torch.cat([t, pad], dim=1)

    ent_types = torch.cat([_pad_l(b.ent_types, 0) for b in batches], dim=0)
    ent_feats = torch.cat([_pad_l(b.ent_feats, 0.0) for b in batches], dim=0)
    ent_cols = torch.cat([_pad_l(b.ent_cols, 0) for b in batches], dim=0)
    ent_rows = torch.cat([_pad_l(b.ent_rows, 0) for b in batches], dim=0)
    ent_pad_mask = torch.cat([_pad_l(b.ent_pad_mask, True) for b in batches], dim=0)

    env_offsets = []
    offset = 0
    cand_counts: List[int] = []
    for b in batches:
        env_offsets.append(b.cand_env_idx + offset)
        offset += b.batch_size
        cand_counts.extend(b.cand_counts)

    return BatchedDecision(
        planes=torch.cat([b.planes for b in batches], dim=0),
        globals=torch.cat([b.globals for b in batches], dim=0),
        ent_types=ent_types,
        ent_feats=ent_feats,
        ent_cols=ent_cols,
        ent_rows=ent_rows,
        ent_pad_mask=ent_pad_mask,
        cand_features=torch.cat([b.cand_features for b in batches], dim=0),
        cand_kinds=torch.cat([b.cand_kinds for b in batches], dim=0),
        cand_env_idx=torch.cat(env_offsets, dim=0),
        cand_ent_slot=torch.cat([b.cand_ent_slot for b in batches], dim=0),
        cand_target_col=torch.cat([b.cand_target_col for b in batches], dim=0),
        cand_target_row=torch.cat([b.cand_target_row for b in batches], dim=0),
        cand_has_target=torch.cat([b.cand_has_target for b in batches], dim=0),
        cand_choice_ids=torch.cat([b.cand_choice_ids for b in batches], dim=0),
        cand_choice_extras=torch.cat([b.cand_choice_extras for b in batches], dim=0),
        cand_counts=cand_counts,
        batch_size=offset,
        height=h,
        width=w,
        wraps_east_west=wraps,
    )


def _ortho_init(module: nn.Module, gain: float = 1.0) -> None:
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def _pad_spatial(x: torch.Tensor, pad: int, wraps_east_west: bool) -> torch.Tensor:
    if wraps_east_west:
        h = F.pad(x, (pad, pad, 0, 0), mode="circular")
        return F.pad(h, (0, 0, pad, pad), mode="constant", value=0.0)
    return F.pad(x, (pad, pad, pad, pad), mode="constant", value=0.0)


def _dilated2_conv3x3(
    x: torch.Tensor,
    conv: nn.Conv2d,
    wraps_east_west: bool,
) -> torch.Tensor:
    """Exact 3x3 `dilation=2` convolution implemented via 2x2 phase-subgrid batch
    folding + standard `dilation=1` Conv2d.

    Mathematically identical to `Conv2d(..., kernel_size=3, dilation=2)` while
    avoiding MIOpen's 40x slow fallback for `dilation=2` on AMD RDNA2 (`gfx1030`).
    """
    B, C, H, W = x.shape
    p = _pad_spatial(x, 2, wraps_east_west)
    pad_h = H & 1
    pad_w = W & 1
    if pad_h or pad_w:
        p = F.pad(p, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
    H2 = H + pad_h
    W2 = W + pad_w

    s00 = p[:, :, 0::2, 0::2]
    s01 = p[:, :, 0::2, 1::2]
    s10 = p[:, :, 1::2, 0::2]
    s11 = p[:, :, 1::2, 1::2]
    out = conv(torch.cat([s00, s01, s10, s11], dim=0))
    o00, o01, o10, o11 = out.chunk(4, dim=0)

    # Interleave back without in-place autograd issues via stack + reshape
    even_rows = torch.stack([o00, o01], dim=4).reshape(B, out.shape[1], H2 // 2, W2)
    odd_rows = torch.stack([o10, o11], dim=4).reshape(B, out.shape[1], H2 // 2, W2)
    y = torch.stack([even_rows, odd_rows], dim=3).reshape(B, out.shape[1], H2, W2)
    if pad_h or pad_w:
        y = y[:, :, :H, :W]
    return y


class FP32GroupNorm(nn.GroupNorm):
    """GroupNorm evaluated in FP32 for numerical stability under RDNA2 FP16 AMP."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.float32:
            return F.group_norm(
                x.float(),
                self.num_groups,
                self.weight.float() if self.weight is not None else None,
                self.bias.float() if self.bias is not None else None,
                self.eps,
            ).to(x.dtype)
        return super().forward(x)


class LoopedHexMapEncoder(nn.Module):
    """Weight-tied Looped Cylindrical/Flat Hex-CNN (`C=96`, `K=7` loops of d=1 + d=2).

    Each recurrent pass combines a 3x3 d=1 local-hex conv and a 3x3 d=2 dilated
    conv (radius +3 per pass). With a d=1 stem + K=7 loops, the receptive field
    radius reaches `1 + 7*3 = 22` hexes (45-hex diameter — covering a full
    44x26 Duel map in one forward pass while using only ~220k parameters).
    """

    def __init__(
        self,
        in_planes: int = NUM_PLANES,
        channels: int = 96,
        global_out: int = 128,
        num_loops: int = 7,
    ):
        super().__init__()
        self.in_planes = in_planes
        self.channels = channels
        self.num_loops = num_loops

        self.stem_conv = nn.Conv2d(in_planes, channels, kernel_size=3, padding=0, bias=False)
        self.stem_norm = FP32GroupNorm(num_groups=8, num_channels=channels)

        # Weight-tied recurrent block: d=1 + exact d=2 (via 2x2 subgrid d=1) residual pass
        self.loop_conv1 = nn.Conv2d(channels, channels, kernel_size=3, dilation=1, padding=0, bias=False)
        self.loop_norm1 = FP32GroupNorm(num_groups=8, num_channels=channels)
        self.loop_conv2 = nn.Conv2d(channels, channels, kernel_size=3, dilation=1, padding=0, bias=False)
        self.loop_norm2 = FP32GroupNorm(num_groups=8, num_channels=channels)

        # Input injection gate & per-iteration step embedding
        self.step_emb = nn.Parameter(torch.zeros(num_loops, 1, channels, 1, 1))
        self.input_inject = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.res_scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        self.act = nn.SiLU()
        self.pool_proj = nn.Sequential(
            nn.Linear(channels * 2, global_out),
            nn.LayerNorm(global_out),
            nn.SiLU(),
        )

    def forward(
        self,
        planes: torch.Tensor,
        wraps_east_west: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        stem = self.act(self.stem_norm(self.stem_conv(_pad_spatial(planes, 1, wraps_east_west))))
        h = stem
        inj = self.input_inject.to(dtype=h.dtype)
        rscale = self.res_scale.to(dtype=h.dtype)

        for k in range(self.num_loops):
            x = h + inj * stem + self.step_emb[k].to(dtype=h.dtype)
            y = self.act(self.loop_norm1(self.loop_conv1(_pad_spatial(x, 1, wraps_east_west))))
            y = self.act(self.loop_norm2(_dilated2_conv3x3(y, self.loop_conv2, wraps_east_west)))
            h = h + rscale * y

        avg_p = h.mean(dim=(2, 3))
        max_p = h.amax(dim=(2, 3))
        map_emb = self.pool_proj(torch.cat([avg_p, max_p], dim=-1))  # [B, 128]
        return h, map_emb


@dataclass
class BatchedDecision:
    """Packed GPU-ready batch of `B` variable-entity, variable-action decisions."""

    planes: torch.Tensor          # [B, 33, H, W] float32
    globals: torch.Tensor         # [B, 52] float32
    # Entity tokens per batch item (padded to L = 1 + max_entities)
    ent_types: torch.Tensor       # [B, L] long (0=civ, 1=city, 2=unit)
    ent_feats: torch.Tensor       # [B, L, ENT_FEAT_DIM] float32 (zero for civ/pad)
    ent_cols: torch.Tensor        # [B, L] long
    ent_rows: torch.Tensor        # [B, L] long
    ent_pad_mask: torch.Tensor    # [B, L] bool (True = padded/ignored)
    # Flat packed legal candidates across all B envs (total M = sum(N_b))
    cand_features: torch.Tensor   # [M, 136] float32
    cand_kinds: torch.Tensor      # [M] long
    cand_env_idx: torch.Tensor    # [M] long in 0..B-1
    cand_ent_slot: torch.Tensor   # [M] long in 0..L-1 (token slot in entity sequence)
    cand_target_col: torch.Tensor # [M] long
    cand_target_row: torch.Tensor # [M] long
    cand_has_target: torch.Tensor # [M] float32 (0.0 or 1.0)
    cand_choice_ids: torch.Tensor # [M, 2] long (independent deterministic FNV-1a hash buckets)
    cand_choice_extras: torch.Tensor # [M, CHOICE_EXTRA_DIM] float32
    cand_counts: List[int]        # length B
    batch_size: int
    height: int
    width: int
    wraps_east_west: bool = True

    def to(self, device: torch.device) -> "BatchedDecision":
        return BatchedDecision(
            planes=self.planes.to(device, non_blocking=True),
            globals=self.globals.to(device, non_blocking=True),
            ent_types=self.ent_types.to(device, non_blocking=True),
            ent_feats=self.ent_feats.to(device, non_blocking=True),
            ent_cols=self.ent_cols.to(device, non_blocking=True),
            ent_rows=self.ent_rows.to(device, non_blocking=True),
            ent_pad_mask=self.ent_pad_mask.to(device, non_blocking=True),
            cand_features=self.cand_features.to(device, non_blocking=True),
            cand_kinds=self.cand_kinds.to(device, non_blocking=True),
            cand_env_idx=self.cand_env_idx.to(device, non_blocking=True),
            cand_ent_slot=self.cand_ent_slot.to(device, non_blocking=True),
            cand_target_col=self.cand_target_col.to(device, non_blocking=True),
            cand_target_row=self.cand_target_row.to(device, non_blocking=True),
            cand_has_target=self.cand_has_target.to(device, non_blocking=True),
            cand_choice_ids=self.cand_choice_ids.to(device, non_blocking=True),
            cand_choice_extras=self.cand_choice_extras.to(device, non_blocking=True),
            cand_counts=self.cand_counts,
            batch_size=self.batch_size,
            height=self.height,
            width=self.width,
            wraps_east_west=self.wraps_east_west,
        )


def collate_decisions(
    obs_list: List[Dict[str, Any]],
    legal_list: List[Dict[str, Any]],
    device: Optional[torch.device] = None,
) -> BatchedDecision:
    """Pack `B` `(obs, legal)` pairs into dense CPU/GPU tensors with zero candidate padding."""
    B = len(obs_list)
    assert B > 0 and len(legal_list) == B

    h = int(obs_list[0]["height"])
    w = int(obs_list[0]["width"])
    wraps = bool(obs_list[0].get("wraps_east_west", True))

    planes_np = np.stack([o["planes"] for o in obs_list], axis=0)  # [B, 33, H, W]
    globals_np = np.stack([o["global"] for o in obs_list], axis=0)  # [B, 52]

    # Build entity sequence: slot 0 = Civ token, then own cities, then own units.
    max_len = 1 + max(len(o["city_ids"]) + len(o["unit_ids"]) for o in obs_list)
    ent_types = np.zeros((B, max_len), dtype=np.int64)
    ent_feats = np.zeros((B, max_len, ENT_FEAT_DIM), dtype=np.float32)
    ent_cols = np.zeros((B, max_len), dtype=np.int64)
    ent_rows = np.zeros((B, max_len), dtype=np.int64)
    ent_pad_mask = np.ones((B, max_len), dtype=np.bool_)

    # Map (entity_type, entity_id) -> slot per batch item for O(1) action binding.
    cand_feat_chunks: List[np.ndarray] = []
    cand_kind_chunks: List[np.ndarray] = []
    cand_env_chunks: List[np.ndarray] = []
    cand_slot_chunks: List[np.ndarray] = []
    cand_tcol_chunks: List[np.ndarray] = []
    cand_trow_chunks: List[np.ndarray] = []
    cand_thas_chunks: List[np.ndarray] = []
    cand_cid_chunks: List[np.ndarray] = []
    cand_cext_chunks: List[np.ndarray] = []
    cand_counts: List[int] = []

    for b in range(B):
        o = obs_list[b]
        leg = legal_list[b]
        ent_pad_mask[b, 0] = False
        slot_lookup: Dict[Tuple[int, int], int] = {}

        slot = 1
        c_ids = o["city_ids"]
        c_feats = o["city_features"]
        n_cities = len(c_ids)
        if n_cities > 0:
            ent_types[b, slot : slot + n_cities] = 1
            ent_feats[b, slot : slot + n_cities, :CITY_FEATURE_DIM] = c_feats
            ent_cols[b, slot : slot + n_cities] = np.clip(
                np.rint(c_feats[:, 0] * w).astype(np.int64), 0, w - 1
            )
            ent_rows[b, slot : slot + n_cities] = np.clip(
                np.rint(c_feats[:, 1] * h).astype(np.int64), 0, h - 1
            )
            ent_pad_mask[b, slot : slot + n_cities] = False
            for j in range(n_cities):
                slot_lookup[(1, int(c_ids[j]))] = slot + j
            slot += n_cities

        u_ids = o["unit_ids"]
        u_feats = o["unit_features"]
        n_units = len(u_ids)
        if n_units > 0:
            ent_types[b, slot : slot + n_units] = 2
            ent_feats[b, slot : slot + n_units, :UNIT_FEATURE_DIM] = u_feats
            ent_cols[b, slot : slot + n_units] = np.clip(
                np.rint(u_feats[:, 0] * w).astype(np.int64), 0, w - 1
            )
            ent_rows[b, slot : slot + n_units] = np.clip(
                np.rint(u_feats[:, 1] * h).astype(np.int64), 0, h - 1
            )
            ent_pad_mask[b, slot : slot + n_units] = False
            for j in range(n_units):
                slot_lookup[(2, int(u_ids[j]))] = slot + j
            slot += n_units

        n_act = int(leg["count"])
        if n_act == 0:
            # Terminal env placeholder (1 dummy end_turn candidate so segmented ops stay non-empty)
            cand_counts.append(1)
            cand_feat_chunks.append(np.zeros((1, ACTION_FEATURE_WIDTH), dtype=np.float32))
            cand_kind_chunks.append(np.array([END_TURN_KIND_IDX], dtype=np.int64))
            cand_env_chunks.append(np.array([b], dtype=np.int64))
            cand_slot_chunks.append(np.array([0], dtype=np.int64))
            cand_tcol_chunks.append(np.array([0], dtype=np.int64))
            cand_trow_chunks.append(np.array([0], dtype=np.int64))
            cand_thas_chunks.append(np.array([0.0], dtype=np.float32))
            cand_cid_chunks.append(np.zeros((1, 2), dtype=np.int64))
            cand_cext_chunks.append(np.zeros((1, CHOICE_EXTRA_DIM), dtype=np.float32))
            continue

        cand_counts.append(n_act)
        feats = leg["features"]
        if feats is None:
            feats = np.zeros((n_act, ACTION_FEATURE_WIDTH), dtype=np.float32)
        cand_feat_chunks.append(feats)
        cand_kind_chunks.append(leg["kinds"].astype(np.int64, copy=False))
        cand_env_chunks.append(np.full(n_act, b, dtype=np.int64))

        etypes = leg["entity_types"]
        eids = leg["entity_ids"]
        slots = np.zeros(n_act, dtype=np.int64)
        for i in range(n_act):
            et = int(etypes[i])
            if et != 0:
                slots[i] = slot_lookup.get((et, int(eids[i])), 0)
        cand_slot_chunks.append(slots)

        targets = leg["targets"]  # [n_act, 2] axial (q, r), (-1, -1) if none
        tq = targets[:, 0].astype(np.int64)
        tr = targets[:, 1].astype(np.int64)
        has_t = (tq != -1) | (tr != -1)
        # Mirror `hex::canon` + `hex::axial_to_offset` from src/hex.rs:143-160
        raw_col = tq + ((tr - (tr & 1)) >> 1)
        if wraps:
            tcol = np.where(has_t, raw_col % w, 0)
        else:
            tcol = np.where(has_t, np.clip(raw_col, 0, w - 1), 0)
        trow = np.where(has_t, np.clip(tr, 0, h - 1), 0)
        cand_tcol_chunks.append(tcol)
        cand_trow_chunks.append(trow)
        cand_thas_chunks.append(has_t.astype(np.float32))

        c_ids = leg.get("choice_ids")
        if c_ids is None:
            cand_cid_chunks.append(np.zeros((n_act, 2), dtype=np.int64))
        else:
            cand_cid_chunks.append(c_ids.astype(np.int64, copy=False))
        c_ext = leg.get("choice_extras")
        if c_ext is None:
            cand_cext_chunks.append(np.zeros((n_act, CHOICE_EXTRA_DIM), dtype=np.float32))
        else:
            cand_cext_chunks.append(c_ext.astype(np.float32, copy=False))

    batch = BatchedDecision(
        planes=torch.from_numpy(planes_np),
        globals=torch.from_numpy(globals_np),
        ent_types=torch.from_numpy(ent_types),
        ent_feats=torch.from_numpy(ent_feats),
        ent_cols=torch.from_numpy(ent_cols),
        ent_rows=torch.from_numpy(ent_rows),
        ent_pad_mask=torch.from_numpy(ent_pad_mask),
        cand_features=torch.from_numpy(np.concatenate(cand_feat_chunks, axis=0)),
        cand_kinds=torch.from_numpy(np.concatenate(cand_kind_chunks, axis=0)),
        cand_env_idx=torch.from_numpy(np.concatenate(cand_env_chunks, axis=0)),
        cand_ent_slot=torch.from_numpy(np.concatenate(cand_slot_chunks, axis=0)),
        cand_target_col=torch.from_numpy(np.concatenate(cand_tcol_chunks, axis=0)),
        cand_target_row=torch.from_numpy(np.concatenate(cand_trow_chunks, axis=0)),
        cand_has_target=torch.from_numpy(np.concatenate(cand_thas_chunks, axis=0)),
        cand_choice_ids=torch.from_numpy(np.concatenate(cand_cid_chunks, axis=0)),
        cand_choice_extras=torch.from_numpy(np.concatenate(cand_cext_chunks, axis=0)),
        cand_counts=cand_counts,
        batch_size=B,
        height=h,
        width=w,
        wraps_east_west=wraps,
    )
    if device is not None:
        return batch.to(device)
    return batch


def segmented_log_softmax(
    logits: torch.Tensor,
    env_idx: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    """Numerically stable FP32 log-softmax within each env segment `0..batch_size-1`."""
    logits_f = logits.float()
    neg_inf = torch.full((batch_size,), float("-inf"), dtype=torch.float32, device=logits.device)
    seg_max = neg_inf.scatter_reduce(0, env_idx, logits_f, reduce="amax", include_self=True)
    shifted = logits_f - seg_max[env_idx]
    exp_s = torch.exp(shifted)
    seg_sum = torch.zeros((batch_size,), dtype=torch.float32, device=logits.device)
    seg_sum.scatter_add_(0, env_idx, exp_s)
    log_z = torch.log(seg_sum.clamp_min(1e-30))
    return shifted - log_z[env_idx]


def segmented_sample_and_logprob(
    logits: torch.Tensor,
    env_idx: torch.Tensor,
    counts: List[int],
    deterministic: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample (or argmax) one legal action per env from flat segmented `logits`."""
    B = len(counts)
    log_probs_flat = segmented_log_softmax(logits, env_idx, B)
    probs_flat = torch.exp(log_probs_flat)
    neg_p_logp = -(probs_flat * log_probs_flat)
    entropies = torch.zeros((B,), dtype=torch.float32, device=logits.device)
    entropies.scatter_add_(0, env_idx, neg_p_logp)

    actions = torch.empty((B,), dtype=torch.long, device=logits.device)
    chosen_lp = torch.empty((B,), dtype=torch.float32, device=logits.device)
    offset = 0
    for b, n in enumerate(counts):
        seg_lp = log_probs_flat[offset : offset + n]
        if deterministic or n == 1:
            a = torch.argmax(seg_lp)
        else:
            seg_p = probs_flat[offset : offset + n]
            a = torch.multinomial(seg_p, num_samples=1).squeeze(0)
        actions[b] = a
        chosen_lp[b] = seg_lp[a]
        offset += n
    return actions, chosen_lp, entropies


def segmented_evaluate(
    logits: torch.Tensor,
    env_idx: torch.Tensor,
    counts: List[int],
    actions: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact FP32 log_probs and entropies for given local `actions` [B]."""
    B = len(counts)
    log_probs_flat = segmented_log_softmax(logits, env_idx, B)
    probs_flat = torch.exp(log_probs_flat)
    entropies = torch.zeros((B,), dtype=torch.float32, device=logits.device)
    entropies.scatter_add_(0, env_idx, -(probs_flat * log_probs_flat))

    offsets = torch.zeros((B,), dtype=torch.long, device=logits.device)
    if B > 1:
        c = torch.tensor(counts[:-1], dtype=torch.long, device=logits.device)
        offsets[1:] = torch.cumsum(c, dim=0)
    flat_idx = offsets + actions
    return log_probs_flat[flat_idx], entropies


def segmented_top1_acc(
    logits: torch.Tensor,
    env_idx: torch.Tensor,
    counts: List[int],
    targets: torch.Tensor,
) -> float:
    """Fraction of segments where `argmax(seg_logits) == target` (for BC metrics)."""
    B = len(counts)
    if B == 0:
        return 0.0
    logits_f = logits.detach().float()
    correct = 0
    offset = 0
    tgt_list = targets.detach().cpu().tolist()
    for b, n in enumerate(counts):
        seg = logits_f[offset : offset + n]
        if int(torch.argmax(seg).item()) == int(tgt_list[b]):
            correct += 1
        offset += n
    return correct / float(B)


class CivvisPolicyNet(nn.Module):
    """~1.35M parameter Looped Hex-CNN + Entity-Transformer + Macro GRU + Pointer Policy."""

    def __init__(
        self,
        map_channels: int = 96,
        d_model: int = 128,
        nhead: int = 4,
        transformer_layers: int = 3,
        ffn_dim: int = 512,
        num_loops: int = 7,
        end_turn_init_bias: float = 0.5,
        use_choice_embeddings: bool = True,
        choice_buckets: int = CHOICE_BUCKETS,
        choice_extra_dim: int = CHOICE_EXTRA_DIM,
    ):
        super().__init__()
        self.d_model = d_model
        self.map_channels = map_channels
        self.nhead = nhead
        self.transformer_layers = transformer_layers
        self.ffn_dim = ffn_dim
        self.num_loops = num_loops
        self.use_choice_embeddings = use_choice_embeddings
        self.choice_buckets = choice_buckets
        self.choice_extra_dim = choice_extra_dim if use_choice_embeddings else 0

        self.map_encoder = LoopedHexMapEncoder(
            in_planes=NUM_PLANES,
            channels=map_channels,
            global_out=d_model,
            num_loops=num_loops,
        )
        self.global_encoder = nn.Sequential(
            nn.Linear(GLOBAL_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.civ_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

        # Shared MLPs for cities (15-d) and units (14-d), grounded with 96-d local map features
        self.city_encoder = nn.Sequential(
            nn.Linear(CITY_FEATURE_DIM + map_channels, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.unit_encoder = nn.Sequential(
            nn.Linear(UNIT_FEATURE_DIM + map_channels, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.entity_type_emb = nn.Embedding(3, d_model)

        # 3 Transformer layers for entity interactions
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ffn_dim,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            enc_layer,
            num_layers=transformer_layers,
            enable_nested_tensor=False,
        )
        self.tr_norm = nn.LayerNorm(d_model)

        # Turn-level Macro GRU temporal memory (width 128, always run in FP32)
        self.macro_gru = nn.GRUCell(d_model, d_model)

        ctx_dim = d_model * 2  # 256 (civ_ctx + macro_h)

        # Value head
        self.value_head = nn.Sequential(
            nn.Linear(ctx_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

        # Level-1 hierarchical kind head (scores all 88 action kinds from empire+memory context)
        self.kind_head = nn.Sequential(
            nn.Linear(ctx_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, NUM_KINDS),
        )

        # Level-2 legal candidate pointer scorer
        act_in_dim = ACTION_FEATURE_WIDTH + self.choice_extra_dim
        self.action_encoder = nn.Sequential(
            nn.Linear(act_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
        )
        if self.use_choice_embeddings:
            # Two independent deterministic FNV-1a hash embedding tables (0 reserved for empty token)
            self.choice_emb_1 = nn.Embedding(self.choice_buckets, d_model, padding_idx=0)
            self.choice_emb_2 = nn.Embedding(self.choice_buckets, d_model, padding_idx=0)
        else:
            self.choice_emb_1 = None
            self.choice_emb_2 = None
        cand_in = d_model + d_model + map_channels + ctx_dim  # 128+128+96+256 = 608
        self.candidate_head = nn.Sequential(
            nn.Linear(cand_in, 256),
            nn.SiLU(),
            nn.Linear(256, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )

        self._init_weights(end_turn_init_bias)

    def _init_weights(self, end_turn_init_bias: float) -> None:
        self.apply(lambda m: _ortho_init(m, gain=np.sqrt(2.0)))
        if self.choice_emb_1 is not None and self.choice_emb_2 is not None:
            nn.init.normal_(self.choice_emb_1.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.choice_emb_2.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.choice_emb_1.weight[0].zero_()
                self.choice_emb_2.weight[0].zero_()
        _ortho_init(self.value_head[-1], gain=1.0)
        _ortho_init(self.kind_head[-1], gain=0.01)
        _ortho_init(self.candidate_head[-1], gain=0.01)
        with torch.no_grad():
            self.kind_head[-1].bias[END_TURN_KIND_IDX] = end_turn_init_bias

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((batch_size, self.d_model), dtype=torch.float32, device=device)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        batch: BatchedDecision,
        hidden: torch.Tensor,
        turn_tick: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one forward pass.

        Args:
          batch: Packed `BatchedDecision`.
          hidden: `[B, d_model]` FP32 macro GRU hidden state.
          turn_tick: Optional `[B]` bool/float tensor (`True` on new turn / episode start).
            When provided, `macro_gru` only updates rows where `turn_tick` is True;
            when `None`, updates all rows.

        Returns:
          cand_logits: `[M]` FP32 flat legal action logits across the batch
          values: `[B]` FP32 state value estimates
          next_hidden: `[B, d_model]` FP32 updated macro GRU hidden state
        """
        B = batch.batch_size
        map_grid, map_emb = self.map_encoder(batch.planes, wraps_east_west=batch.wraps_east_west)
        glob_emb = self.global_encoder(batch.globals)  # [B, 128]
        civ_tok = self.civ_proj(torch.cat([glob_emb, map_emb], dim=-1))  # [B, 128]

        # Gather local 96-d map features at each entity's hex position: [B, L, 96]
        L = batch.ent_types.shape[1]
        b_idx = torch.arange(B, device=map_grid.device).unsqueeze(1).expand(B, L)
        local_map = map_grid[b_idx, :, batch.ent_rows, batch.ent_cols]  # [B, L, 96]

        city_in = torch.cat([batch.ent_feats[..., :CITY_FEATURE_DIM].to(local_map.dtype), local_map], dim=-1)
        unit_in = torch.cat([batch.ent_feats[..., :UNIT_FEATURE_DIM].to(local_map.dtype), local_map], dim=-1)

        city_tok = self.city_encoder(city_in)
        unit_tok = self.unit_encoder(unit_in)

        is_city = (batch.ent_types == 1).unsqueeze(-1)
        is_unit = (batch.ent_types == 2).unsqueeze(-1)
        tokens = torch.where(is_city, city_tok, torch.where(is_unit, unit_tok, torch.zeros_like(city_tok)))
        tokens[:, 0, :] = civ_tok
        tokens = tokens + self.entity_type_emb(batch.ent_types).to(tokens.dtype)

        # Transformer over [civ, cities..., units...]
        tr_out = self.tr_norm(self.transformer(tokens, src_key_padding_mask=batch.ent_pad_mask))
        civ_ctx = tr_out[:, 0, :]  # [B, 128]

        # Turn-level Macro GRU temporal memory (always FP32 for long-horizon stability)
        with torch.amp.autocast(device_type=civ_ctx.device.type, enabled=False):
            h_f = hidden.float()
            cand_h = self.macro_gru(civ_ctx.float(), h_f)
            if turn_tick is not None:
                tick = turn_tick.to(device=h_f.device, dtype=torch.bool).unsqueeze(-1)
                next_hidden = torch.where(tick, cand_h, h_f)
            else:
                next_hidden = cand_h

        ctx = torch.cat([civ_ctx, next_hidden.to(civ_ctx.dtype)], dim=-1)  # [B, 256]

        values = self.value_head(ctx).squeeze(-1).float()  # [B] FP32
        kind_logits = self.kind_head(ctx)                  # [B, 88]

        # Score all M legal candidates in a single fused pass
        if self.use_choice_embeddings:
            act_in = torch.cat([batch.cand_features, batch.cand_choice_extras], dim=-1)
            act_emb = self.action_encoder(act_in)  # [M, d_model]
            c_emb = self.choice_emb_1(batch.cand_choice_ids[:, 0]) + self.choice_emb_2(
                batch.cand_choice_ids[:, 1]
            )
            act_emb = act_emb + c_emb.to(act_emb.dtype)
        else:
            act_emb = self.action_encoder(batch.cand_features)  # [M, d_model]
        ent_ctx = tr_out[batch.cand_env_idx, batch.cand_ent_slot]  # [M, 128]
        tgt_map = map_grid[batch.cand_env_idx, :, batch.cand_target_row, batch.cand_target_col]  # [M, 96]
        tgt_map = tgt_map * batch.cand_has_target.to(tgt_map.dtype).unsqueeze(-1)
        cand_ctx = ctx[batch.cand_env_idx]  # [M, 256]

        cand_in = torch.cat([act_emb, ent_ctx, tgt_map, cand_ctx], dim=-1)  # [M, 608]
        cand_delta = self.candidate_head(cand_in).squeeze(-1)  # [M]
        cand_kind_bias = kind_logits[batch.cand_env_idx, batch.cand_kinds]  # [M]
        cand_logits = (cand_kind_bias + cand_delta).float()

        return cand_logits, values, next_hidden
