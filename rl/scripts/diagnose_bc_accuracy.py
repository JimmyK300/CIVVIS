"""Diagnostic audit of BC checkpoint accuracy on fresh held-out teacher games.

Records held-out teacher episodes (default seeds 900000+, both seats, same sim
config: moonshot, 100 turns, barbarians ON, vs stock, simultaneous) via the
persistent `ExpertRecorderPool` in small low-RAM waves and measures:
  1. Top-1 overall accuracy, Top-3 overall accuracy, and per-action-kind Top-1
     accuracy (with counts and exact bit-identical candidate collision stats).
  2. Hierarchical split:
     - Right ENTITY (`(entity_type, entity_id)`)
     - Right KIND given right entity
     - Right TARGET (`(target_x, target_y)`) given right entity & kind
  3. Order-insensitive accuracy: whether the model's argmax action matches ANY
     action the teacher still takes at or later in the SAME turn (reported both
     overall and restricted to distinguishable/non-colliding actions).
  4. Production (`produce`) deep dive:
     - Exact feature/logit indistinguishability check across same-city produce
       candidates (`max_feat_diff`, `max_logit_diff`, mean `P(teacher_item)` vs
       uniform `1 / n_city_produce`, teacher vs argmax candidate slot index).
     - Full item-level confusion table + `P(settler | teacher=settler)` whenever
       item descriptions (`legal["descriptions"]`) are present.
  5. End-turn timing:
     - Premature `end_turn` (model argmax = `end_turn` when teacher acts)
     - Missed `end_turn` (teacher = `end_turn` when model argmax != `end_turn`).

Writes JSON to `results/diag_<checkpoint-stem>.json` and appends a concise text
summary to `--log-file` if provided.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import ctypes
import gc
import json
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from civvis_rl import ACTION_KINDS, KIND_TO_INDEX, ExpertRecorderPool, activate_mods  # noqa: E402
from civvis_rl.model import CivvisPolicyNet, collate_decisions, segmented_log_softmax  # noqa: E402
from civvis_rl.ppo import load_policy_checkpoint  # noqa: E402

END_TURN_KIND = KIND_TO_INDEX["end_turn"]
PRODUCE_KIND = KIND_TO_INDEX["produce"]


def get_mem_mb() -> Tuple[float, float]:
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return pmc.WorkingSetSize / (1024.0 * 1024.0), pmc.PagefileUsage / (1024.0 * 1024.0)
    return 0.0, 0.0


def _action_sig(legal: Dict[str, Any], idx: int) -> Tuple[int, int, int, int, int, int, int]:
    c_ids = legal.get("choice_ids")
    h1 = int(c_ids[idx][0]) if c_ids is not None else 0
    h2 = int(c_ids[idx][1]) if c_ids is not None else 0
    return (
        int(legal["kinds"][idx]),
        int(legal["entity_types"][idx]),
        int(legal["entity_ids"][idx]),
        int(legal["targets"][idx][0]),
        int(legal["targets"][idx][1]),
        h1,
        h2,
    )


def _extract_item_label(token: str) -> str:
    """Parse canonical item label from a `produce:<category>:<name>` token."""
    if token.startswith("produce:"):
        parts = token.split(":")
        if len(parts) >= 3:
            if parts[1] == "formation" and len(parts) >= 4:
                return f"{parts[2]}_f{parts[3]}"
            if parts[1] in ("repair", "product", "project"):
                return f"{parts[1]}:{parts[2]}"
            return parts[2]
    return token[:40] if token else "unknown"


@torch.no_grad()
def _score_episode_samples(
    model: CivvisPolicyNet,
    ep_samples: List[Dict[str, Any]],
    device: torch.device,
    use_amp: bool,
    batch_size: int = 128,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Run batched forward pass on one episode's samples; return per-sample (logits, probs)."""
    n = len(ep_samples)
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    prev_turn = -1
    ticks_all: List[bool] = []
    for s in ep_samples:
        t = int(s["turn"])
        ticks_all.append(t != prev_turn)
        prev_turn = t

    for start in range(0, n, batch_size):
        chunk = ep_samples[start : start + batch_size]
        bsz = len(chunk)
        obs_list = [s["obs"] for s in chunk]
        leg_list = [s["legal"] for s in chunk]
        ticks = torch.tensor(ticks_all[start : start + bsz], dtype=torch.bool, device=device)
        batch = collate_decisions(obs_list, leg_list, device=device)
        hidden = model.init_hidden(bsz, device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits, _, _ = model(batch, hidden, turn_tick=ticks)
        logits_f = logits.float()
        logp = segmented_log_softmax(logits_f, batch.cand_env_idx, bsz)
        probs = logp.exp().cpu().numpy()
        logits_np = logits_f.cpu().numpy()
        counts = batch.cand_counts
        pos = 0
        for c in counts:
            ci = int(c)
            out.append((logits_np[pos : pos + ci], probs[pos : pos + ci]))
            pos += ci
    return out


def diagnose_checkpoint(
    *,
    ckpt_path: Path,
    expert: str,
    opponent: str,
    start_seed: int,
    num_games: int,
    horizon_turns: int,
    city_states: int,
    barbarians: bool,
    turn_structure: str,
    batch_size: int,
    device: torch.device,
    log,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    model, payload = load_policy_checkpoint(str(ckpt_path), device=device)
    model.eval()
    use_amp = device.type == "cuda"
    st = payload.get("stream_state", {}) if isinstance(payload, dict) else {}

    # Persistent 2-worker seat-balanced recorder pool (seat 0 & seat 1)
    recorder_pool = ExpertRecorderPool(
        seats=[0, 1],
        opponent_ai=opponent,
        players=2,
        city_states=city_states,
        barbarians=barbarians,
        speed="online",
        turn_structure=turn_structure,
        max_turns=horizon_turns,
    )

    total_n = 0
    top1_ok = 0
    top3_ok = 0
    top1_distinguishable_n = 0
    top1_distinguishable_ok = 0

    # Hierarchical split
    ent_ok = 0
    kind_given_ent_n = 0
    kind_given_ent_ok = 0
    tgt_given_ek_n = 0
    tgt_given_ek_ok = 0
    exact_given_ekt_n = 0
    exact_given_ekt_ok = 0

    # Order-insensitive (same-turn remaining actions)
    order_insens_ok = 0
    order_insens_dist_n = 0
    order_insens_dist_ok = 0
    order_insens_non_end_n = 0
    order_insens_non_end_ok = 0

    # Per-kind stats
    kind_total: Counter = Counter()
    kind_top1: Counter = Counter()
    kind_top3: Counter = Counter()
    kind_ent_ok: Counter = Counter()
    kind_indist: Counter = Counter()
    kind_tied_sum: defaultdict = defaultdict(int)
    kind_pred_as: defaultdict = defaultdict(Counter)

    # End-turn timing
    teacher_end_n = 0
    teacher_end_model_end = 0
    teacher_end_p_sum = 0.0
    teacher_act_n = 0
    teacher_act_model_end = 0
    teacher_act_p_end_sum = 0.0
    teacher_act_end_legal_n = 0

    # Production deep dive
    prod_n = 0
    prod_same_city_cands_sum = 0
    prod_zero_feat_diff_n = 0
    prod_zero_logit_diff_n = 0
    prod_max_logit_diff = 0.0
    prod_p_teacher_sum = 0.0
    prod_p_uniform_sum = 0.0
    prod_teacher_slot_counts: Counter = Counter()
    prod_argmax_slot_counts: Counter = Counter()
    prod_model_chose_produce_kind = 0
    prod_model_chose_same_city = 0
    prod_confusion: defaultdict = defaultdict(Counter)
    prod_settler_n = 0
    prod_settler_p_sum = 0.0
    has_descriptions = False

    n_pairs = max(1, (num_games + 1) // 2)
    kept_games = 0
    abandoned_games = 0
    ep_scores: List[int] = []

    try:
        for pair_idx in range(n_pairs):
            seed = start_seed + pair_idx
            # Both workers play the SAME seed from seat 0 and seat 1 (seat-balanced!)
            episodes = recorder_pool.record_wave(
                seeds=[seed, seed],
                ai_spec=expert,
                max_samples_per_ep=4000,
                include_tokens=True,
            )
            for ep in episodes:
                if kept_games >= num_games:
                    continue
                if ep.get("abandoned", False):
                    abandoned_games += 1
                    continue
                kept_games += 1
                ep_scores.append(int(ep["rl_score"]))
                ep_samples = ep["samples"]
                if not ep_samples:
                    continue

                scored = _score_episode_samples(model, ep_samples, device=device, use_amp=use_amp, batch_size=batch_size)

                # Precompute per-step teacher signatures grouped by turn for order-insensitive check
                turns = [int(s["turn"]) for s in ep_samples]
                teacher_sigs = [_action_sig(s["legal"], int(s["action_idx"])) for s in ep_samples]
                teacher_feat_bytes = [
                    s["legal"]["features"][int(s["action_idx"])].tobytes() for s in ep_samples
                ]

                m = len(ep_samples)
                for i in range(m):
                    s = ep_samples[i]
                    leg = s["legal"]
                    n_act = int(leg["count"])
                    if n_act <= 0:
                        continue
                    t_idx = int(s["action_idx"])
                    logits, probs = scored[i]
                    pred_idx = int(np.argmax(logits))
                    top3_idxs = np.argsort(-logits)[: min(3, n_act)]

                    t_kind = int(leg["kinds"][t_idx])
                    p_kind = int(leg["kinds"][pred_idx])
                    t_kname = ACTION_KINDS[t_kind]
                    p_kname = ACTION_KINDS[p_kind]

                    t_ent = (int(leg["entity_types"][t_idx]), int(leg["entity_ids"][t_idx]))
                    p_ent = (int(leg["entity_types"][pred_idx]), int(leg["entity_ids"][pred_idx]))
                    t_tgt = (int(leg["targets"][t_idx][0]), int(leg["targets"][t_idx][1]))
                    p_tgt = (int(leg["targets"][pred_idx][0]), int(leg["targets"][pred_idx][1]))

                    # Count exact bit-identical candidates to teacher's chosen action
                    # (considering ALL model inputs: kind, entity, target, choice_ids, features, choice_extras)
                    feats = leg["features"]
                    f_t = feats[t_idx]
                    c_ids = leg.get("choice_ids")
                    c_ext = leg.get("choice_extras")
                    t_c0 = int(c_ids[t_idx][0]) if c_ids is not None else 0
                    t_c1 = int(c_ids[t_idx][1]) if c_ids is not None else 0
                    p_c0 = int(c_ids[pred_idx][0]) if c_ids is not None else 0
                    p_c1 = int(c_ids[pred_idx][1]) if c_ids is not None else 0
                    same_mask = (
                        (leg["kinds"] == t_kind)
                        & (leg["entity_types"] == t_ent[0])
                        & (leg["entity_ids"] == t_ent[1])
                        & (leg["targets"][:, 0] == t_tgt[0])
                        & (leg["targets"][:, 1] == t_tgt[1])
                    )
                    if c_ids is not None:
                        same_mask = same_mask & (c_ids[:, 0] == t_c0) & (c_ids[:, 1] == t_c1)
                    cand_same_sig = np.nonzero(same_mask)[0]
                    n_tied = 0
                    for j in cand_same_sig:
                        if np.array_equal(feats[j], f_t) and (
                            c_ext is None or np.array_equal(c_ext[j], c_ext[t_idx])
                        ):
                            n_tied += 1
                    is_dist = n_tied <= 1

                    total_n += 1
                    is_top1 = pred_idx == t_idx
                    is_top3 = t_idx in top3_idxs
                    if is_top1:
                        top1_ok += 1
                    if is_top3:
                        top3_ok += 1
                    if is_dist:
                        top1_distinguishable_n += 1
                        if is_top1:
                            top1_distinguishable_ok += 1

                    kind_total[t_kname] += 1
                    if is_top1:
                        kind_top1[t_kname] += 1
                    if is_top3:
                        kind_top3[t_kname] += 1
                    if not is_dist:
                        kind_indist[t_kname] += 1
                    kind_tied_sum[t_kname] += n_tied
                    kind_pred_as[t_kname][p_kname] += 1

                    # Hierarchical split
                    if p_ent == t_ent:
                        ent_ok += 1
                        kind_ent_ok[t_kname] += 1
                        kind_given_ent_n += 1
                        if p_kind == t_kind:
                            kind_given_ent_ok += 1
                            tgt_given_ek_n += 1
                            if p_tgt == t_tgt:
                                tgt_given_ek_ok += 1
                                exact_given_ekt_n += 1
                                if is_top1:
                                    exact_given_ekt_ok += 1

                    # Order-insensitive: does pred_idx match ANY action teacher takes in [i..end_of_turn]?
                    # Note: predicting `end_turn` when teacher still has actions left is a premature end-turn,
                    # NOT an order-swapped action, so never let `end_turn` match a non-end-turn step.
                    cur_turn = turns[i]
                    pred_sig = (p_kind, p_ent[0], p_ent[1], p_tgt[0], p_tgt[1], p_c0, p_c1)
                    pred_fb = feats[pred_idx].tobytes()
                    matched_later = False
                    if p_kind != END_TURN_KIND or t_kind == END_TURN_KIND:
                        j_step = i
                        while j_step < m and turns[j_step] == cur_turn:
                            if teacher_sigs[j_step] == pred_sig and teacher_feat_bytes[j_step] == pred_fb:
                                matched_later = True
                                break
                            j_step += 1
                    if matched_later:
                        order_insens_ok += 1
                    if is_dist:
                        order_insens_dist_n += 1
                        if matched_later:
                            order_insens_dist_ok += 1
                    if t_kind != END_TURN_KIND:
                        order_insens_non_end_n += 1
                        if matched_later:
                            order_insens_non_end_ok += 1

                    # End-turn timing
                    end_idx = int(leg.get("end_turn_idx", -1))
                    p_end = float(probs[end_idx]) if 0 <= end_idx < n_act else 0.0
                    if t_kind == END_TURN_KIND:
                        teacher_end_n += 1
                        teacher_end_p_sum += p_end
                        if p_kind == END_TURN_KIND:
                            teacher_end_model_end += 1
                    else:
                        teacher_act_n += 1
                        if 0 <= end_idx < n_act:
                            teacher_act_end_legal_n += 1
                            teacher_act_p_end_sum += p_end
                        if p_kind == END_TURN_KIND:
                            teacher_act_model_end += 1

                    # Production choices deep dive
                    if t_kind == PRODUCE_KIND:
                        prod_n += 1
                        city_prod_idxs = np.nonzero(
                            (leg["kinds"] == PRODUCE_KIND)
                            & (leg["entity_types"] == t_ent[0])
                            & (leg["entity_ids"] == t_ent[1])
                        )[0]
                        n_cp = len(city_prod_idxs)
                        prod_same_city_cands_sum += n_cp
                        if n_cp > 0:
                            cp_feats = feats[city_prod_idxs]
                            f_diff = float(np.max(np.abs(cp_feats - cp_feats[0])))
                            if c_ids is not None:
                                cp_cids = c_ids[city_prod_idxs]
                                f_diff = max(f_diff, float(np.max(np.abs(cp_cids - cp_cids[0]))))
                            if c_ext is not None:
                                cp_cext = c_ext[city_prod_idxs]
                                f_diff = max(f_diff, float(np.max(np.abs(cp_cext - cp_cext[0]))))
                            cp_tgts = leg["targets"][city_prod_idxs]
                            f_diff = max(f_diff, float(np.max(np.abs(cp_tgts - cp_tgts[0]))))
                            cp_logits = logits[city_prod_idxs]
                            l_diff = float(np.max(np.abs(cp_logits - cp_logits[0])))
                            if f_diff == 0.0 and n_cp > 1:
                                prod_zero_feat_diff_n += 1
                            if l_diff < 1e-5 and n_cp > 1:
                                prod_zero_logit_diff_n += 1
                            if l_diff > prod_max_logit_diff:
                                prod_max_logit_diff = l_diff
                            prod_p_teacher_sum += float(probs[t_idx])
                            prod_p_uniform_sum += (float(np.sum(probs[city_prod_idxs])) / float(n_cp))
                            t_slot = int(np.where(city_prod_idxs == t_idx)[0][0])
                            prod_teacher_slot_counts[t_slot] += 1
                            # Best slot within this city's produce candidates
                            best_local_slot = int(np.argmax(cp_logits))
                            prod_argmax_slot_counts[best_local_slot] += 1
                            if p_kind == PRODUCE_KIND:
                                prod_model_chose_produce_kind += 1
                                if p_ent == t_ent:
                                    prod_model_chose_same_city += 1

                            descs = leg.get("choice_tokens") or leg.get("descriptions")
                            if descs is not None:
                                has_descriptions = True
                                t_lbl = _extract_item_label(str(descs[t_idx]))
                                p_lbl = _extract_item_label(str(descs[city_prod_idxs[best_local_slot]]))
                                prod_confusion[t_lbl][p_lbl] += 1
                                if t_lbl == "settler":
                                    prod_settler_n += 1
                                    # Sum prob over any settler option in that city
                                    s_p = sum(
                                        float(probs[idx_c])
                                        for idx_c in city_prod_idxs
                                        if _extract_item_label(str(descs[idx_c])) == "settler"
                                    )
                                    prod_settler_p_sum += s_p

                ep_samples.clear()
            episodes.clear()
            gc.collect()
    finally:
        del recorder_pool
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    elapsed_s = time.perf_counter() - t0
    rss_mb, priv_mb = get_mem_mb()

    def pct(a: int, b: int) -> float:
        return round(100.0 * a / b, 2) if b > 0 else 0.0

    per_kind_rows = []
    for kname, cnt in kind_total.most_common():
        per_kind_rows.append(
            {
                "kind": kname,
                "count": cnt,
                "share_pct": pct(cnt, total_n),
                "top1_pct": pct(kind_top1[kname], cnt),
                "top3_pct": pct(kind_top3[kname], cnt),
                "ent_ok_pct": pct(kind_ent_ok[kname], cnt),
                "indistinguishable_pct": pct(kind_indist[kname], cnt),
                "avg_tied_cands": round(kind_tied_sum[kname] / cnt, 2),
                "top_pred_kinds": kind_pred_as[kname].most_common(3),
            }
        )

    report: Dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "checkpoint_stream_state": {
            "episodes": st.get("total_episodes"),
            "samples": st.get("total_samples"),
            "steps": st.get("total_steps"),
            "best_val_metric": st.get("best_val_metric"),
        },
        "config": {
            "expert": expert,
            "opponent": opponent,
            "start_seed": start_seed,
            "num_games": kept_games,
            "abandoned_games": abandoned_games,
            "horizon_turns": horizon_turns,
            "barbarians": barbarians,
            "turn_structure": turn_structure,
        },
        "elapsed_s": round(elapsed_s, 1),
        "mem_mb": {"rss": round(rss_mb, 1), "priv": round(priv_mb, 1)},
        "mean_teacher_score": round(float(np.mean(ep_scores)), 1) if ep_scores else 0.0,
        "total_decisions": total_n,
        "overall": {
            "top1_pct": pct(top1_ok, total_n),
            "top3_pct": pct(top3_ok, total_n),
            "distinguishable_decisions": top1_distinguishable_n,
            "distinguishable_share_pct": pct(top1_distinguishable_n, total_n),
            "top1_on_distinguishable_pct": pct(top1_distinguishable_ok, top1_distinguishable_n),
        },
        "hierarchy_split": {
            "right_entity_pct": pct(ent_ok, total_n),
            "right_kind_given_entity_pct": pct(kind_given_ent_ok, kind_given_ent_n),
            "right_target_given_entity_and_kind_pct": pct(tgt_given_ek_ok, tgt_given_ek_n),
            "exact_action_given_entity_kind_target_pct": pct(exact_given_ekt_ok, exact_given_ekt_n),
        },
        "order_insensitive": {
            "same_turn_match_all_pct": pct(order_insens_ok, total_n),
            "same_turn_match_non_end_turn_pct": pct(order_insens_non_end_ok, order_insens_non_end_n),
            "same_turn_match_distinguishable_pct": pct(order_insens_dist_ok, order_insens_dist_n),
        },
        "end_turn_timing": {
            "teacher_end_turn_count": teacher_end_n,
            "teacher_end_model_end_pct": pct(teacher_end_model_end, teacher_end_n),
            "missed_end_turn_pct": pct(teacher_end_n - teacher_end_model_end, teacher_end_n),
            "mean_p_end_when_teacher_ends": round(teacher_end_p_sum / max(1, teacher_end_n), 4),
            "teacher_non_end_count": teacher_act_n,
            "premature_end_turn_count": teacher_act_model_end,
            "premature_end_turn_pct": pct(teacher_act_model_end, teacher_act_n),
            "mean_p_end_when_teacher_acts_and_end_legal": round(
                teacher_act_p_end_sum / max(1, teacher_act_end_legal_n), 4
            ),
        },
        "production_choices": {
            "count": prod_n,
            "avg_same_city_produce_candidates": round(prod_same_city_cands_sum / max(1, prod_n), 2),
            "pct_decisions_with_zero_feature_diff_across_city_items": pct(prod_zero_feat_diff_n, prod_n),
            "pct_decisions_with_zero_logit_diff_across_city_items": pct(prod_zero_logit_diff_n, prod_n),
            "max_logit_diff_across_same_city_items": round(prod_max_logit_diff, 6),
            "model_chose_produce_kind_pct": pct(prod_model_chose_produce_kind, prod_n),
            "model_chose_same_city_produce_pct": pct(prod_model_chose_same_city, prod_n),
            "mean_prob_on_teacher_item": round(prod_p_teacher_sum / max(1, prod_n), 4),
            "expected_prob_if_uniform_within_city_produce": round(prod_p_uniform_sum / max(1, prod_n), 4),
            "argmax_local_slot_distribution": dict(prod_argmax_slot_counts.most_common(5)),
            "teacher_local_slot_distribution_top10": dict(prod_teacher_slot_counts.most_common(10)),
            "has_item_descriptions": has_descriptions,
            "confusion_by_item": {k: dict(v.most_common(6)) for k, v in prod_confusion.items()} if has_descriptions else None,
            "settler_decisions": prod_settler_n if has_descriptions else None,
            "mean_p_settler_when_teacher_builds_settler": (
                round(prod_settler_p_sum / max(1, prod_settler_n), 4) if has_descriptions and prod_settler_n > 0 else None
            ),
        },
        "per_kind": per_kind_rows,
    }

    # Concise text summary
    ov = report["overall"]
    hs = report["hierarchy_split"]
    oi = report["order_insensitive"]
    et = report["end_turn_timing"]
    pr = report["production_choices"]
    log(
        f"[DIAG] {ckpt_path.name} | {kept_games}g ({total_n:,} decs, {elapsed_s:.1f}s, rss={rss_mb:.0f}MB priv={priv_mb:.0f}MB) | "
        f"Top1={ov['top1_pct']:.1f}% Top3={ov['top3_pct']:.1f}% | "
        f"Distinguishable={ov['distinguishable_share_pct']:.1f}% (Top1={ov['top1_on_distinguishable_pct']:.1f}%)"
    )
    log(
        f"[DIAG]   Hierarchy: Entity={hs['right_entity_pct']:.1f}% -> Kind|Ent={hs['right_kind_given_entity_pct']:.1f}% "
        f"-> Tgt|Ent,Kind={hs['right_target_given_entity_and_kind_pct']:.1f}% -> Exact|Ent,Kind,Tgt={hs['exact_action_given_entity_kind_target_pct']:.1f}%"
    )
    log(
        f"[DIAG]   Order-Insensitive (in-turn): All={oi['same_turn_match_all_pct']:.1f}% | "
        f"Non-EndTurn={oi['same_turn_match_non_end_turn_pct']:.1f}% | Dist={oi['same_turn_match_distinguishable_pct']:.1f}%"
    )
    log(
        f"[DIAG]   EndTurn: TeacherEnd->ModelEnd={et['teacher_end_model_end_pct']:.1f}% (missed={et['missed_end_turn_pct']:.1f}%, P={et['mean_p_end_when_teacher_ends']:.3f}) | "
        f"PrematureEnd={et['premature_end_turn_pct']:.2f}% ({et['premature_end_turn_count']}/{et['teacher_non_end_count']}, P={et['mean_p_end_when_teacher_acts_and_end_legal']:.3f})"
    )
    log(
        f"[DIAG]   Produce (n={pr['count']}): avg_city_items={pr['avg_same_city_produce_candidates']:.1f} | "
        f"zero_feat_diff={pr['pct_decisions_with_zero_feature_diff_across_city_items']:.1f}% | "
        f"zero_logit_diff={pr['pct_decisions_with_zero_logit_diff_across_city_items']:.1f}% (max_dlogit={pr['max_logit_diff_across_same_city_items']:.6f}) | "
        f"P(teacher)={pr['mean_prob_on_teacher_item']:.4f} vs uniform_in_city={pr['expected_prob_if_uniform_within_city_produce']:.4f} | "
        f"settler_n={pr['settler_decisions']} mean_P(settler|teacher=settler)={pr['mean_p_settler_when_teacher_builds_settler']} | "
        f"argmax_slot={pr['argmax_local_slot_distribution']}"
    )
    if pr["confusion_by_item"]:
        top_prod = sorted(
            pr["confusion_by_item"].items(), key=lambda kv: -sum(kv[1].values())
        )[:10]
        log("[DIAG]   Produce confusion (teacher -> top model argmax items within city):")
        for t_item, pred_map in top_prod:
            tot_i = sum(pred_map.values())
            hit_i = pred_map.get(t_item, 0)
            top_p = ", ".join(f"{k}:{v}" for k, v in list(pred_map.items())[:4])
            log(f"[DIAG]     {t_item:16s} n={tot_i:4d} hit={100.0*hit_i/tot_i:5.1f}% -> [{top_p}]")
    log("[DIAG]   Top action kinds:")
    for row in per_kind_rows[:12]:
        log(
            f"[DIAG]     {row['kind']:18s} n={row['count']:6d} ({row['share_pct']:4.1f}%) | "
            f"top1={row['top1_pct']:5.1f}% top3={row['top3_pct']:5.1f}% ent={row['ent_ok_pct']:5.1f}% | "
            f"indist={row['indistinguishable_pct']:5.1f}% (avg_tied={row['avg_tied_cands']:.1f})"
        )
    return report


def main():
    parser = argparse.ArgumentParser(description="Diagnose BC policy accuracy on held-out teacher rollouts")
    parser.add_argument("--checkpoints", nargs="+", required=True, help="One or more checkpoint .pt paths")
    parser.add_argument("--expert", type=str, default="moonshot")
    parser.add_argument("--opponent", type=str, default="stock")
    parser.add_argument("--start-seed", type=int, default=900000)
    parser.add_argument("--num-games", type=int, default=16)
    parser.add_argument("--horizon-turns", type=int, default=100)
    parser.add_argument("--city-states", type=int, default=2)
    parser.add_argument("--no-barbarians", action="store_true")
    parser.add_argument("--turn-structure", type=str, default="simultaneous")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--mods", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--log-file", type=str, default=None)
    args = parser.parse_args()

    log_fp = None
    if args.log_file:
        lp = Path(args.log_file)
        lp.parent.mkdir(parents=True, exist_ok=True)
        log_fp = open(lp, "a", encoding="utf-8", buffering=1)

    def log(msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        if log_fp is not None:
            log_fp.write(line + "\n")
            log_fp.flush()

    try:
        if args.mods:
            activate_mods([m.strip() for m in args.mods.split(",") if m.strip()])

        device = torch.device(
            "cuda" if (args.device == "auto" and torch.cuda.is_available())
            else ("cpu" if args.device == "auto" else args.device)
        )
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        for ckpt_str in args.checkpoints:
            p = Path(ckpt_str)
            if not p.is_file():
                log(f"[DIAG] SKIP missing checkpoint: {p}")
                continue
            rep = diagnose_checkpoint(
                ckpt_path=p,
                expert=args.expert,
                opponent=args.opponent,
                start_seed=args.start_seed,
                num_games=args.num_games,
                horizon_turns=args.horizon_turns,
                city_states=args.city_states,
                barbarians=not args.no_barbarians,
                turn_structure=args.turn_structure,
                batch_size=args.batch_size,
                device=device,
                log=log,
            )
            out_path = out_dir / f"diag_{p.stem}.json"
            tmp = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            for _attempt in range(5):
                try:
                    os.replace(tmp, out_path)
                    break
                except OSError:
                    if _attempt + 1 >= 5:
                        raise
                    time.sleep(0.05)
            log(f"[DIAG] Saved {out_path}")
    except Exception:
        log(f"FATAL UNCAUGHT EXCEPTION in diagnose_bc_accuracy.py (pid={os.getpid()}):\n{traceback.format_exc()}")
        raise
    finally:
        if log_fp is not None:
            log_fp.close()


if __name__ == "__main__":
    main()
