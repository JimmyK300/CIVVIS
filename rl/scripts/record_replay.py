"""Record a 50-turn game of a trained `CivvisPolicyNet` checkpoint (on CPU so
it never disturbs a running GPU training job) and generate a self-contained
interactive HTML5 hex-map replay viewer."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from civvis_rl import ACTION_KINDS, CivvisEnv, PLANE_TO_INDEX
from civvis_rl.model import (
    CivvisPolicyNet,
    TurnCycleGuard,
    collate_decisions,
    segmented_sample_and_logprob,
)

# Compact plane indices we serialize per turn for rendering.
P_VIS = PLANE_TO_INDEX["visible"]
P_EXP = PLANE_TO_INDEX["explored"]
P_WAT = PLANE_TO_INDEX["water"]
P_HIL = PLANE_TO_INDEX["hills"]
P_MTN = PLANE_TO_INDEX["mountain"]
P_FOR = PLANE_TO_INDEX["forestlike"]
P_RES = PLANE_TO_INDEX["resource"]
P_IMP = PLANE_TO_INDEX["improvement"]
P_DIS = PLANE_TO_INDEX["district"]
P_WON = PLANE_TO_INDEX["wonder"]
P_TM = PLANE_TO_INDEX["territory_mine"]
P_TO = PLANE_TO_INDEX["territory_other"]
P_CM = PLANE_TO_INDEX["city_mine"]
P_CO = PLANE_TO_INDEX["city_other"]
P_CHP = PLANE_TO_INDEX["city_hp"]
P_UMM = PLANE_TO_INDEX["unit_mine_mil"]
P_UMC = PLANE_TO_INDEX["unit_mine_civ"]
P_UEM = PLANE_TO_INDEX["unit_enemy_mil"]
P_UOT = PLANE_TO_INDEX["unit_other"]


def pack_frame(obs: Dict[str, Any], info: Dict[str, Any], turn_actions: List[str]) -> Dict[str, Any]:
    planes = obs["planes"]  # [25, H, W]
    h, w = int(obs["height"]), int(obs["width"])
    # Encode static+dynamic tile bitmask per cell as a compact list of ints (only ~1144 ints!)
    # bits: 0=exp, 1=vis, 2=water, 3=hills, 4=mtn, 5=forest, 6=res, 7=imp, 8=dist, 9=wonder,
    #       10=terr_mine, 11=terr_other, 12=city_mine, 13=city_other, 14=unit_mine_mil,
    #       15=unit_mine_civ, 16=unit_enemy_mil, 17=unit_other
    bits = np.zeros((h, w), dtype=np.int32)
    flag_planes = [
        (0, P_EXP), (1, P_VIS), (2, P_WAT), (3, P_HIL), (4, P_MTN), (5, P_FOR),
        (6, P_RES), (7, P_IMP), (8, P_DIS), (9, P_WON), (10, P_TM), (11, P_TO),
        (12, P_CM), (13, P_CO), (14, P_UMM), (15, P_UMC), (16, P_UEM), (17, P_UOT),
    ]
    for b, pi in flag_planes:
        bits |= (planes[pi] > 0.01).astype(np.int32) << b

    g = obs["global"]
    act_summary = Counter(turn_actions)
    return {
        "turn": int(obs["turn"]),
        "rl_score": int(info.get("score", obs["score"])),
        "rival_score": int(info.get("lead_rival_score", 0)),
        "cities": int(round(float(g[1]) * 12.0)),
        "pop": int(round(float(g[2]) * 80.0)),
        "techs": int(round(float(g[3]) * 78.0)),
        "civics": int(round(float(g[4]) * 61.0)),
        "sci": round(float(g[5]) * 200.0, 1),
        "cul": round(float(g[6]) * 200.0, 1),
        "gold": int(round(float(g[9]) * 2000.0)),
        "mil": int(round(float(g[11]) * 500.0)),
        "units": int(round(float(g[12]) * 30.0)),
        "explored_pct": round(float(g[14]) * 100.0, 1),
        "actions": [[k, v] for k, v in act_summary.most_common(6)],
        "cells": bits.reshape(-1).tolist(),
    }


@torch.no_grad()
def record_one_game(
    model: CivvisPolicyNet,
    seed: int,
    opponent: str,
    horizon_turns: int,
    deterministic: bool,
    rng_seed: int,
) -> Dict[str, Any]:
    torch.manual_seed(rng_seed)
    device = torch.device("cpu")
    env = CivvisEnv(
        seed=seed,
        players=2,
        city_states=2,
        speed="online",
        turn_structure="simultaneous",
        difficulty="prince",
        opponent_ai=opponent,
        rl_seat=0,
        max_turns=horizon_turns,
        max_actions_per_turn=48,
        include_action_features=True,
    )
    hidden = model.init_hidden(1, device)
    guard = TurnCycleGuard(1)

    obs = env.observe()
    frames: List[Dict[str, Any]] = []
    cur_turn = int(obs["turn"])
    turn_actions: List[str] = []
    last_info: Dict[str, Any] = {"score": int(obs["score"]), "lead_rival_score": 0}
    frames.append(pack_frame(obs, last_info, ["start"]))

    while not obs["done"]:
        raw_leg = env.legal_actions(include_features=True)
        leg = guard.filter_legal(0, int(obs["turn"]), raw_leg, obs)
        batch = collate_decisions([obs], [leg], device=device)
        logits, _val, hidden = model(batch, hidden)
        acts, _lp, _ent = segmented_sample_and_logprob(
            logits, batch.cand_env_idx, batch.cand_counts, deterministic=deterministic
        )
        local_idx = int(acts[0].item())
        kind_name = ACTION_KINDS[int(leg["kinds"][local_idx])]
        orig_idx = guard.record_action(0, leg, local_idx)
        if kind_name != "end_turn":
            turn_actions.append(kind_name)

        obs, _rew, term, trunc, last_info = env.step(orig_idx)
        new_turn = int(obs["turn"])
        if new_turn != cur_turn or term or trunc:
            frames.append(pack_frame(obs, last_info, turn_actions or ["pass"]))
            cur_turn = new_turn
            turn_actions = []
        if term or trunc:
            break

    return {
        "seed": seed,
        "opponent": opponent,
        "width": int(obs["width"]),
        "height": int(obs["height"]),
        "rl_won": bool(last_info.get("rl_won", False)),
        "final_rl_score": int(last_info.get("score", 0)),
        "final_rival_score": int(last_info.get("lead_rival_score", 0)),
        "frames": frames,
    }


HTML_TEMPLATE = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; font-family: var(--font-sans, system-ui, sans-serif); color: var(--foreground, #eee); }
  .wrap { display: flex; flex-direction: column; gap: 10px; }
  .hud { display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; }
  @media (max-width: 560px) { .hud { grid-template-columns: repeat(3, 1fr); } }
  .stat { background: var(--card, #181a20); border: 1px solid var(--border, #2b2f3a); border-radius: var(--radius, 8px); padding: 8px 10px; }
  .stat-v { font-family: var(--font-mono, monospace); font-size: 14px; font-weight: 700; }
  .stat-k { font-size: 10px; color: var(--muted-foreground, #9aa4b2); }
  .stage { background: var(--card, #181a20); border: 1px solid var(--border, #2b2f3a); border-radius: var(--radius, 8px); padding: 10px; }
  canvas { width: 100%; height: 340px; display: block; border-radius: 6px; background: #0c1118; }
  .controls { display: flex; align-items: center; gap: 8px; margin-top: 8px; flex-wrap: wrap; }
  button { background: var(--secondary, #262b36); color: var(--foreground, #eee); border: 1px solid var(--border, #353b4a); border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer; font-family: var(--font-sans, system-ui); }
  button:hover { border-color: var(--primary, #60a5fa); }
  input[type=range] { flex: 1; min-width: 140px; accent-color: var(--chart-1, #60a5fa); }
  .turn-lbl { font-family: var(--font-mono, monospace); font-size: 12px; min-width: 72px; text-align: right; }
  .meta-row { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-top: 8px; font-size: 11px; color: var(--muted-foreground, #9aa4b2); }
  .legend { display: flex; gap: 10px; flex-wrap: wrap; }
  .lg { display: inline-flex; align-items: center; gap: 4px; }
  .sw { width: 9px; height: 9px; border-radius: 2px; display: inline-block; }
  .acts { font-family: var(--font-mono, monospace); font-size: 11px; color: var(--foreground, #e5e7eb); }
</style>
</head>
<body>
<div class="wrap">
  <div class="hud">
    <div class="stat"><div class="stat-v" id="s-score">-</div><div class="stat-k">Score (RL vs stock)</div></div>
    <div class="stat"><div class="stat-v" id="s-cities">-</div><div class="stat-k">Cities / Pop</div></div>
    <div class="stat"><div class="stat-v" id="s-tech">-</div><div class="stat-k">Techs / Civics</div></div>
    <div class="stat"><div class="stat-v" id="s-mil">-</div><div class="stat-k">Units / Mil Power</div></div>
    <div class="stat"><div class="stat-v" id="s-exp">-</div><div class="stat-k">Map Explored</div></div>
  </div>

  <div class="stage">
    <canvas id="map" width="700" height="340"></canvas>
    <div class="controls">
      <button id="btn-play">▶ Play</button>
      <button id="btn-prev">◀</button>
      <button id="btn-next">▶</button>
      <input id="slider" type="range" min="0" max="1" value="0" />
      <span class="turn-lbl" id="t-lbl">Turn 1</span>
    </div>
    <div class="meta-row">
      <div class="legend">
        <span class="lg"><span class="sw" style="background:#3b82f6"></span>RL territory/city</span>
        <span class="lg"><span class="sw" style="background:#93c5fd"></span>RL unit</span>
        <span class="lg"><span class="sw" style="background:#ef4444"></span>stock/enemy</span>
        <span class="lg"><span class="sw" style="background:#22c55e"></span>Forest/Imp</span>
        <span class="lg"><span class="sw" style="background:#eab308"></span>Resource/District</span>
        <span class="lg"><span class="sw" style="background:#172554"></span>Water</span>
      </div>
      <div class="acts" id="t-acts">Actions: -</div>
    </div>
  </div>
</div>

<script>
const REPLAY = __REPLAY_JSON__;
const canvas = document.getElementById('map');
const ctx = canvas.getContext('2d');
const slider = document.getElementById('slider');
const btnPlay = document.getElementById('btn-play');
const btnPrev = document.getElementById('btn-prev');
const btnNext = document.getElementById('btn-next');
const tLbl = document.getElementById('t-lbl');
const tActs = document.getElementById('t-acts');

slider.max = Math.max(0, REPLAY.frames.length - 1);
let cur = 0;
let playing = false;
let timer = null;

function drawHex(cx, cy, r, fill, stroke) {
  ctx.beginPath();
  for (let k = 0; k < 6; k++) {
    const a = (Math.PI / 3) * k - Math.PI / 6;
    const x = cx + r * Math.cos(a);
    const y = cy + r * Math.sin(a);
    if (k === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 1;
    ctx.stroke();
  }
}

function render(idx) {
  cur = Math.max(0, Math.min(REPLAY.frames.length - 1, idx));
  slider.value = cur;
  const f = REPLAY.frames[cur];
  const W = REPLAY.width, H = REPLAY.height;

  document.getElementById('s-score').textContent = `${f.rl_score} vs ${f.rival_score}`;
  document.getElementById('s-cities').textContent = `${f.cities} / ${f.pop}`;
  document.getElementById('s-tech').textContent = `${f.techs} / ${f.civics}`;
  document.getElementById('s-mil').textContent = `${f.units} / ${f.mil}`;
  document.getElementById('s-exp').textContent = `${f.explored_pct}%`;
  tLbl.textContent = `Turn ${f.turn} / ${REPLAY.frames[REPLAY.frames.length-1].turn}`;
  tActs.textContent = 'RL actions: ' + (f.actions.map(([k, v]) => v > 1 ? `${k}×${v}` : k).join(', ') || 'none');

  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const padX = 12, padY = 12;
  const usableW = canvas.width - padX * 2;
  const usableH = canvas.height - padY * 2;
  const rx = usableW / ((W + 0.5) * Math.sqrt(3));
  const ry = usableH / (H * 1.5 + 0.5);
  const r = Math.min(rx, ry);
  const dx = Math.sqrt(3) * r;
  const dy = 1.5 * r;
  const offX = (canvas.width - (W + 0.5) * dx) / 2 + dx / 2;
  const offY = (canvas.height - (H * dy + 0.5 * r)) / 2 + r;

  const cells = f.cells;
  for (let row = 0; row < H; row++) {
    for (let col = 0; col < W; col++) {
      const m = cells[row * W + col];
      const cx = offX + col * dx + ((row & 1) ? dx * 0.5 : 0);
      const cy = offY + (H - 1 - row) * dy;

      const exp = (m & 1) !== 0;
      if (!exp) {
        drawHex(cx, cy, r * 0.96, '#111620', null);
        continue;
      }
      const vis = (m & 2) !== 0;
      const water = (m & 4) !== 0;
      const hills = (m & 8) !== 0;
      const mtn = (m & 16) !== 0;
      const forest = (m & 32) !== 0;
      const res = (m & 64) !== 0;
      const imp = (m & 128) !== 0;
      const dist = (m & 256) !== 0;
      const wonder = (m & 512) !== 0;
      const terrM = (m & 1024) !== 0;
      const terrO = (m & 2048) !== 0;
      const cityM = (m & 4096) !== 0;
      const cityO = (m & 8192) !== 0;
      const unitMM = (m & 16384) !== 0;
      const unitMC = (m & 32768) !== 0;
      const unitEM = (m & 65536) !== 0;
      const unitOT = (m & 131072) !== 0;

      let fill = water ? (vis ? '#1e3a8a' : '#132554')
               : mtn ? (vis ? '#64748b' : '#3d4756')
               : forest ? (vis ? '#166534' : '#124227')
               : hills ? (vis ? '#6b705c' : '#43473b')
               : (vis ? '#4d7c4f' : '#2d4730');

      let stroke = terrM ? '#60a5fa' : terrO ? '#f87171' : (vis ? '#1e293b' : null);
      if (terrM && !water) fill = vis ? '#24528a' : '#1b3b63';
      if (terrO && !water) fill = vis ? '#7f2424' : '#521a1a';

      drawHex(cx, cy, r * 0.96, fill, stroke);

      if (res || imp || dist || wonder) {
        ctx.fillStyle = wonder ? '#f59e0b' : dist ? '#a855f7' : imp ? '#4ade80' : '#facc15';
        ctx.beginPath();
        ctx.arc(cx, cy, r * 0.28, 0, Math.PI * 2);
        ctx.fill();
      }
      if (cityM || cityO) {
        ctx.fillStyle = cityM ? '#3b82f6' : '#ef4444';
        ctx.fillRect(cx - r * 0.48, cy - r * 0.48, r * 0.96, r * 0.96);
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.4;
        ctx.strokeRect(cx - r * 0.48, cy - r * 0.48, r * 0.96, r * 0.96);
      }
      if (unitMM || unitMC || unitEM || unitOT) {
        ctx.fillStyle = unitMM ? '#93c5fd' : unitMC ? '#e0f2fe' : unitEM ? '#fca5a5' : '#fde68a';
        ctx.beginPath();
        ctx.arc(cx, cy, r * 0.44, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#0f172a';
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
    }
  }
}

function setPlaying(p) {
  playing = p;
  btnPlay.textContent = playing ? '⏸ Pause' : '▶ Play';
  if (timer) { clearInterval(timer); timer = null; }
  if (playing) {
    timer = setInterval(() => {
      if (cur >= REPLAY.frames.length - 1) {
        render(0);
      } else {
        render(cur + 1);
      }
    }, 350);
  }
}

btnPlay.onclick = () => setPlaying(!playing);
btnPrev.onclick = () => { setPlaying(false); render(cur - 1); };
btnNext.onclick = () => { setPlaying(false); render(cur + 1); };
slider.oninput = (e) => { setPlaying(false); render(parseInt(e.target.value, 10)); };

render(REPLAY.frames.length - 1);
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="Record interactive HTML5 hex-map replay")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/phase1_2h_s1_best.pt")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1001, 1002, 1003, 1004])
    parser.add_argument("--opponent", type=str, default="stock")
    parser.add_argument("--horizon-turns", type=int, default=50)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--output", type=str, default="results/replay_phase1.html")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        ckpt_path = Path("checkpoints/phase1_last.pt")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mcfg = ckpt.get("model_config", {})
    model = CivvisPolicyNet(
        map_channels=int(mcfg.get("map_channels", 64)),
        d_model=int(mcfg.get("d_model", 128)),
    ).eval()
    model.load_state_dict(ckpt["model_state"])

    best_game = None
    for idx, s in enumerate(args.seeds):
        g = record_one_game(
            model,
            seed=s,
            opponent=args.opponent,
            horizon_turns=args.horizon_turns,
            deterministic=args.deterministic,
            rng_seed=100 + idx,
        )
        print(
            f"seed={s}: RL={g['final_rl_score']} vs {args.opponent}={g['final_rival_score']} "
            f"(won={g['rl_won']}, frames={len(g['frames'])})"
        )
        if best_game is None or g["final_rl_score"] > best_game["final_rl_score"]:
            best_game = g

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    html = HTML_TEMPLATE.replace("__REPLAY_JSON__", json.dumps(best_game, separators=(",", ":")))
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote interactive replay for seed={best_game['seed']} to {out_path.resolve()} ({len(html)//1024} KB)")


if __name__ == "__main__":
    main()
