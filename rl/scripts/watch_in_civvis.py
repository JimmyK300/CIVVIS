"""Record an RL checkpoint game as full CIVVIS native turn snapshots and play
it turn-by-turn inside CIVVIS's rich built-in Web UI (`civvis play`).

Features:
  - Uses CIVVIS's full 2D Canvas / 3D WebGPU Globe UI, unit icons, city banners,
    10 map lenses, tile yields, combat forecasts, fog-of-war / spectator toggle.
  - Supports interactive forward/backward turn scrubbing (`n`, `p`, `g <turn>`,
    `play`, `speed <sec>`) by POSTing native `civvis.save` frames to `/load`
    with `mirror_player` set.
  - Also writes the final turn `.save.json` to `../saves/` so it appears in
    CIVVIS's sidebar Saved Games list.

Usage:
    # Record a 50-turn game and open it in CIVVIS's web viewer:
    .venv\\Scripts\\python.exe scripts\\watch_in_civvis.py --checkpoint checkpoints\\phase1_2h_s2_best.pt --seed 1002

    # Replay an already-recorded `.jsonl` replay file:
    .venv\\Scripts\\python.exe scripts\\watch_in_civvis.py --replay results\\civvis_replay_seed1002.jsonl
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

import torch

from civvis_rl import ACTION_KINDS, CivvisEnv
from civvis_rl.model import (
    CivvisPolicyNet,
    TurnCycleGuard,
    collate_decisions,
    segmented_sample_and_logprob,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def post_load_frame(base_url: str, save_obj: Dict[str, Any], mirror_player: int) -> None:
    payload = dict(save_obj)
    payload["mirror_player"] = mirror_player
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/load",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        if resp.status >= 400:
            raise RuntimeError(f"/load returned HTTP {resp.status}")


def wait_for_server(base_url: str, timeout_s: float = 20.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/saves", timeout=2):
                return
        except Exception:
            time.sleep(0.25)
    raise RuntimeError(f"CIVVIS web server at {base_url} did not respond within {timeout_s}s")


@torch.no_grad()
def record_native_replay(
    checkpoint: Path,
    seed: int,
    opponent: str,
    horizon_turns: int,
    turn_structure: str,
    rl_seat: int,
    deterministic: bool,
    out_jsonl: Path,
    final_save_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    device = torch.device("cpu")
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    mcfg = ckpt.get("model_config", {})
    model = CivvisPolicyNet(
        map_channels=int(mcfg.get("map_channels", 64)),
        d_model=int(mcfg.get("d_model", 128)),
    ).eval()
    model.load_state_dict(ckpt["model_state"])

    torch.manual_seed(seed + 100)
    env = CivvisEnv(
        seed=seed,
        players=2,
        city_states=2,
        speed="online",
        turn_structure=turn_structure,
        difficulty="prince",
        opponent_ai=opponent,
        rl_seat=rl_seat,
        max_turns=horizon_turns,
        max_actions_per_turn=48,
        include_action_features=True,
    )
    hidden = model.init_hidden(1, device)
    guard = TurnCycleGuard(1)

    frames: List[Dict[str, Any]] = []
    obs = env.observe()
    cur_turn = int(obs["turn"])
    turn_actions: List[str] = []

    def snap(info: Dict[str, Any], acts: List[str]) -> Dict[str, Any]:
        return {
            "turn": int(obs["turn"]),
            "rl_seat": rl_seat,
            "rl_score": int(info.get("score", obs["score"])),
            "rival_score": int(info.get("lead_rival_score", 0)),
            "actions": Counter(acts).most_common(8),
            "save": json.loads(env.save_json_string()),
        }

    frames.append(snap({"score": int(obs["score"]), "lead_rival_score": 0}, ["start"]))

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

        obs, _rew, term, trunc, info = env.step(orig_idx)
        new_turn = int(obs["turn"])
        if new_turn != cur_turn or term or trunc:
            frames.append(snap(info, turn_actions or ["pass"]))
            cur_turn = new_turn
            turn_actions = []
        if term or trunc:
            break

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for fr in frames:
            fh.write(json.dumps(fr, separators=(",", ":")) + "\n")

    if final_save_path is not None:
        env.save_json(str(final_save_path))

    print(
        f"Recorded {len(frames)} native CIVVIS turn frames (seed={seed}, "
        f"RL={frames[-1]['rl_score']} vs {opponent}={frames[-1]['rival_score']}) -> {out_jsonl}"
    )
    return frames


def load_replay(jsonl_path: Path) -> List[Dict[str, Any]]:
    frames = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                frames.append(json.loads(line))
    return frames


def find_civvis_binary() -> Path:
    candidates = [
        REPO_ROOT / "target" / "release" / "civvis.exe",
        REPO_ROOT / "target" / "ci" / "civvis.exe",
        REPO_ROOT / "target" / "debug" / "civvis.exe",
        REPO_ROOT / "target" / "release" / "civvis",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "CIVVIS binary not found. Build it once from repo root with: cargo build --release --bin civvis"
    )


def main():
    parser = argparse.ArgumentParser(description="Watch an RL game inside CIVVIS's rich Web UI")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/phase1_2h_s2_best.pt")
    parser.add_argument("--replay", type=str, default=None, help="Existing .jsonl replay file to load")
    parser.add_argument("--seed", type=int, default=1002)
    parser.add_argument("--opponent", type=str, default="stock")
    parser.add_argument("--horizon-turns", type=int, default=50)
    parser.add_argument("--turn-structure", type=str, default="simultaneous")
    parser.add_argument("--rl-seat", type=int, default=0)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--delay", type=float, default=1.2, help="Seconds per turn during auto-play")
    parser.add_argument("--record-only", action="store_true", help="Record .jsonl + .save.json without launching server")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open the system browser")
    args = parser.parse_args()

    if args.replay:
        frames = load_replay(Path(args.replay))
    else:
        ckpt = Path(args.checkpoint)
        if not ckpt.exists():
            for fallback in ("checkpoints/phase1_2h_s1_best.pt", "checkpoints/phase1_last.pt"):
                if Path(fallback).exists():
                    ckpt = Path(fallback)
                    break
        out_jsonl = Path(f"results/civvis_replay_seed{args.seed}.jsonl")
        final_save = REPO_ROOT / "saves" / f"rl_seed{args.seed}.save.json"
        frames = record_native_replay(
            checkpoint=ckpt,
            seed=args.seed,
            opponent=args.opponent,
            horizon_turns=args.horizon_turns,
            turn_structure=args.turn_structure,
            rl_seat=args.rl_seat,
            deterministic=args.deterministic,
            out_jsonl=out_jsonl,
            final_save_path=final_save,
        )

    if args.record_only:
        return

    civvis_bin = find_civvis_binary()
    first_save_tmp = REPO_ROOT / "saves" / "_rl_live_start.save.json"
    first_save_tmp.parent.mkdir(parents=True, exist_ok=True)
    first_save_tmp.write_text(json.dumps(frames[0]["save"]), encoding="utf-8")

    cmd = [
        str(civvis_bin),
        "play",
        "--resume",
        str(first_save_tmp),
        "--spectate",
        "--paused",
        "--port",
        str(args.port),
    ]
    if args.no_open:
        cmd.append("--no-open")

    base_url = f"http://127.0.0.1:{args.port}"
    print(f"Launching CIVVIS Web UI at {base_url} ...")
    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT))
    try:
        wait_for_server(base_url)
        idx = 0
        rl_seat = int(frames[0].get("rl_seat", 0))

        def show(i: int):
            fr = frames[i]
            post_load_frame(base_url, fr["save"], rl_seat)
            acts = ", ".join(f"{k}x{v}" if v > 1 else k for k, v in fr["actions"])
            print(
                f"  [Frame {i+1:2d}/{len(frames)} | Turn {fr['turn']:3d}] "
                f"Score: RL {fr['rl_score']} vs rival {fr['rival_score']} | RL: {acts}"
            )

        show(0)
        print(
            "\nControls (in this terminal while watching in browser):\n"
            "  Enter / n = next turn | p = prev turn | g <turn> = jump | "
            "play = auto-play all turns | q = quit"
        )
        while True:
            raw = input("replay> ").strip().lower()
            if raw in ("q", "quit", "exit"):
                break
            elif raw in ("", "n", "next"):
                idx = min(len(frames) - 1, idx + 1)
                show(idx)
            elif raw in ("p", "prev", "b"):
                idx = max(0, idx - 1)
                show(idx)
            elif raw.startswith("g "):
                try:
                    target = int(raw.split()[1])
                    idx = min(
                        range(len(frames)),
                        key=lambda k: abs(frames[k]["turn"] - target),
                    )
                    show(idx)
                except ValueError:
                    print("Usage: g <turn_number>")
            elif raw == "play":
                for k in range(idx, len(frames)):
                    idx = k
                    show(idx)
                    time.sleep(args.delay)
            else:
                print("Commands: n (next), p (prev), g <turn>, play, q (quit)")
    except KeyboardInterrupt:
        pass
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
