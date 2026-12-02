"""Resilient external supervisor for overnight streaming BC (Arm 1 + Arm 2 + locked evals).

Guarantees:
  - Plain UTF-8 direct file logging (no PowerShell UTF-16 or stderr ErrorRecord noise).
  - Monitors a JSON heartbeat file updated every wave & every validation chunk; if stale
    for `> stale_seconds` (default 300s = 5 min), kills the entire child process tree
    (`taskkill /F /T /PID`) and restarts with `--resume <last.pt> --skip-seeds <wave_episodes>`
    so a stuck seed is skipped cleanly rather than replayed forever.
  - Enforces a hard wall-clock deadline per stage.
  - Isolates stage failures: an Arm 1 error/timeout NEVER cancels Arm 1's eval (falls back
    to `_last.pt` if `_best.pt` is missing) and NEVER cancels Arm 2 or Arm 2's locked eval.
  - Designed to be launched detached via `Start-Process` so it survives terminal/turn exit.

Modes:
  - `overnight`:  Real moonshot run (Arm 1 1.33M -> 200g locked eval -> Arm 2 5.59M -> 200g locked eval)
  - `rehearsal`:  Full miniature launcher rehearsal (Arm 1 3m -> 8g eval -> Arm 2 3m -> 8g eval)
  - `stall-test`: Injected-stall recovery proof (hangs on wave 1 -> supervisor kills, skips seeds, resumes & finishes)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple


RL_DIR = Path(__file__).resolve().parents[1]
PYTHON_EXE = str(RL_DIR / ".venv" / "Scripts" / "python.exe")


def _kill_tree(pid: int) -> None:
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True,
            text=True,
        )
    else:
        try:
            os.kill(pid, 9)
        except OSError:
            pass


def _read_heartbeat_ts(hb_path: Path) -> Tuple[Optional[float], Dict[str, Any]]:
    if not hb_path.is_file():
        return None, {}
    try:
        data = json.loads(hb_path.read_text(encoding="utf-8"))
        return float(data.get("ts", 0.0)), data
    except Exception:
        return None, {}


class Supervisor:
    def __init__(self, log_path: Path, hb_path: Path, stale_seconds: float):
        self.log_path = log_path
        self.stderr_path = log_path.with_suffix(".stderr.log")
        self.hb_path = hb_path
        self.stale_seconds = stale_seconds
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.hb_path.parent.mkdir(parents=True, exist_ok=True)
        self.fp = open(self.log_path, "a", encoding="utf-8", buffering=1)

    def log(self, msg: str) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] [SUPERVISOR] {msg}"
        print(line, flush=True)
        self.fp.write(line + "\n")
        self.fp.flush()

    def close(self) -> None:
        self.fp.close()

    def run_training_stage(
        self,
        *,
        name: str,
        base_args: List[str],
        last_ckpt: Path,
        hard_wall_minutes: float,
        wave_episodes: int,
        max_restarts: int = 5,
        inject_stall_first_attempt_wave: int = -1,
        script_name: str = "pretrain_bc.py",
    ) -> bool:
        """Run a `pretrain_bc.py` stage with heartbeat stall recovery + hard wall-clock cap."""
        t_stage_start = time.perf_counter()
        hard_deadline = t_stage_start + hard_wall_minutes * 60.0
        restarts = 0
        skip_seeds_next = 0
        last_crash_ckpt_mtime: Optional[float] = None
        same_ckpt_crashes = 0

        self.log(
            f"=== START STAGE: {name} | hard_wall={hard_wall_minutes:.1f}m | stale_limit={self.stale_seconds:.0f}s | max_restarts={max_restarts} ==="
        )

        while True:
            rem_s = hard_deadline - time.perf_counter()
            if rem_s <= 15.0:
                self.log(f"Stage {name}: hard wall-clock budget reached; stopping stage cleanly.")
                return True

            # Give Python a clean grace window inside the supervisor hard cap so
            # its final 64-game validation eval finishes cleanly before hard timeout.
            grace_s = 600.0 if hard_wall_minutes >= 30.0 else 20.0
            soft_budget_min = max(0.5, (rem_s - grace_s) / 60.0) if rem_s > grace_s + 30.0 else max(0.5, rem_s / 60.0)
            cmd = [
                PYTHON_EXE,
                "-u",
                str(RL_DIR / "scripts" / script_name),
                *base_args,
                "--max-wall-minutes",
                f"{soft_budget_min:.2f}",
                "--log-file",
                str(self.log_path),
                "--heartbeat-file",
                str(self.hb_path),
            ]
            if last_ckpt.is_file():
                cmd.extend(["--resume", str(last_ckpt)])
            if skip_seeds_next > 0:
                cmd.extend(["--skip-seeds", str(skip_seeds_next)])
            if restarts == 0 and inject_stall_first_attempt_wave > 0:
                cmd.extend(["--inject-stall-wave", str(inject_stall_first_attempt_wave)])

            # Reset heartbeat timestamp before spawn
            if self.hb_path.is_file():
                try:
                    self.hb_path.unlink()
                except OSError:
                    pass

            attempt_num = restarts + 1
            err_fp = open(self.stderr_path, "a", encoding="utf-8", buffering=1)
            err_fp.write(
                f"\n=== [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] START {name} attempt={attempt_num} "
                f"(resume={last_ckpt.is_file()}, skip_seeds={skip_seeds_next}) ===\n"
            )
            err_fp.flush()
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(RL_DIR),
                    stdout=subprocess.DEVNULL,
                    stderr=err_fp,
                )
                spawn_t = time.time()
                self.log(
                    f"Spawned {name} attempt={attempt_num} pid={proc.pid} "
                    f"(resume={last_ckpt.is_file()}, skip_seeds={skip_seeds_next}, soft_budget={soft_budget_min:.1f}m, stderr={self.stderr_path.name})"
                )

                stalled = False
                timed_out = False
                while proc.poll() is None:
                    now_mono = time.perf_counter()
                    if now_mono >= hard_deadline:
                        timed_out = True
                        self.log(f"HARD WALL TIMEOUT on {name} (pid={proc.pid}); terminating tree.")
                        _kill_tree(proc.pid)
                        break

                    hb_ts, hb_data = _read_heartbeat_ts(self.hb_path)
                    ref_ts = hb_ts if (hb_ts is not None and hb_ts >= spawn_t) else spawn_t
                    age = time.time() - ref_ts
                    if age > self.stale_seconds:
                        stalled = True
                        self.log(
                            f"STALL DETECTED on {name} (pid={proc.pid}): heartbeat stale for {age:.0f}s > {self.stale_seconds:.0f}s "
                            f"| last_hb={hb_data}. Killing process tree."
                        )
                        _kill_tree(proc.pid)
                        break
                    time.sleep(2.0 if self.stale_seconds < 60.0 else 5.0)

                rc = proc.wait()
            finally:
                err_fp.write(
                    f"=== [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] END {name} attempt={attempt_num} "
                    f"pid={proc.pid if 'proc' in locals() else -1} rc={rc if 'rc' in locals() else 'err'} ===\n"
                )
                err_fp.flush()
                err_fp.close()

            _, last_hb = _read_heartbeat_ts(self.hb_path)
            if timed_out:
                self.log(f"Stage {name} ended on hard wall cap (elapsed={(time.perf_counter()-t_stage_start)/60:.1f}m).")
                return True

            if rc == 0 and not stalled:
                self.log(f"=== FINISHED STAGE: {name} cleanly in {(time.perf_counter()-t_stage_start)/60:.1f}m ===")
                return True

            if rc == 42 and not stalled:
                # Distinct memory-recycle exit from pretrain_bc.py: clean restart
                # without consuming max_restarts and without skipping seeds!
                skip_seeds_next = 0
                same_ckpt_crashes = 0
                self.log(
                    f"MEMORY RECYCLE (rc=42) on {name} — restarting cleanly from {last_ckpt.name} "
                    f"(no seed skip, max_restarts untouched) | last_hb={last_hb}"
                )
                time.sleep(2.0)
                continue

            restarts += 1
            if restarts > max_restarts:
                self.log(
                    f"ERROR: Stage {name} exceeded max_restarts={max_restarts} (rc={rc}, stalled={stalled}) "
                    f"| last_hb={last_hb} | continuing to next stage."
                )
                return False

            cur_ckpt_mtime = last_ckpt.stat().st_mtime if last_ckpt.is_file() else None
            ckpt_is_fresh = cur_ckpt_mtime is not None and cur_ckpt_mtime >= spawn_t
            if stalled:
                skip_seeds_next = wave_episodes * 2
                same_ckpt_crashes = 0
            elif ckpt_is_fresh:
                skip_seeds_next = 0
                same_ckpt_crashes = 0
            else:
                if cur_ckpt_mtime == last_crash_ckpt_mtime:
                    same_ckpt_crashes += 1
                else:
                    same_ckpt_crashes = 1
                last_crash_ckpt_mtime = cur_ckpt_mtime
                # Sporadic non-stalled crash: don't skip seeds on first hit; skip only if repeating on same ckpt
                skip_seeds_next = 0 if same_ckpt_crashes < 2 else wave_episodes

            self.log(
                f"Restarting {name} (restart {restarts}/{max_restarts}, rc={rc}, stalled={stalled}, "
                f"ckpt_fresh={ckpt_is_fresh}, next_skip_seeds={skip_seeds_next}) | last_hb={last_hb}"
            )
            time.sleep(2.0)

    def run_eval_stage(
        self,
        *,
        name: str,
        best_ckpt: Path,
        fallback_ckpt: Path,
        eval_args: List[str],
        hard_wall_minutes: float,
    ) -> bool:
        """Run `eval_rigorous.py` with heartbeat watch + hard wall cap + fallback to `_last.pt`."""
        ckpt = best_ckpt if best_ckpt.is_file() else fallback_ckpt
        if not ckpt.is_file():
            self.log(f"SKIPPING {name}: neither {best_ckpt} nor {fallback_ckpt} exists.")
            return False

        t0 = time.perf_counter()
        deadline = t0 + hard_wall_minutes * 60.0
        self.log(f"=== START EVAL: {name} | ckpt={ckpt.name} | hard_wall={hard_wall_minutes:.1f}m ===")

        if self.hb_path.is_file():
            try:
                self.hb_path.unlink()
            except OSError:
                pass

        cmd = [
            PYTHON_EXE,
            "-u",
            str(RL_DIR / "scripts" / "eval_rigorous.py"),
            *eval_args,
            "--checkpoints",
            str(ckpt),
            "--log-file",
            str(self.log_path),
            "--heartbeat-file",
            str(self.hb_path),
        ]
        err_fp = open(self.stderr_path, "a", encoding="utf-8", buffering=1)
        err_fp.write(
            f"\n=== [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] START EVAL {name} attempt=1 ckpt={ckpt.name} ===\n"
        )
        err_fp.flush()
        rc = -1
        proc_pid = -1
        try:
            proc = subprocess.Popen(cmd, cwd=str(RL_DIR), stdout=subprocess.DEVNULL, stderr=err_fp)
            proc_pid = proc.pid
            spawn_t = time.time()
            self.log(f"Spawned {name} pid={proc.pid} (stderr={self.stderr_path.name})")

            while proc.poll() is None:
                if time.perf_counter() >= deadline:
                    self.log(f"HARD WALL TIMEOUT on {name} (pid={proc.pid}); killing tree.")
                    _kill_tree(proc.pid)
                    rc = proc.wait()
                    _, last_hb = _read_heartbeat_ts(self.hb_path)
                    self.log(f"=== FINISHED EVAL: {name} rc={rc} (timeout) | last_hb={last_hb} ===")
                    return False
                hb_ts, hb_data = _read_heartbeat_ts(self.hb_path)
                ref_ts = hb_ts if (hb_ts is not None and hb_ts >= spawn_t) else spawn_t
                if (time.time() - ref_ts) > max(self.stale_seconds, 600.0):
                    self.log(f"EVAL STALL on {name} (pid={proc.pid}, hb={hb_data}); killing tree.")
                    _kill_tree(proc.pid)
                    rc = proc.wait()
                    return False
                time.sleep(5.0)

            rc = proc.wait()
        finally:
            err_fp.write(
                f"=== [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] END EVAL {name} attempt=1 pid={proc_pid} rc={rc} ===\n"
            )
            err_fp.flush()
            err_fp.close()

        _, last_hb = _read_heartbeat_ts(self.hb_path)
        if rc != 0:
            self.log(
                f"=== FINISHED EVAL: {name} rc={rc} in {(time.perf_counter()-t0)/60:.1f}m | last_hb={last_hb} ==="
            )
        else:
            self.log(f"=== FINISHED EVAL: {name} rc={rc} in {(time.perf_counter()-t0)/60:.1f}m ===")
        return rc == 0

    def run_diag_stage(
        self,
        *,
        name: str,
        checkpoints: List[Path],
        teacher: str,
        num_games: int = 64,
        hard_wall_minutes: float = 15.0,
    ) -> bool:
        """Non-critical post-run BC accuracy diagnostic stage (never fails the run)."""
        existing = [str(p) for p in checkpoints if p.is_file()]
        if not existing:
            self.log(f"SKIPPING {name}: no checkpoints exist.")
            return False

        t0 = time.perf_counter()
        deadline = t0 + hard_wall_minutes * 60.0
        self.log(
            f"=== START DIAG: {name} | ckpts={[Path(x).name for x in existing]} | "
            f"games={num_games} | hard_wall={hard_wall_minutes:.1f}m ==="
        )
        cmd = [
            PYTHON_EXE,
            "-u",
            str(RL_DIR / "scripts" / "diagnose_bc_accuracy.py"),
            "--checkpoints",
            *existing,
            "--expert",
            teacher,
            "--num-games",
            str(num_games),
            "--start-seed",
            "900000",
            "--batch-size",
            "64",
            "--log-file",
            str(self.log_path),
        ]
        err_fp = open(self.stderr_path, "a", encoding="utf-8", buffering=1)
        err_fp.write(
            f"\n=== [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] START DIAG {name} ===\n"
        )
        err_fp.flush()
        rc = -1
        proc_pid = -1
        try:
            proc = subprocess.Popen(cmd, cwd=str(RL_DIR), stdout=subprocess.DEVNULL, stderr=err_fp)
            proc_pid = proc.pid
            self.log(f"Spawned {name} pid={proc.pid} (stderr={self.stderr_path.name})")
            while proc.poll() is None:
                if time.perf_counter() >= deadline:
                    self.log(f"HARD WALL TIMEOUT on {name} (pid={proc.pid}); killing tree.")
                    _kill_tree(proc.pid)
                    rc = proc.wait()
                    return False
                time.sleep(5.0)
            rc = proc.wait()
        except Exception as exc:
            self.log(f"Non-critical DIAG error on {name}: {exc}")
            return False
        finally:
            err_fp.write(
                f"=== [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] END DIAG {name} pid={proc_pid} rc={rc} ===\n"
            )
            err_fp.flush()
            err_fp.close()

        self.log(f"=== FINISHED DIAG: {name} rc={rc} in {(time.perf_counter()-t0)/60:.1f}m ===")
        return rc == 0


def main():
    parser = argparse.ArgumentParser(description="External supervisor for overnight streaming BC")
    parser.add_argument("--mode", choices=["overnight", "rehearsal", "stall-test", "v3", "v3-rehearsal"], default="overnight")
    parser.add_argument("--teacher", type=str, default="moonshot")
    parser.add_argument("--run-tag", type=str, default="", help="Optional tag inserted in checkpoint/result prefixes, e.g. 'v2'")
    parser.add_argument("--width", type=int, default=None, help="Optional map width for v3 modes")
    parser.add_argument("--height", type=int, default=None, help="Optional map height for v3 modes")
    parser.add_argument("--players", type=int, default=2, help="Number of major civilizations for v3 modes")
    parser.add_argument("--city-states", type=int, default=2, help="City-states count for v3 modes")
    parser.add_argument("--wave-episodes", type=int, default=2, help="Wave episodes for v3 BC")
    parser.add_argument("--num-workers", type=int, default=2, help="Recorder workers for v3 BC")
    parser.add_argument("--v3-minutes", type=float, default=240.0, help="Training budget in minutes for --mode v3")
    parser.add_argument("--v3-prefix", type=str, default="bc_backbone_v3", help="Checkpoint prefix for --mode v3")
    parser.add_argument("--arm1-minutes", type=float, default=240.0)
    parser.add_argument("--skip-arm1", action="store_true", help="Skip Stage 1 (Arm 1 training) and begin directly at Eval1 using existing Arm 1 checkpoint")
    parser.add_argument("--skip-eval1", action="store_true", help="Skip Stage 2 (Eval1 on Arm 1) so existing eval1 results are not re-run or overwritten")
    parser.add_argument("--arm1-lr-minutes", type=float, default=None, help="Total wall-clock LR schedule duration for Arm 1 (defaults to --arm1-minutes)")
    parser.add_argument("--arm2-minutes", type=float, default=180.0)
    parser.add_argument("--arm2-mode", choices=["bc4x", "rl"], default="bc4x", help="Arm 2 stage mode: 'bc4x' (default 4x BC) or 'rl' (KL-anchored PPO fine-tune from Arm 1 best)")
    parser.add_argument("--rl-num-envs", type=int, default=32)
    parser.add_argument("--rl-rollout-steps", type=int, default=256)
    parser.add_argument("--rl-lr", type=float, default=5e-5, help="RL policy + trunk learning rate")
    parser.add_argument("--rl-value-lr", type=float, default=3e-4, help="RL value head learning rate")
    parser.add_argument("--rl-clip-eps", type=float, default=0.1, help="RL PPO clip epsilon")
    parser.add_argument("--rl-beta-start", type=float, default=1.0, help="RL initial KL penalty beta")
    parser.add_argument("--rl-beta-end", type=float, default=0.2, help="RL final KL penalty beta")
    parser.add_argument("--rl-beta-schedule-minutes", type=float, default=None, help="RL KL beta linear decay minutes (defaults to max(10, arm2-minutes - 15))")
    parser.add_argument("--rl-warmup-updates", type=int, default=18, help="RL critic-only warmup updates (set 0 on Phase B resume)")
    parser.add_argument("--rl-eval-every-minutes", type=float, default=30.0, help="RL validation interval in minutes")
    parser.add_argument("--rl-phase-label", type=str, default="", help="Optional phase label (e.g. 'PHASE B') passed to train_rl_finetune.py")
    parser.add_argument("--rl-final-ckpt-name", type=str, default="", help="Optional separate final checkpoint filename in checkpoints/ for RL phase")
    parser.add_argument("--stale-seconds", type=float, default=300.0)
    parser.add_argument("--log-file", type=str, default=None)
    args = parser.parse_args()

    ts_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.log_file:
        log_path = Path(args.log_file)
    elif args.mode == "overnight":
        log_path = RL_DIR / "results" / "overnight_moonshot.log"
    else:
        log_path = RL_DIR / "results" / f"supervisor_{args.mode}_{ts_tag}.log"
    hb_path = RL_DIR / "results" / f"heartbeat_{args.mode}.json"

    sup = Supervisor(log_path=log_path, hb_path=hb_path, stale_seconds=args.stale_seconds)
    try:
        sup.log(f"Supervisor PID={os.getpid()} | mode={args.mode} | teacher={args.teacher} | log={log_path}")

        if args.mode == "stall-test":
            # Inject a guaranteed hang on wave 1; supervisor must detect stale heartbeat,
            # kill Python, skip seeds, resume cleanly, and finish!
            prefix = "test_stall_recovery"
            last_p = RL_DIR / "checkpoints" / f"{prefix}_last.pt"
            if last_p.is_file():
                last_p.unlink()
            ok = sup.run_training_stage(
                name="INJECTED_STALL_RECOVERY_TEST",
                base_args=[
                    "--expert", "tourist",
                    "--horizon-turns", "50",
                    "--wave-episodes", "2",
                    "--num-workers", "2",
                    "--batch-size", "64",
                    "--checkpoint-every-minutes", "10",
                    "--eval-every-minutes", "99",
                    "--skip-final-eval",
                    "--start-seed", "450000",
                    "--checkpoint-prefix", prefix,
                    "--output", str(RL_DIR / "results" / f"{prefix}.json"),
                ],
                last_ckpt=last_p,
                hard_wall_minutes=3.5,
                wave_episodes=2,
                max_restarts=2,
                inject_stall_first_attempt_wave=1,
            )
            sup.log(f"STALL-TEST RESULT: ok={ok}")
            sys.exit(0 if ok else 1)

        if args.mode == "rehearsal":
            # Full miniature rehearsal of ALL 4 stages:
            # Arm 1 (3m) -> 8-game eval -> Arm 2 5.59M (3m) -> 8-game eval
            for pfx in ("rehearsal_arm1", "rehearsal_arm2_4x"):
                for suf in ("_last.pt", "_best.pt"):
                    p = RL_DIR / "checkpoints" / f"{pfx}{suf}"
                    if p.is_file():
                        p.unlink()

            sup.run_training_stage(
                name="REHEARSAL_ARM1_V2",
                base_args=[
                    "--expert", args.teacher,
                    "--horizon-turns", "100",
                    "--wave-episodes", "2",
                    "--num-workers", "2",
                    "--batch-size", "128",
                    "--checkpoint-every-minutes", "1.5",
                    "--eval-every-minutes", "2.0",
                    "--val-num-seeds", "4",
                    "--eval-batch-envs", "4",
                    "--max-priv-mb", "13000",
                    "--start-seed", "460000",
                    "--checkpoint-prefix", "rehearsal_arm1",
                    "--output", str(RL_DIR / "results" / "rehearsal_arm1.json"),
                ],
                last_ckpt=RL_DIR / "checkpoints" / "rehearsal_arm1_last.pt",
                hard_wall_minutes=3.5,
                wave_episodes=2,
            )
            sup.run_eval_stage(
                name="REHEARSAL_ARM1_EVAL_8G",
                best_ckpt=RL_DIR / "checkpoints" / "rehearsal_arm1_best.pt",
                fallback_ckpt=RL_DIR / "checkpoints" / "rehearsal_arm1_last.pt",
                eval_args=[
                    "--suite", "test",
                    "--num-seeds", "4",
                    "--horizon-turns", "100",
                    "--batch-envs", "4",
                    "--modes", "sto_guard,det_guard",
                    "--skip-controls",
                    "--output", str(RL_DIR / "results" / "rehearsal_arm1_eval8g.json"),
                ],
                hard_wall_minutes=5.0,
            )
            sup.run_training_stage(
                name="REHEARSAL_ARM2_4X_V2",
                base_args=[
                    "--expert", args.teacher,
                    "--horizon-turns", "100",
                    "--wave-episodes", "2",
                    "--num-workers", "2",
                    "--batch-size", "96",
                    "--lr", "6e-4",
                    "--lr-min", "6e-5",
                    "--map-channels", "192",
                    "--d-model", "256",
                    "--nhead", "8",
                    "--transformer-layers", "4",
                    "--ffn-dim", "1024",
                    "--num-loops", "7",
                    "--checkpoint-every-minutes", "1.5",
                    "--eval-every-minutes", "2.0",
                    "--val-num-seeds", "4",
                    "--eval-batch-envs", "4",
                    "--max-priv-mb", "13000",
                    "--start-seed", "470000",
                    "--checkpoint-prefix", "rehearsal_arm2_4x",
                    "--output", str(RL_DIR / "results" / "rehearsal_arm2_4x.json"),
                ],
                last_ckpt=RL_DIR / "checkpoints" / "rehearsal_arm2_4x_last.pt",
                hard_wall_minutes=3.5,
                wave_episodes=2,
            )
            sup.run_eval_stage(
                name="REHEARSAL_ARM2_EVAL_8G",
                best_ckpt=RL_DIR / "checkpoints" / "rehearsal_arm2_4x_best.pt",
                fallback_ckpt=RL_DIR / "checkpoints" / "rehearsal_arm2_4x_last.pt",
                eval_args=[
                    "--suite", "test",
                    "--num-seeds", "4",
                    "--horizon-turns", "100",
                    "--batch-envs", "4",
                    "--modes", "sto_guard,det_guard",
                    "--skip-controls",
                    "--output", str(RL_DIR / "results" / "rehearsal_arm2_eval8g.json"),
                ],
                hard_wall_minutes=5.0,
            )
            sup.log("=== FULL REHEARSAL COMPLETE ===")
            return

        if args.mode in ("v3", "v3-rehearsal"):
            is_reh = args.mode == "v3-rehearsal"
            prefix = "rehearsal_v3_backbone" if is_reh else args.v3_prefix
            train_min = 3.0 if is_reh else args.v3_minutes
            hard_wall = 4.0 if is_reh else (train_min + 15.0)
            map_args: List[str] = []
            if args.width is not None:
                map_args.extend(["--width", str(args.width)])
            if args.height is not None:
                map_args.extend(["--height", str(args.height)])
            suite_note = (
                f"v3 {args.teacher} suite ({args.players}p, map={args.width or 44}x{args.height or 26}, cs={args.city_states}, "
                f"barbs=False, vic=sci+cul+score, 100t, multi-origin trade routes) — compare ONLY with v3 teacher ceiling, not v2."
            )
            if is_reh:
                for suf in ("_last.pt", "_best.pt"):
                    p = RL_DIR / "checkpoints" / f"{prefix}{suf}"
                    if p.is_file():
                        p.unlink()
            sup.log(f"v3 Launch | mode={args.mode} | teacher={args.teacher} | prefix={prefix} | {suite_note}")
            sup.run_training_stage(
                name=f"{'V3_REHEARSAL' if is_reh else 'V3_BC'}_{args.teacher}",
                base_args=[
                    "--expert", args.teacher,
                    "--horizon-turns", "100",
                    "--players", str(args.players),
                    "--city-states", str(args.city_states),
                    "--no-barbarians",
                    "--sim-victories-only",
                    *map_args,
                    "--suite-note", suite_note,
                    "--wave-episodes", str(args.wave_episodes),
                    "--num-workers", str(args.num_workers),
                    "--batch-size", "128",
                    "--lr", "1e-3",
                    "--lr-min", "1e-4",
                    "--lr-schedule-minutes", str(train_min),
                    "--checkpoint-every-minutes", "1.5" if is_reh else "10",
                    "--eval-every-minutes", "2.0" if is_reh else "30",
                    "--val-num-seeds", "4" if is_reh else "32",
                    "--eval-batch-envs", "4" if is_reh else "16",
                    "--max-priv-mb", "13000",
                    "--start-seed", "600000" if is_reh else "700000",
                    "--checkpoint-prefix", prefix,
                    "--output", str(RL_DIR / "results" / f"{prefix}.json"),
                ],
                last_ckpt=RL_DIR / "checkpoints" / f"{prefix}_last.pt",
                hard_wall_minutes=hard_wall,
                wave_episodes=args.wave_episodes,
                max_restarts=2 if is_reh else 30,
            )
            eval_out = RL_DIR / "results" / (
                "rehearsal_v3_backbone_eval8g.json" if is_reh else f"eval_{prefix}_locked200.json"
            )
            eval_args = [
                "--suite", "test",
                "--horizon-turns", "100",
                "--players", str(args.players),
                "--city-states", str(args.city_states),
                "--no-barbarians",
                "--sim-victories-only",
                *map_args,
                "--suite-note", suite_note,
                "--batch-envs", "4" if is_reh else "16",
                "--modes", "sto_guard,det_guard" if is_reh else "sto_guard,det_guard,sto_raw",
                "--skip-controls",
                "--output", str(eval_out),
            ]
            if is_reh:
                eval_args.extend(["--num-seeds", "4"])
            sup.run_eval_stage(
                name=f"{'V3_REHEARSAL_EVAL_8G' if is_reh else 'V3_LOCKED_200G'}_{args.teacher}",
                best_ckpt=RL_DIR / "checkpoints" / f"{prefix}_best.pt",
                fallback_ckpt=RL_DIR / "checkpoints" / f"{prefix}_last.pt",
                eval_args=eval_args,
                hard_wall_minutes=8.0 if is_reh else 60.0,
            )
            sup.log(f"=== {'V3 REHEARSAL' if is_reh else 'V3 PIPELINE'} COMPLETE ===")
            return

        # Real overnight run (teacher = moonshot, fresh v2 start with --run-tag v2)
        tag = f"_{args.run_tag.strip()}" if args.run_tag.strip() else ""
        arm1_prefix = f"bc_{args.teacher}{tag}_arm1"
        arm2_prefix = (
            f"rl_{args.teacher}{tag}" if args.arm2_mode == "rl" else f"bc_{args.teacher}{tag}_arm2_4x"
        )
        eval1_json = RL_DIR / "results" / f"eval_{args.teacher}{tag}_arm1_locked200.json"
        eval2_json = (
            RL_DIR / "results" / f"eval_rl_{args.teacher}{tag}_locked200.json"
            if args.arm2_mode == "rl"
            else RL_DIR / "results" / f"eval_{args.teacher}{tag}_arm2_locked200.json"
        )

        now = datetime.now()
        arm1_eff_min = 0.0 if args.skip_arm1 else max(0.0, args.arm1_minutes)
        eval1_eff_min = 0.0 if args.skip_eval1 else 36.0
        eta_arm1 = now + timedelta(minutes=arm1_eff_min)
        eta_eval1 = eta_arm1 + timedelta(minutes=eval1_eff_min)
        eta_arm2 = eta_eval1 + timedelta(minutes=args.arm2_minutes)
        eta_done = eta_arm2 + timedelta(minutes=36)
        arm2_label = "RL" if args.arm2_mode == "rl" else "Arm2"
        sup.log(
            f"Overnight Schedule | mode={args.arm2_mode} | skip_arm1={args.skip_arm1} skip_eval1={args.skip_eval1} | "
            f"prefix1={arm1_prefix} prefix2={arm2_prefix} | "
            f"Arm1={arm1_eff_min:.0f}m (~{eta_arm1.strftime('%H:%M')}) -> "
            f"Eval1={'SKIP' if args.skip_eval1 else '~' + eta_eval1.strftime('%H:%M')} -> "
            f"{arm2_label}={args.arm2_minutes:.0f}m (~{eta_arm2.strftime('%H:%M')}) -> "
            f"Eval2 (~{eta_done.strftime('%H:%M')})"
        )

        # Stage 1: Arm 1 (1.86M with choice embeddings)
        if args.skip_arm1 or args.arm1_minutes <= 0:
            sup.log(
                f"Skipping Stage 1 (ARM1{tag.upper()}_{args.teacher}) per --skip-arm1; "
                f"proceeding directly to Eval1 on {arm1_prefix}_best.pt."
            )
        else:
            arm1_lr_min = args.arm1_lr_minutes if args.arm1_lr_minutes is not None else args.arm1_minutes
            sup.run_training_stage(
                name=f"ARM1{tag.upper()}_{args.teacher}",
                base_args=[
                    "--expert", args.teacher,
                    "--horizon-turns", "100",
                    "--wave-episodes", "4",
                    "--num-workers", "4",
                    "--batch-size", "128",
                    "--lr", "1e-3",
                    "--lr-min", "1e-4",
                    "--lr-schedule-minutes", str(arm1_lr_min),
                    "--checkpoint-every-minutes", "10",
                    "--eval-every-minutes", "30",
                    "--val-num-seeds", "32",
                    "--eval-batch-envs", "16",
                    "--max-priv-mb", "13000",
                    "--start-seed", "500000",
                    "--checkpoint-prefix", arm1_prefix,
                    "--output", str(RL_DIR / "results" / f"{arm1_prefix}.json"),
                ],
                last_ckpt=RL_DIR / "checkpoints" / f"{arm1_prefix}_last.pt",
                hard_wall_minutes=args.arm1_minutes + 15.0,
                wave_episodes=4,
                max_restarts=30,
            )

        # Stage 2: Arm 1 locked 200-game test eval (2001..2100 x 2 seats)
        if args.skip_eval1:
            sup.log(
                f"Skipping Stage 2 (ARM1{tag.upper()}_LOCKED_200G_{args.teacher}) per --skip-eval1; "
                f"preserving existing {eval1_json.name} and proceeding directly to {arm2_label}."
            )
        else:
            sup.run_eval_stage(
                name=f"ARM1{tag.upper()}_LOCKED_200G_{args.teacher}",
                best_ckpt=RL_DIR / "checkpoints" / f"{arm1_prefix}_best.pt",
                fallback_ckpt=RL_DIR / "checkpoints" / f"{arm1_prefix}_last.pt",
                eval_args=[
                    "--suite", "test",
                    "--horizon-turns", "100",
                    "--batch-envs", "20",
                    "--modes", "sto_guard,det_guard,sto_raw",
                    "--skip-controls",
                    "--output", str(eval1_json),
                ],
                hard_wall_minutes=50.0,
            )

        # Stage 3: Arm 2 (either 4x BC or KL-anchored RL fine-tune from Arm 1 best)
        if args.arm2_minutes > 0:
            if args.arm2_mode == "rl":
                arm1_best_p = RL_DIR / "checkpoints" / f"{arm1_prefix}_best.pt"
                arm1_last_p = RL_DIR / "checkpoints" / f"{arm1_prefix}_last.pt"
                init_ckpt = arm1_best_p if arm1_best_p.is_file() else arm1_last_p
                beta_sched_min = (
                    args.rl_beta_schedule_minutes
                    if args.rl_beta_schedule_minutes is not None
                    else max(10.0, args.arm2_minutes - 15.0)
                )
                rl_base_args = [
                    "--init-checkpoint", str(init_ckpt),
                    "--opponent", "stock",
                    "--horizon-turns", "100",
                    "--turn-structure", "simultaneous",
                    "--city-states", "2",
                    "--max-actions-per-turn", "48",
                    "--num-envs", str(args.rl_num_envs),
                    "--rollout-steps", str(args.rl_rollout_steps),
                    "--bptt-seq-len", "16",
                    "--minibatch-steps", "16",
                    "--ppo-epochs", "2",
                    "--gamma-turn", "0.997",
                    "--lambda-turn", "0.95",
                    "--clip-eps", str(args.rl_clip_eps),
                    "--lr", str(args.rl_lr),
                    "--value-lr", str(args.rl_value_lr),
                    "--ent-coef", "0.002",
                    "--beta-start", str(args.rl_beta_start),
                    "--beta-end", str(args.rl_beta_end),
                    "--beta-schedule-minutes", str(beta_sched_min),
                    "--target-kl", "0.02",
                    "--warmup-updates", str(args.rl_warmup_updates),
                    "--checkpoint-every-minutes", "10",
                    "--eval-every-minutes", str(args.rl_eval_every_minutes),
                    "--val-num-seeds", "32",
                    "--eval-batch-envs", "16",
                    "--max-priv-mb", "13000",
                    "--start-seed", "3000000",
                    "--checkpoint-prefix", arm2_prefix,
                    "--output", str(RL_DIR / "results" / f"{arm2_prefix}.json"),
                ]
                if args.rl_phase_label:
                    rl_base_args.extend(["--phase-label", args.rl_phase_label])
                if args.rl_final_ckpt_name:
                    rl_base_args.extend(["--final-ckpt-name", args.rl_final_ckpt_name])
                sup.run_training_stage(
                    name=f"RL_FINETUNE{tag.upper()}_{args.teacher}",
                    script_name="train_rl_finetune.py",
                    base_args=rl_base_args,
                    last_ckpt=RL_DIR / "checkpoints" / f"{arm2_prefix}_last.pt",
                    hard_wall_minutes=args.arm2_minutes + 15.0,
                    wave_episodes=args.rl_num_envs,
                    max_restarts=30,
                )
            else:
                sup.run_training_stage(
                    name=f"ARM2_4X{tag.upper()}_{args.teacher}",
                    base_args=[
                        "--expert", args.teacher,
                        "--horizon-turns", "100",
                        "--wave-episodes", "4",
                        "--num-workers", "4",
                        "--batch-size", "96",
                        "--lr", "6e-4",
                        "--lr-min", "6e-5",
                        "--lr-schedule-minutes", str(args.arm2_minutes),
                        "--map-channels", "192",
                        "--d-model", "256",
                        "--nhead", "8",
                        "--transformer-layers", "4",
                        "--ffn-dim", "1024",
                        "--num-loops", "7",
                        "--checkpoint-every-minutes", "10",
                        "--eval-every-minutes", "30",
                        "--val-num-seeds", "32",
                        "--eval-batch-envs", "16",
                        "--max-priv-mb", "13000",
                        "--start-seed", "2000000",
                        "--checkpoint-prefix", arm2_prefix,
                        "--output", str(RL_DIR / "results" / f"{arm2_prefix}.json"),
                    ],
                    last_ckpt=RL_DIR / "checkpoints" / f"{arm2_prefix}_last.pt",
                    hard_wall_minutes=args.arm2_minutes + 15.0,
                    wave_episodes=4,
                    max_restarts=30,
                )

            # Stage 4: Arm 2 / RL locked 200-game test eval (2001..2100 x 2 seats)
            sup.run_eval_stage(
                name=f"{'RL' if args.arm2_mode == 'rl' else 'ARM2_4X'}{tag.upper()}_LOCKED_200G_{args.teacher}",
                best_ckpt=RL_DIR / "checkpoints" / f"{arm2_prefix}_best.pt",
                fallback_ckpt=RL_DIR / "checkpoints" / f"{arm2_prefix}_last.pt",
                eval_args=[
                    "--suite", "test",
                    "--horizon-turns", "100",
                    "--batch-envs", "20",
                    "--modes", "sto_guard,det_guard,sto_raw",
                    "--skip-controls",
                    "--output", str(eval2_json),
                ],
                hard_wall_minutes=60.0,
            )

        # Stage 5 (non-critical): Held-out BC accuracy diagnostic
        # In RL mode: run on Arm 1 best checkpoint only; in bc4x mode: both best checkpoints.
        arm1_best = RL_DIR / "checkpoints" / f"{arm1_prefix}_best.pt"
        arm1_last = RL_DIR / "checkpoints" / f"{arm1_prefix}_last.pt"
        arm2_best = RL_DIR / "checkpoints" / f"{arm2_prefix}_best.pt"
        arm2_last = RL_DIR / "checkpoints" / f"{arm2_prefix}_last.pt"
        diag_ckpts = [arm1_best if arm1_best.is_file() else arm1_last]
        if args.arm2_minutes > 0 and args.arm2_mode != "rl":
            diag_ckpts.append(arm2_best if arm2_best.is_file() else arm2_last)
        sup.run_diag_stage(
            name=f"POST_DIAG_64G{tag.upper()}_{args.teacher}",
            checkpoints=diag_ckpts,
            teacher=args.teacher,
            num_games=64,
            hard_wall_minutes=15.0,
        )

        sup.log("=== ALL OVERNIGHT STAGES COMPLETE ===")
    finally:
        sup.close()


if __name__ == "__main__":
    main()
