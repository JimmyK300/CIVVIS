# Overnight Free-Sim Imitation at Scale (No PPO):
#   Arm 1 (1.33M): Resume streaming zero-reuse BC cloning `tourist` up to 5 hours total
#                  (checkpoints + 64-game validation on seeds 1001..1032 every 30 min),
#                  then evaluate Arm 1 best checkpoint on locked 200 test games (2001..2100).
#   Arm 2 (5.59M, ~4.2x): If time remains (starts automatically after Arm 1),
#                  run streaming zero-reuse BC on disjoint seeds >= 1_000_000 for 3 hours,
#                  then evaluate Arm 2 best checkpoint on locked 200 test games (2001..2100).
$ErrorActionPreference = "Continue"
Set-Location C:\Users\minhc\Code\own\CIVVIS\rl

$Py = ".\.venv\Scripts\python.exe"
$Log = "results\overnight_sim_bc.log"

function Run-Step($Title, $ArgList) {
    $ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    Write-Host "`n================ [$ts] $Title ================"
    & $Py -u @ArgList 2>&1 | Tee-Object -FilePath $Log -Append
    if ($LASTEXITCODE -ne 0) {
        Write-Host "ERROR: $Title exited with code $LASTEXITCODE"
        exit $LASTEXITCODE
    }
}

# Arm 1: 1.33M model, resume from verified dry-run checkpoint for 285 min (~5h total with dry run)
Run-Step "ARM 1 (1.33M) Streaming Zero-Reuse BC vs tourist (285 min)" @(
    "scripts\pretrain_bc.py",
    "--expert", "tourist",
    "--horizon-turns", "100",
    "--wave-episodes", "4",
    "--num-workers", "4",
    "--batch-size", "128",
    "--lr", "1e-3",
    "--lr-min", "1e-4",
    "--lr-schedule-minutes", "300",
    "--max-wall-minutes", "285",
    "--eval-every-minutes", "30",
    "--val-num-seeds", "32",
    "--eval-batch-envs", "32",
    "--resume", "checkpoints\bc_tourist_arm1_last.pt",
    "--checkpoint-prefix", "bc_tourist_arm1",
    "--output", "results\bc_tourist_arm1.json"
)

# Locked 200-game test eval on Arm 1 best validation checkpoint
Run-Step "ARM 1 Locked 200-Game Test Eval (seeds 2001..2100, 100t)" @(
    "scripts\eval_rigorous.py",
    "--suite", "test",
    "--horizon-turns", "100",
    "--batch-envs", "25",
    "--skip-controls",
    "--checkpoints", "checkpoints\bc_tourist_arm1_best.pt",
    "--output", "results\eval_arm1_locked200.json"
)

# Arm 2: ~4.19x larger model (5.59M params: C=192, D=256, H=8, L=4, FFN=1024, K=7)
Run-Step "ARM 2 (5.59M, 4.2x) Streaming Zero-Reuse BC vs tourist (180 min)" @(
    "scripts\pretrain_bc.py",
    "--expert", "tourist",
    "--horizon-turns", "100",
    "--wave-episodes", "4",
    "--num-workers", "4",
    "--batch-size", "96",
    "--lr", "6e-4",
    "--lr-min", "6e-5",
    "--lr-schedule-minutes", "180",
    "--max-wall-minutes", "180",
    "--eval-every-minutes", "30",
    "--val-num-seeds", "32",
    "--eval-batch-envs", "32",
    "--map-channels", "192",
    "--d-model", "256",
    "--nhead", "8",
    "--transformer-layers", "4",
    "--ffn-dim", "1024",
    "--num-loops", "7",
    "--start-seed", "1000000",
    "--checkpoint-prefix", "bc_tourist_arm2_4x",
    "--output", "results\bc_tourist_arm2_4x.json"
)

# Locked 200-game test eval on Arm 2 best validation checkpoint
Run-Step "ARM 2 Locked 200-Game Test Eval (seeds 2001..2100, 100t)" @(
    "scripts\eval_rigorous.py",
    "--suite", "test",
    "--horizon-turns", "100",
    "--batch-envs", "25",
    "--skip-controls",
    "--checkpoints", "checkpoints\bc_tourist_arm2_4x_best.pt",
    "--output", "results\eval_arm2_locked200.json"
)

$ts = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
Write-Host "`n================ [$ts] OVERNIGHT RUN COMPLETE ================"
