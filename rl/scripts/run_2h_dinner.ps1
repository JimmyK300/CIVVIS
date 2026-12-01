<#
.SYNOPSIS
  2-Hour Phase 1 Curriculum PPO Training Run (RX 6900 XT + 12 Parallel Rust Envs).
  DOES NOT AUTO-START — run manually when ready (e.g. before going up to eat).

.DESCRIPTION
  Stage 1 (40 min, vs `wheels` BasicAi, balanced seats 0 & 1, gamma=0.996):
    Faster rollouts + winnable games so the policy learns to found cities,
    finish production, research, and convert openings into wins.
  Stage 2 (80 min, vs `stock` AdvancedAi, balanced seats 0 & 1, gamma=0.997):
    Automatically resumes Stage 1's best checkpoint against `stock` with
    annealed LR (1.5e-4 -> 1.5e-5) and entropy (0.006 -> 0.001).
  Final Eval:
    Runs canonical 16-game seat-swapped Suite A evaluation against `stock`
    and writes summary JSON + full transcript log.

.EXAMPLE
  cd C:\Users\minhc\Code\own\CIVVIS\rl
  .\scripts\run_2h_dinner.ps1
#>

param(
    [int]$Stage1Minutes = 40,
    [int]$Stage2Minutes = 80,
    [int]$NumEnvs = 12,
    [string]$ResumeFrom = "checkpoints\phase1_last.pt"
)

# Windows PowerShell 5.1 treats native stderr lines (like harmless MIOpen warnings)
# as terminating errors under ErrorActionPreference=Stop when merged with 2>&1.
$ErrorActionPreference = "Continue"
$RlDir = Split-Path -Parent $PSScriptRoot
Set-Location $RlDir

$Py = Join-Path $RlDir ".venv\Scripts\python.exe"
$LogDir = Join-Path $RlDir "results"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$LogFile = Join-Path $LogDir "phase1_2h_dinner.log"

$ResumeArg = @()
if (Test-Path $ResumeFrom) {
    $ResumeArg = @("--resume", $ResumeFrom)
} else {
    Write-Host "No starting checkpoint at $ResumeFrom; starting fresh." -ForegroundColor Yellow
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "CIVVIS Phase 1 — 2-Hour Curriculum PPO Run" -ForegroundColor Cyan
Write-Host "  Stage 1: ${Stage1Minutes} min vs wheels (balanced seats, 12 envs, gamma=0.996)"
Write-Host "  Stage 2: ${Stage2Minutes} min vs stock  (balanced seats, 12 envs, gamma=0.997)"
Write-Host "  Log:     $LogFile"
Write-Host "============================================================" -ForegroundColor Cyan

# Stage 1: Fast winnable curriculum vs `wheels` (evaluated against canonical `stock`)
& $Py -u scripts\train_phase1.py `
    @ResumeArg `
    --num-envs $NumEnvs `
    --balanced-seats `
    --rollout-steps 128 `
    --minibatch-steps 16 `
    --updates 3000 `
    --max-wall-minutes $Stage1Minutes `
    --horizon-turns 50 `
    --opponent wheels `
    --eval-opponent stock `
    --turn-structure simultaneous `
    --city-states 2 `
    --max-actions-per-turn 48 `
    --lr 2.5e-4 `
    --gamma 0.996 `
    --ent-coef 0.010 `
    --ent-coef-end 0.003 `
    --eval-every 100 `
    --checkpoint-prefix phase1_2h_s1 `
    --output results\phase1_2h_stage1.json 2>&1 | Tee-Object -FilePath $LogFile
if ($LASTEXITCODE -ne 0) { throw "Stage 1 failed with exit code $LASTEXITCODE" }

$Stage1Best = "checkpoints\phase1_2h_s1_best.pt"
if (-not (Test-Path $Stage1Best)) {
    $Stage1Best = "checkpoints\phase1_2h_s1_last.pt"
}

Write-Host "`n>>> Stage 1 complete. Starting Stage 2 from $Stage1Best (${Stage2Minutes} min vs stock)..." -ForegroundColor Green

# Stage 2: Full pressure vs `stock` with tighter entropy annealing
& $Py -u scripts\train_phase1.py `
    --resume $Stage1Best `
    --num-envs $NumEnvs `
    --balanced-seats `
    --rollout-steps 128 `
    --minibatch-steps 16 `
    --updates 5000 `
    --max-wall-minutes $Stage2Minutes `
    --horizon-turns 50 `
    --opponent stock `
    --eval-opponent stock `
    --turn-structure simultaneous `
    --city-states 2 `
    --max-actions-per-turn 48 `
    --lr 1.5e-4 `
    --gamma 0.997 `
    --ent-coef 0.006 `
    --ent-coef-end 0.001 `
    --eval-every 100 `
    --checkpoint-prefix phase1_2h_s2 `
    --output results\phase1_2h_stage2.json 2>&1 | Tee-Object -FilePath $LogFile -Append
if ($LASTEXITCODE -ne 0) { throw "Stage 2 failed with exit code $LASTEXITCODE" }

Write-Host "`n>>> Stage 2 complete. Running final canonical 16-game evaluation..." -ForegroundColor Green

$EvalCkpts = @()
foreach ($c in @("checkpoints\phase1_2h_s1_best.pt", "checkpoints\phase1_2h_s2_best.pt", "checkpoints\phase1_2h_s2_last.pt")) {
    if (Test-Path $c) { $EvalCkpts += $c }
}
& $Py -u scripts\eval_checkpoint.py @EvalCkpts --output results\phase1_2h_eval.json 2>&1 | Tee-Object -FilePath $LogFile -Append

Write-Host "`nAll done! Full results in results\phase1_2h_eval.json and $LogFile" -ForegroundColor Cyan
