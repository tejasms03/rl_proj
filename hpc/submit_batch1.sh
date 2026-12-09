#!/usr/bin/env bash
# First HPC batch: curriculum stages 1 and 2 only (D1a_shoot -> D1b_shoot -> D2_pass), one seed.
# Each stage warm-starts from the one before and is submitted with --dependency=afterok, and
# every job runs with GATE_STRICT=1: a stage whose gate fails (or that times out) ends as FAILED,
# and Slurm cancels the stages after it. Run in the OOD Jupyter terminal, from the repo root:
#
#   bash hpc/submit_batch1.sh 1            # seed 1
#   DRY_RUN=1 bash hpc/submit_batch1.sh 1  # print the sbatch commands only
#
# Budgets are the stage table's upper ends, in env steps; run.updates is worked out from them
# for the games per update a 48-core node gives (44 x 200 steps). Time limits are guesses until
# hpc/build_and_test.sh has printed the node's steps per second: set T1A / T1B / T2 from that.
set -euo pipefail
trap 'echo "submit_batch1.sh: FAILED at line $LINENO: $BASH_COMMAND" >&2' ERR
die() { echo "submit_batch1.sh: $*" >&2; exit 1; }

SEED="${1:-}"
[[ "$SEED" =~ ^[0-9]+$ ]] || die "usage: bash hpc/submit_batch1.sh <seed>"
[[ -f hpc/train.sbatch ]] || die "run from the repo root"

CPUS="${CPUS:-48}"                   # CPUs per node on the partition: sinfo -p n2c48m24 -o "%c %m"
NENVS="${NENVS:-$(( CPUS - 4 ))}"     # train.sbatch: the job's CPUs minus 4
ROLLOUT="${ROLLOUT:-200}"            # ppo.rollout of the stage presets
STEPS1A="${STEPS1A:-5000000}"; STEPS1B="${STEPS1B:-5000000}"; STEPS2="${STEPS2:-25000000}"
T1A="${T1A:-02:00:00}"; T1B="${T1B:-02:00:00}"; T2="${T2:-08:00:00}"
updates() { echo $(( ($1 + NENVS * ROLLOUT - 1) / (NENVS * ROLLOUT) )); }

mkdir -p logs
submit() {   # submit <time> <job name> <dependency job id or ""> <preset> [--set ...]; prints the job id
  local time="$1" name="$2" after="$3"; shift 3
  local cmd=(sbatch --parsable --time="$time" --job-name="$name" --cpus-per-task="$CPUS" --export=ALL,GATE_STRICT=1)
  [[ -n "$after" ]] && cmd+=(--dependency="afterok:$after" --kill-on-invalid-dep=yes)
  cmd+=(hpc/train.sbatch "$@")
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "${cmd[*]}" >&2
    echo "<job:$name>"
  else
    command -v sbatch >/dev/null || die "sbatch not found: run this in the OOD Jupyter terminal on the HPC"
    "${cmd[@]}" | cut -d';' -f1
  fi
}

ckpt() { echo "runs/$1/$1_s${SEED}/checkpoint.pt"; }
J1="$(submit "$T1A" "D1a_s$SEED" "" D1a_shoot "$SEED" --set "run.updates=$(updates "$STEPS1A")")"
J2="$(submit "$T1B" "D1b_s$SEED" "$J1" D1b_shoot "$SEED" --set "run.updates=$(updates "$STEPS1B")" "run.init_from=$(ckpt D1a_shoot)")"
J3="$(submit "$T2" "D2_s$SEED" "$J2" D2_pass "$SEED" --set "run.updates=$(updates "$STEPS2")" "run.init_from=$(ckpt D1b_shoot)")"

echo "submitted, seed $SEED:  D1a_shoot $J1  ->  D1b_shoot $J2  ->  D2_pass $J3"
echo "watch:   squeue -u \$USER      logs: logs/D1a_s${SEED}_<job>.out  (grep GATE logs/*_s${SEED}_*.out)"
