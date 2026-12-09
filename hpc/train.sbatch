#!/bin/bash
#SBATCH --job-name=grf
#SBATCH --account=rob_gy_6323-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=0
#SBATCH --requeue
#SBATCH --output=logs/%x_%j.out
#
# Train one preset with one seed on a whole CPU node. Submit from the repo root:
#
#   mkdir -p logs
#   sbatch --time=04:00:00 hpc/train.sbatch D1a_shoot 1
#   sbatch --time=04:00:00 hpc/train.sbatch D1b_shoot 1 --set run.init_from=runs/D1a_shoot/D1a_shoot_s1/checkpoint.pt
#
# - The run folder is fixed: runs/<preset>/<preset>_s<seed>/. If it already holds a checkpoint.pt
#   the job continues from it (same command again after a time-out), else it starts fresh.
# - env.n_envs = the job's CPUs minus 4 (44 on a 48-core node); the learner's torch threads follow
#   run.torch_threads (default min(8, cores // 6)); env workers are single-threaded.
# - The overlay is mounted read-only, so several jobs can share it.
# - After training, the stage's gate is checked on a greedy evaluation of run.gate_episodes games
#   and printed as GATE PASS / FAIL. GATE_EVAL=0 skips it. With GATE_STRICT=1 a failed gate makes
#   the job fail (exit 3), so jobs chained with --dependency=afterok don't start.
# - #SBATCH --mem=0 asks for all of the node's memory; if the scheduler refuses it, set --mem.
set -euo pipefail
STEP="start"
trap 'echo "train.sbatch: FAILED during [$STEP] at line $LINENO: $BASH_COMMAND" >&2' ERR
die() { echo "train.sbatch: $*" >&2; exit 1; }

USAGE="usage: sbatch --time=HH:MM:SS hpc/train.sbatch <preset> <seed> [--set section.key=value ...]"
PRESET="${1:-}"; SEED="${2:-}"
[[ -n "$PRESET" && -n "$SEED" ]] || die "$USAGE"
[[ "$SEED" =~ ^[0-9]+$ ]] || die "seed must be a whole number, got '$SEED'. $USAGE"
shift 2
EXTRA=()
if (( $# > 0 )); then
  [[ "$1" == "--set" ]] || die "after the seed only '--set ...' is allowed, got '$1'. $USAGE"
  shift
  EXTRA=("$@")
fi

CONFIG="${SLURM_SUBMIT_DIR:-$PWD}/hpc/config.sh"
[[ -f "$CONFIG" ]] || die "no $CONFIG: submit from the repo root"
# shellcheck disable=SC1090
source "$CONFIG"
[[ -f "$IMAGE" ]] || die "image not found: $IMAGE (edit hpc/config.sh)"
[[ -f "$OVERLAY" ]] || die "overlay not found: $OVERLAY (edit hpc/config.sh)"
[[ -f "$REPO/mappo/run.py" ]] || die "REPO=$REPO is not the repo checkout (edit hpc/config.sh or submit from the repo root)"
command -v singularity >/dev/null || die "singularity is not on PATH on this node"

CPUS="${SLURM_CPUS_PER_TASK:-$(nproc)}"
NENVS=$(( CPUS - 4 ))
(( NENVS >= 1 )) || die "$CPUS CPUs leave no room for env workers (need at least 5)"
NAME="${PRESET}_s${SEED}"
CKPT="runs/${PRESET}/${NAME}/checkpoint.pt"
SETS=("run.name=${NAME}" "env.n_envs=${NENVS}" ${EXTRA[@]+"${EXTRA[@]}"})

cd "$REPO"
mkdir -p logs
if [[ -f "$CKPT" ]]; then
  STEP="training (resumed from $CKPT)"
  RUN=(python -m mappo.run --resume "$CKPT" --set "${SETS[@]}")
else
  STEP="training (fresh)"
  RUN=(python -m mappo.run --preset "$PRESET" --seed "$SEED" --set "${SETS[@]}")
fi
GATE=(python -m mappo.evaluate --checkpoint "$CKPT" --greedy --gate --set "run.eval_envs=${NENVS}")

in_container() {   # run one command inside the container, in the grf env, from the repo root
  local cmd
  printf -v cmd '%q ' "$@"
  singularity exec --overlay "${OVERLAY}:ro" "$IMAGE" /bin/bash -c \
    "set -eo pipefail; source /ext3/env.sh; conda activate grf; cd $(printf '%q' "$REPO"); $cmd"
}

echo "== $(date '+%F %T') job ${SLURM_JOB_ID:-local} on $(hostname): $PRESET seed $SEED, $CPUS CPUs, $NENVS games"
echo "== $STEP: ${RUN[*]}"
in_container "${RUN[@]}"

if [[ "${GATE_EVAL:-1}" == "1" ]]; then
  STEP="gate evaluation"
  echo "== $(date '+%F %T') $STEP: ${GATE[*]}"
  rc=0
  in_container "${GATE[@]}" || rc=$?
  if (( rc == 3 )); then
    echo "== gate NOT met for $PRESET seed $SEED: the next stage should not start from this checkpoint"
    [[ "${GATE_STRICT:-0}" == "1" ]] && exit 3
  elif (( rc != 0 )); then
    die "the gate evaluation itself failed (exit $rc)"
  fi
fi
echo "== $(date '+%F %T') done: $REPO/$CKPT"
