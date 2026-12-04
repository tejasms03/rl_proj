#!/usr/bin/env bash
# Build the engine, run the tests, measure steps per second. Run INSIDE the container with the
# overlay writable (the build installs into the env), on a compute node with the CPUs you will
# train on (the benchmark's last line uses 44 games):
#
#   source hpc/config.sh
#   srun --account=rob_gy_6323-2026fa --partition=n2c48m24 --nodes=1 --cpus-per-task=48 --time=01:00:00 --pty \
#     singularity exec --overlay "$OVERLAY:rw" "$IMAGE" bash hpc/build_and_test.sh
#
# The Linux build is untested (README.md): the script stops at the first error and says where.
set -euo pipefail
STEP="start"
trap 'echo "build_and_test.sh: FAILED during [$STEP] at line $LINENO: $BASH_COMMAND" >&2' ERR
die() { echo "build_and_test.sh: $*" >&2; exit 1; }

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ -f /ext3/env.sh ]] || die "/ext3/env.sh not found: run hpc/setup_env.sh first (inside the container, overlay :rw)"
touch /ext3/.write_test 2>/dev/null || die "/ext3 is read-only: the build installs into the env, mount the overlay with :rw"
rm -f /ext3/.write_test
# shellcheck disable=SC1091
source /ext3/env.sh
conda activate grf || die "no conda env 'grf': run hpc/setup_env.sh first"
cd "$REPO"

STEP="build (./build.sh --clean)"
echo "== $STEP"
export GRF_ENV_PREFIX="$CONDA_PREFIX"
./build.sh --clean
python -c "import gfootball_engine, gfootball; print('engine module:', gfootball_engine.__file__)" \
  || die "the build finished but the engine does not import"

STEP="tests (pytest -x -q)"
echo "== $STEP"
# Headless only: nothing in tests/ opens a window today; -k keeps any future render test out.
python -m pytest -x -q -k "not render"

STEP="benchmark"
echo "== $STEP"
cores="$(nproc)"
(( cores >= 48 )) || echo "NOTE: only $cores cores visible here; the 32- and 44-game lines need a 48-core allocation to mean anything."
python -m outfield.env.bench --workers 1 8 16 32 44 --scenario ss_2v1_attack

echo
echo "Done. Build, tests and benchmark all passed. Train with: sbatch --time=HH:MM:SS hpc/train.sbatch <preset> <seed>"
