#!/usr/bin/env bash
# One-time setup of the conda env `grf` inside the overlay. Run it INSIDE the container, with the
# overlay writable, from the repo root:
#
#   source hpc/config.sh
#   singularity exec --overlay "$OVERLAY:rw" "$IMAGE" bash hpc/setup_env.sh
#
# It installs Miniforge to /ext3/miniforge3, writes /ext3/env.sh (source it to get conda), creates
# the env from environment.yml, and adds what the Linux build needs and apt would otherwise
# provide: the conda compilers, make, and the OpenGL / EGL development files. torch is the
# CPU-only wheel (no CUDA libraries: the nodes have no GPU and the default wheel is ~2 GB).
# Safe to run again: finished steps are skipped or updated in place.
set -euo pipefail
trap 'echo "setup_env.sh: FAILED at line $LINENO: $BASH_COMMAND" >&2' ERR
die() { echo "setup_env.sh: $*" >&2; exit 1; }

MINIFORGE_VERSION="${MINIFORGE_VERSION:-24.11.3-0}"   # as docker/Dockerfile
PREFIX=/ext3/miniforge3
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

[[ "$(uname -s)" == "Linux" ]] || die "this is for the Linux HPC; on the Mac use: conda env create -f environment.yml"
[[ -d /ext3 ]] || die "/ext3 not found: run inside 'singularity exec --overlay <overlay>.ext3:rw <image>.sif'"
touch /ext3/.write_test 2>/dev/null || die "/ext3 is read-only: mount the overlay with :rw (and close every job using it :ro)"
rm -f /ext3/.write_test
[[ -f "$REPO/environment.yml" ]] || die "no environment.yml in $REPO"

echo "== 1/5 Miniforge -> $PREFIX"
if [[ ! -x "$PREFIX/bin/conda" ]]; then
  url="https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-x86_64.sh"
  installer="$(mktemp /tmp/miniforge.XXXXXX.sh)"
  if command -v wget >/dev/null; then wget -q "$url" -O "$installer"
  elif command -v curl >/dev/null; then curl -fsSL "$url" -o "$installer"
  else die "neither wget nor curl in this image: download $url by hand and rerun"; fi
  bash "$installer" -b -p "$PREFIX"
  rm -f "$installer"
fi

echo "== 2/5 /ext3/env.sh"
cat > /ext3/env.sh <<'ENVSH'
#!/bin/bash
# source /ext3/env.sh   -> conda on PATH; then: conda activate grf
unset -f which 2>/dev/null || true
source /ext3/miniforge3/etc/profile.d/conda.sh
export PATH=/ext3/miniforge3/bin:$PATH
export PYTHONNOUSERSITE=1          # never pick up ~/.local packages
ENVSH
# shellcheck disable=SC1091
source /ext3/env.sh

echo "== 3/5 conda env grf (environment.yml without torch / tensorboard)"
yml="$(mktemp /tmp/environment.XXXXXX.yml)"
grep -v -E '^[[:space:]]*-[[:space:]]*(torch|tensorboard)[[:space:]]*$' "$REPO/environment.yml" > "$yml"
grep -q -E '^[[:space:]]*-[[:space:]]*torch' "$yml" && die "could not strip torch from environment.yml (its format changed?)"
if conda env list | awk '{print $1}' | grep -qx grf; then
  conda env update -n grf -f "$yml"
else
  conda env create -n grf -f "$yml"
fi
rm -f "$yml"

echo "== 4/5 compilers and OpenGL / EGL development files (replace the Dockerfile's apt packages)"
# cxx-compiler, make: the build. libgl-devel / libegl-devel / libopengl-devel / libglx-devel: the
# headers and libGL.so, libEGL.so, libOpenGL.so, libGLX.so that CMake's FindOpenGL (GLVND) and
# FindEGL look for. libglu: GLU. mesalib: a software GL to run on (no GPU on the nodes).
conda install -y -n grf -c conda-forge cxx-compiler make mesalib libglu libgl-devel libegl-devel \
  libopengl-devel libglx-devel
conda activate grf
missing=()
for f in include/GL/gl.h include/EGL/egl.h lib/libEGL.so lib/libGL.so; do
  [[ -e "$CONDA_PREFIX/$f" ]] || missing+=("$f")
done
(( ${#missing[@]} == 0 )) || die "after the conda install these are still missing from $CONDA_PREFIX: ${missing[*]}
  (the engine's CMake needs OpenGL and EGL; find the conda-forge package that ships them: conda search -c conda-forge '*egl*')"
command -v "${CXX:-x86_64-conda-linux-gnu-c++}" >/dev/null || die "no conda C++ compiler on PATH after activating grf"

echo "== 5/5 CPU-only torch, tensorboard"
python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install --no-cache-dir tensorboard
python - <<'PY'
import torch
assert not torch.cuda.is_available(), "expected the CPU-only wheel"
print("torch", torch.__version__, "| threads", torch.get_num_threads())
PY
conda clean -afy >/dev/null

echo
echo "Done. Next, still inside the container:  bash hpc/build_and_test.sh"
