#!/usr/bin/env bash
# In-place engine build in the marking worktree: cmake + make only, no pip install, writes only inside the worktree's engine dir.
set -euo pipefail
P=/Users/tejas_sriganesh/miniconda3/envs/grf
E=/Users/tejas_sriganesh/projects/rl_marking/upstream/third_party/gfootball_engine
export PATH="$P/bin:$PATH" CMAKE_PREFIX_PATH="$P"
cd "$E"
[[ -f CMakeCache.txt ]] || nice -n 19 cmake . -DPython_ROOT_DIR=$P -DPython_FIND_FRAMEWORK=NEVER -DPython_FIND_STRATEGY=LOCATION -DBoost_PYTHON_VERSION=3.10
nice -n 19 make -j 2
ln -sf libgame.dylib _gameplayfootball.so
