#!/bin/bash
D=/private/tmp/claude-501/s/773808948379/scratchpad/overlap_diag
L=/private/tmp/claude-501/s/773808948379/scratchpad/loss_shots/chain.log
W=/Users/tejas_sriganesh/projects/rl_overlap_diag; M=/Users/tejas_sriganesh/projects/rl_marking
P=/Users/tejas_sriganesh/miniconda3/envs/grf; PY=$P/bin/python
log(){ echo "[$(date +%T)] $*" >> $D/chain.log; }
until grep -q -E "CLIPS DONE|CLIPS FAILED|SMOKE FAILED|REPORT FAILED" $L 2>/dev/null; do sleep 30; done
log "build start"
E=$W/upstream/third_party/gfootball_engine; export PATH="$P/bin:$PATH" CMAKE_PREFIX_PATH="$P"
( cd $E && nice -n 19 cmake . -DPython_ROOT_DIR=$P -DPython_FIND_FRAMEWORK=NEVER -DPython_FIND_STRATEGY=LOCATION -DBoost_PYTHON_VERSION=3.10 && nice -n 19 make -j 4 ) > $D/build.log 2>&1 || { log "BUILD FAILED"; exit 1; }
mkdir -p $W/ops/local/lib_ov $W/ops/local/engine_ov/gfootball_engine; cp $E/libgame.dylib $W/ops/local/lib_ov/
S=$W/ops/local/engine_ov/gfootball_engine
ln -sf $E/__init__.py $S/__init__.py; ln -sf $E/data $S/data; ln -sf $W/upstream/third_party/fonts $S/fonts
ln -sf $W/ops/local/lib_ov/libgame.dylib $S/libgame.dylib; ln -sf libgame.dylib $S/_gameplayfootball.so
log "build ok; smoke"
mkdir -p $D/work && cd $D/work && rm -rf runs
env PYTHONPATH=$W/ops/local/engine_ov:$W/upstream:$W:$D nice -n 19 $PY -c "import gfootball_engine,sys;print(gfootball_engine.__file__)" >> $D/chain.log 2>&1
env PYTHONPATH=$W/ops/local/engine_ov:$W/upstream:$W:$D nice -n 19 $PY -m diag overlap_diag --seeds 10500-10500 --jobs 1 > $D/smoke.log 2>&1 || { log "SMOKE FAILED"; exit 1; }
rm -rf runs; log "smoke ok; full"
env PYTHONPATH=$W/ops/local/engine_ov:$W/upstream:$W:$D nice -n 19 $PY -m diag overlap_diag --seeds 10501-10515 --jobs 6 > $D/full.log 2>&1 || { log "FULL FAILED"; exit 1; }
log "OVERLAP-DIAG DONE"
