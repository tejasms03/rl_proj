#!/bin/bash
cd /Users/tejas_sriganesh/projects/rl_marking; O=ops/local; PY=~/miniconda3/envs/grf/bin/python
log(){ echo "[$(date '+%H:%M:%S')] $*" >> $O/roles_chain.log; }
log "roles matches start"; shasum -a 256 -c runs/roles_matches/frozen.sha256 | grep -v ': OK' >> $O/roles_chain.log
env PYTHONPATH=$O/engine_roles:upstream:. nice -n 19 $PY -m manager.roles_matches --jobs 6 > $O/roles_matches.log 2>&1
log "exit $?"; shasum -a 256 -c runs/roles_matches/frozen.sha256 | grep -v ': OK' >> $O/roles_chain.log
git add -f runs/roles_matches/summary.md runs/roles_matches/matches.jsonl && git commit -q -m "Roles by real position, whole matches: result" && git push -q origin attack-run && log "pushed"
log "ROLES DONE"
