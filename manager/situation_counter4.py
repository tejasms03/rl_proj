"""Counter runs v4 (2026-12-08): v3 on the right players. Pass mark:
runs/situations/counter_v4/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.situation_counter4 counter_v4 --seeds 10101-10140 --jobs 3

v1-v3 used runners by role label: slots 1 (plays full-back), 2 (plays centre-back), 10 (winger).
Real front three (manager/slots.py): 8, 9, 10. Engine logic as v3 (1 s held, run into the gap,
wait 2 m onside). Everything else as manager/situation_counter3.py.
"""
from manager import situation_counter as sc
from manager import situation_counter3 as c3
from manager import situation_replay as sr
from manager import slots

sc.RUNNERS = slots.FRONT_THREE

sr.SITUATIONS["counter_v4"] = {**sr.SITUATIONS["counter_v3"]}

if __name__ == "__main__":
    sr.main()
