"""Counter runs v2 (stay onside), situation check (2026-12-08).
Pass mark: runs/situations/counter_v2/PREREGISTERED.md.

    PYTHONPATH=<engine>:upstream:. python -m manager.situation_counter2 counter_v2 --seeds 7041-7080 --jobs 2

As manager/situation_counter.py (same trigger and arms), 15 s per replay, plus: the ball reaches
their final third in our possession (raw x > 1/3) within 15 s; xG over 15 s.
"""
from manager import situation_counter as sc
from manager import situation_replay as sr

sr.HORIZON = 150   # 15 s


def measure(trace, slot):
    out = sc.measure(trace, slot)            # its 10 s names now cover the whole 15 s trace
    out["xg_15s"] = out.pop("xg_10s")
    out["shots_15s"] = out.pop("shots_10s")
    out["xg_against_15s"] = out.pop("xg_against_10s")
    out["lost_15s"] = out.pop("lost_10s")
    out["final_third_15s"] = 0
    for k, o in enumerate(trace):
        if k > 0 and o["mode"] != 0:
            break
        if o["team"] == 0 and o["ball"][0] > 1.0 / 3.0:
            out["final_third_15s"] = 1
            break
    return out


sr.SITUATIONS["counter_v2"] = {**sr.SITUATIONS["counter"], "measure": measure,
                               "primary": ("final_third_15s",)}

if __name__ == "__main__":
    sr.main()
