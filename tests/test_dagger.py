"""DAgger teacher hand-off (OutfieldEnv.step(teacher=...)): the game's AI plays a player
exactly on the steps the adapter sends builtin_ai for him, and nowhere else."""

import copy

import numpy as np

from outfield.env import OutfieldEnv
from outfield.env import actions as act
from outfield.env.actions import ACTION, STICKY, Adapter

N = 11


def _raw(owner=(0, 1), held=()):
    sticky = np.array([name in held for name in STICKY], np.float32)
    return {"ball_owned_team": owner[0], "ball_owned_player": owner[1], "sticky_actions": sticky}


def _actions(**heads):
    a = {h: np.zeros(N, int) for h in act.HEADS}
    a["power"] = np.full(N, 0.5, np.float32)
    for h, (i, k) in heads.items():
        a[h][i] = k
    return a


def _all_legal():
    return {h: np.ones((N, n), bool) for h, n in act.HEADS.items()}


PRESENT = np.zeros(N, bool)
PRESENT[:4] = True


def _teacher(*slots):
    t = np.zeros(N, bool)
    t[list(slots)] = True
    return t


def test_teacher_slot_gets_builtin_ai_and_is_overridden():
    ad = Adapter(ai_on_ball=False)
    ad.reset()
    raws = [_raw()] * 4
    out, over, pressed, _ = ad.commands(raws, _actions(move=(2, 5)), _all_legal(), PRESENT, 0,
                                        teacher=_teacher(2))
    assert out[2] == ACTION["builtin_ai"] and over[2] and ad.handed[2] and pressed[2] is None
    assert not ad.handed[[0, 1, 3]].any()          # the keeper is AI, but not by request
    assert not ad.executed["move"][2]


def test_held_buttons_are_released_before_the_hand_off():
    ad = Adapter(ai_on_ball=False)
    ad.reset()
    raws = [_raw(), _raw(), _raw(held=("sprint",)), _raw()]
    out, over, _, _ = ad.commands(raws, _actions(), _all_legal(), PRESENT, 0, teacher=_teacher(2))
    assert out[2] == ACTION["release_sprint"] and over[2] and not ad.handed[2]
    raws[2] = _raw()
    out, _, _, _ = ad.commands(raws, _actions(), _all_legal(), PRESENT, 1, teacher=_teacher(2))
    assert out[2] == ACTION["builtin_ai"] and ad.handed[2]


def test_kick_wind_up_is_not_interrupted_by_a_request():
    ad = Adapter(ai_on_ball=False)
    ad.reset()
    raws = [_raw(owner=(0, 1))] * 4
    out, _, pressed, _ = ad.commands(raws, _actions(ball=(1, 1), move=(1, 1)), _all_legal(),
                                     PRESENT, 0)
    assert pressed[1] == "pass"
    # Still on the ball: the wind-up holds the kick, the request waits.
    out, over, _, _ = ad.commands(raws, _actions(), _all_legal(), PRESENT, 1, teacher=_teacher(1))
    assert isinstance(out[1], tuple) and out[1][0] == ACTION["idle"] and over[1]
    assert not ad.handed[1]
    # The ball has left his foot: the wind-up ends and the hand-off happens.
    raws = [_raw(owner=(-1, -1))] * 4
    out, _, _, events = ad.commands(raws, _actions(), _all_legal(), PRESENT, 2, teacher=_teacher(1))
    assert any(e["event"] == "left_foot" and e["slot"] == 1 for e in events)
    assert out[1] == ACTION["builtin_ai"] and ad.handed[1]


def test_no_teacher_reproduces_todays_commands():
    rng = np.random.default_rng(0)
    a, b = Adapter(ai_on_ball=False), Adapter(ai_on_ball=False)
    a.reset()
    b.reset()
    for step in range(60):
        owner = [(0, 1), (0, 2), (-1, -1), (1, 3)][rng.integers(4)]
        held = tuple(n for n in ("sprint", "dribble") if rng.random() < 0.3)
        raws = [_raw(owner, held)] * 4
        acts = {h: rng.integers(0, n, N) for h, n in act.HEADS.items()}
        acts["power"] = rng.random(N).astype(np.float32)
        ra = a.commands(raws, acts, _all_legal(), PRESENT, step)
        rb = b.commands(raws, acts, _all_legal(), PRESENT, step, teacher=np.zeros(N, bool))
        assert ra[0] == rb[0] and (ra[1] == rb[1]).all() and ra[2] == rb[2] and ra[3] == rb[3]
        assert not b.handed.any()


def test_engine_external_flag_follows_the_hand_off_every_step():
    """The guarantee DAgger's labels rest on: for every present outfield player and step,
    external == 0 (the AI chose) exactly when builtin_ai was sent for him."""
    env = OutfieldEnv("ss_3v2_attack", seed=7, ai_on_ball=False, sampler=None,
                      config={"ss_start_x": [0.0, 0.7]})
    obs = env.reset(seed=7)
    rng = np.random.default_rng(1)
    burst = np.zeros(N, int)
    handed_steps = released = 0
    fresh_by_teacher = fresh_by_student = 0
    prev = None
    for _ in range(300):
        a = {h: np.array([rng.choice(np.flatnonzero(m[i])) for i in range(N)])
             for h, m in obs["masks"].items()}
        a["power"] = rng.random(N)
        start = (burst == 0) & (rng.random(N) < 0.08)
        burst[start] = 8
        teacher = burst > 0
        burst = np.maximum(burst - 1, 0)
        obs, _, term, trunc, info = env.step(a, teacher=teacher)
        out = env.present.copy()
        out[0] = False
        ext = info["commands"][:, 6]
        handed = info["teacher_handed"]
        assert (ext[out & handed] == 0).all()
        assert (ext[out & ~handed] == 1).all()
        assert ext[0] == 0                                   # the keeper is the game's AI
        assert not (handed & ~info["teacher_requested"]).any()
        handed_steps += int(handed[out].sum())
        released += int((info["teacher_requested"] & ~handed)[out].sum())
        if prev is not None:
            new = info["commands"][:, 5] > prev[:, 5]
            fresh_by_teacher += int((new & handed & out).sum())
            fresh_by_student += int((new & ~handed & out).sum())
        prev = info["commands"]
        if term or trunc:
            obs = env.reset()
            prev = None
            burst[:] = 0
    env.close()
    assert handed_steps > 50, handed_steps
    assert fresh_by_teacher > 10 and fresh_by_student > 10, (fresh_by_teacher, fresh_by_student)


def test_no_teacher_leaves_info_unchanged():
    env = OutfieldEnv("ss_3v2_attack", seed=3, ai_on_ball=False, sampler=None)
    obs = env.reset(seed=3)
    a = {h: np.zeros(N, int) for h in obs["masks"]}
    a["power"] = np.zeros(N)
    _, _, _, _, info = env.step(a)
    assert "commands" not in info and "teacher_handed" not in info
    _, _, _, _, info = env.step(a, teacher=np.zeros(N, bool))
    assert info["commands"].shape == (N, 7) and not info["teacher_handed"].any()
    env.close()


CKPT = str(__import__("pathlib").Path(__file__).resolve().parents[1]
           / "runs/3v2_attack/20261201_215850_s1/checkpoint.pt")   # conftest chdirs to a tmp dir


def test_seed_ranges_are_disjoint():
    from mappo import dagger_eval as de
    from mappo import presets
    de.assert_disjoint(presets.get("3v2_attack"), 8)
    assert de.seed_list("gate", 3) == [910_000, 910_001, 910_002]


def test_paired_eval_repeats_exactly():
    import os
    import pytest
    if not os.path.exists(CKPT):
        pytest.skip("student checkpoint not on this machine")
    from mappo import dagger_eval as de
    cfg, policy = de.load_student(CKPT)
    seeds = de.seed_list("gate", 4)
    a = de.paired_eval(cfg, seeds, policy, n_envs=2)
    b = de.paired_eval(cfg, seeds, policy, n_envs=2)
    assert a == b and [e["seed"] for e in a] == seeds
    t = de.paired_eval(cfg, seeds[:2], None, n_envs=2)
    assert all(e["outcome"] for e in t) and all(e["pass_requests"] == 0 for e in t)


def test_match_config_is_equal_strength_11v11():
    from mappo import dagger_eval as de
    from mappo import presets
    cfg = de.match_config(presets.get("3v2_attack"))
    assert cfg.env.scenario == "11_vs_11_stochastic"
    assert cfg.env.config == {"left_team_difficulty": 0.95, "right_team_difficulty": 0.95}
    assert not cfg.env.ai_on_ball and not cfg.env.sampler and cfg.env.fetch_first_touch == 0
    assert cfg.model == presets.get("3v2_attack").model
    bad = de.match_config(presets.get("3v2_attack"))
    del bad.env.config["right_team_difficulty"]
    import pytest
    with pytest.raises(AssertionError):
        de.eval_config(bad)


def test_match_config_keeps_a_fine_tunes_shaping_gamma():
    from mappo import dagger_eval as de
    from mappo import presets
    from mappo.runner import Runner
    ft = presets.get("11v11_ft")
    ft.run.init_from = ""
    cfg = de.match_config(ft)
    assert cfg.env.config == {"left_team_difficulty": 0.95, "right_team_difficulty": 0.95,
                              "shaping_gamma": 0.995}
    Runner(cfg)                                   # the gamma check passes (no engine started)


def _sched_info(handed_slot=None, before=(0, 2), after=(0, 2)):
    h = np.zeros(N, bool)
    if handed_slot is not None:
        h[handed_slot] = True
    return {"teacher_handed": h, "owner_before": before, "owner": after}


def _sched(burst=8, burst_ball=5):
    from mappo.dagger import Scheduler
    s = Scheduler(1, 0.5, burst, burst_ball, np.random.default_rng(0))
    s.active[0, 2] = True
    return s


def test_on_ball_burst_ends_on_a_kick_choice():
    s = _sched()
    none, kick = np.zeros((1, N), bool), np.zeros((1, N), bool)
    s.after_step([_sched_info(2)], none, np.array([False]))
    assert s.kind[0, 2] == 2 and s.active[0, 2]
    kick[0, 2] = True
    s.after_step([_sched_info(2)], kick, np.array([False]))
    assert not s.active[0, 2] and s.stats["on_ball_kick"] == 1


def test_on_ball_burst_ends_on_loss_and_cap():
    s = _sched()
    none = np.zeros((1, N), bool)
    s.after_step([_sched_info(2)], none, np.array([False]))
    s.after_step([_sched_info(2, after=(1, 4))], none, np.array([False]))
    assert not s.active[0, 2] and s.stats["on_ball_lost"] == 1
    s = _sched(burst_ball=3)
    for _ in range(3):                                   # a loose ball between touches is no loss
        s.after_step([_sched_info(2, after=(-1, -1))], none, np.array([False]))
    assert not s.active[0, 2] and s.stats["on_ball_cap"] == 1


def test_off_ball_burst_lasts_burst_steps_from_the_hand_off():
    s = _sched(burst=4)
    none = np.zeros((1, N), bool)
    s.after_step([_sched_info(None)], none, np.array([False]))        # a release step
    for _ in range(3):
        s.after_step([_sched_info(2, before=(0, 1), after=(0, 1))], none, np.array([False]))
        assert s.active[0, 2] and s.kind[0, 2] == 1
    s.after_step([_sched_info(2, before=(0, 1), after=(0, 1))], none, np.array([False]))
    assert not s.active[0, 2]


def test_set_piece_cuts_a_burst_and_is_never_requested():
    s = _sched()
    present = np.zeros((1, N), bool)
    present[0, :4] = True
    sp = present.copy()
    sp[0, 0] = False
    req = s.request(present, sp)
    assert not req.any() and s.stats["set_piece_cut"] == 1


def test_row_cap_keeps_kicks():
    from mappo.dagger import Dataset
    n = 100
    lab = np.zeros((n, 4), np.int8)
    val = np.ones((n, 4), bool)
    lab[:10, 2] = 1                                      # ten kick rows
    part = {"x": np.zeros((n, 960), np.float16), "label": lab, "valid": val,
            "mask_move": np.ones((n, 17), bool), "mask_speed": np.ones((n, 3), bool),
            "mask_ball": np.ones((n, 8), bool), "mask_defend": np.ones((n, 5), bool),
            "match": np.zeros(n, np.int32), "iteration": np.zeros(n, np.int16),
            "burst_step": np.zeros(n, np.int16), "set_piece": np.zeros(n, bool),
            "step": np.zeros(n, np.int16), "slot": np.zeros(n, np.int8)}
    d = Dataset()
    d.add(part)
    assert d.cap(30, np.random.default_rng(0)) == 70 and len(d) == 30
    assert (d.arrays()["label"][:, 2] == 1).sum() == 10


def _toy_batch(n=6):
    import torch
    lab = torch.zeros((n, 4), dtype=torch.long)
    lab[:, 2] = torch.tensor([0, 1, 4, 0, 2, 0])[:n]          # ball labels
    val = torch.ones((n, 4), dtype=torch.bool)
    mball = torch.zeros((n, 8), dtype=torch.bool)
    mball[:, 0] = True
    mball[:4, 1:] = True                                      # rows 0-3 may kick; 4-5 may not
    masks = {"move": torch.ones((n, 17), dtype=torch.bool), "speed": torch.ones((n, 3), dtype=torch.bool),
             "ball": mball, "defend": torch.ones((n, 5), dtype=torch.bool)}
    logp = {h: torch.log_softmax(torch.randn(n, m.shape[1]), -1) for h, m in masks.items()}
    return logp, lab, val, masks


def test_kick_weight_one_is_the_plain_loss():
    import torch
    from mappo.dagger import HEADS, head_losses
    logp, lab, val, masks = _toy_batch()
    got = head_losses(logp, lab, val, masks, 1.0)
    for j, h in enumerate(HEADS):
        plain = -logp[h].gather(-1, lab[:, j:j + 1]).squeeze(-1).mean()
        assert torch.isclose(got[h], plain)


def test_kick_weight_only_on_eligible_kick_rows():
    import torch
    from mappo.dagger import ball_weights
    _, lab, _, masks = _toy_batch()
    w = ball_weights(lab[:, 2], masks["ball"], 100.0)
    # row 1 (short pass) and row 2 (shot) may kick; row 4 is a pass label where no kick is allowed
    assert w.tolist() == [1.0, 100.0, 100.0, 1.0, 1.0, 1.0]


def test_kick_report_precision_and_recall():
    from mappo.dagger import kick_report
    conf = np.zeros((5, 6), int)
    conf[0, 0] = 90       # none -> none
    conf[0, 1] = 4        # none predicted as short pass (a false pass)
    conf[1, 1] = 3        # short -> short
    conf[3, 2] = 1        # long labelled, high predicted: a pass either way
    conf[1, 0] = 2        # short pass missed
    conf[4, 4] = 1        # shot -> shot
    conf[4, 5] = 1        # shot labelled, chip predicted ('other')
    r = kick_report(conf)
    assert r["pass"]["tp"] == 4 and r["pass"]["predicted"] == 8 and r["pass"]["labelled"] == 6
    assert r["shot"]["precision"] == 1.0 and r["shot"]["recall"] == 0.5
    assert r["short_pass"]["precision"] == 3 / 7 and r["short_pass"]["recall"] == 3 / 5
    assert r["long_pass"]["recall"] == 0.0 and r["high_pass"]["precision"] == 0.0
    assert r["any_kick"]["tp"] == 6 and r["any_kick"]["predicted"] == 10
    empty = kick_report(np.zeros((5, 6), int))
    assert empty["pass"]["precision"] is None and empty["eligible_rows"] == 0


def test_saved_data_reloads_identically(tmp_path):
    from mappo.dagger import Dataset, load_parts, save_part
    rng = np.random.default_rng(0)
    n = 20
    part = {"x": rng.random((n, 960)).astype(np.float16),
            "label": rng.integers(0, 4, (n, 4)).astype(np.int8), "valid": rng.random((n, 4)) > 0.3,
            "mask_move": rng.random((n, 17)) > 0.5, "mask_speed": rng.random((n, 3)) > 0.5,
            "mask_ball": rng.random((n, 8)) > 0.5, "mask_defend": rng.random((n, 5)) > 0.5,
            "match": np.arange(n, dtype=np.int32), "iteration": np.zeros(n, np.int16),
            "burst_step": np.arange(n, dtype=np.int16), "set_piece": np.zeros(n, bool),
            "step": np.arange(n, dtype=np.int16), "slot": np.ones(n, np.int8)}
    save_part(tmp_path, 0, part)
    save_part(tmp_path, 1, part)
    back = load_parts(tmp_path)
    assert len(back) == 2
    for f in Dataset.FIELDS:
        assert back[1][f].dtype == part[f].dtype and np.array_equal(back[1][f], part[f])


# --- kick threshold (Step 6a) -------------------------------------------------------------

def _tiny_actor_and_rows(n=400, seed=0):
    import torch
    from mappo import presets
    from mappo.model import Actor
    from outfield.env import instructions as ins
    from outfield.env import observation as ob
    torch.manual_seed(seed)
    actor = Actor(presets.get("3v2_attack").model)
    actor.eval()
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, ob.ACTOR_SIZE + ins.SIZE)).astype(np.float16)
    mball = np.zeros((n, 8), bool)
    mball[:, 0] = True
    mball[: n // 2, 1:5] = True                                     # half the rows may kick
    lab = np.zeros((n, 4), np.int8)
    lab[:, 2] = np.where(rng.random(n) < 0.1, rng.integers(1, 5, n), 0) * mball[:, 1]
    d = {"x": x, "label": lab, "valid": np.ones((n, 4), bool), "mask_move": np.ones((n, 17), bool),
         "mask_speed": np.ones((n, 3), bool), "mask_ball": mball, "mask_defend": np.ones((n, 5), bool),
         "match": np.repeat(np.arange(8), n // 8).astype(np.int32), "slot": np.ones(n, np.int8),
         "step": np.tile(np.arange(n // 8), 8).astype(np.int16)}
    return actor, d


def test_ball_shift_moves_only_the_none_logit_and_comes_off_exactly():
    import torch
    from mappo.dagger import apply_ball_shift, remove_ball_shift
    actor, d = _tiny_actor_and_rows()
    before = {k: v.clone() for k, v in actor.state_dict().items()}
    apply_ball_shift(actor, 1.5)
    apply_ball_shift(actor, 3.0)                                    # replaces, doesn't add
    after = actor.state_dict()
    for k, v in before.items():
        if k == "heads.ball.bias":
            assert torch.isclose(after[k][0], v[0] - 3.0) and torch.equal(after[k][1:], v[1:])
        else:
            assert torch.equal(after[k], v), k
    remove_ball_shift(actor)
    assert all(torch.equal(actor.state_dict()[k], v) for k, v in before.items())


def test_greedy_kick_rate_rises_with_the_shift_and_matches_label_metrics():
    import torch
    from mappo.dagger import apply_ball_shift, label_metrics, remove_ball_shift
    actor, d = _tiny_actor_and_rows()
    idx = np.arange(len(d["x"]))
    rates = []
    for s in (-5.0, 0.0, 2.0, 5.0, 20.0):
        ref = label_metrics(actor, d, idx, "cpu", shift=s)          # unshifted actor, shift in the metric
        apply_ball_shift(actor, s)
        played = label_metrics(actor, d, idx, "cpu")                # the shift baked into the weights
        remove_ball_shift(actor)
        assert ref["kicks"]["confusion"]["counts"] == played["kicks"]["confusion"]["counts"]
        rates.append(ref["kicks"]["kick_rate"]["predicted"])
    assert rates == sorted(rates) and rates[-1] == 1.0
    assert ref["kicks"]["eligible_rows"] == len(idx) // 2


def test_choose_shift_finds_the_best_f1():
    from mappo.dagger import choose_shift, f1_at
    margin = np.array([-3.0, -2.0, -1.0, -0.5, 0.5, 1.0])
    y = np.array([False, False, True, True, False, True])
    s, curve = choose_shift(margin, y, np.array([-1.0, 0.0, 0.75, 1.25, 2.5, 4.0]))
    # s = 1.25: predicted rows 2-5, tp 3 -> F1 = 6/7, the best; 4.0 ties no better
    assert s == 1.25 and abs(f1_at(margin, y, s) - 6 / 7) < 1e-12 and curve.max() == f1_at(margin, y, s)


def test_roc_and_pr_auc():
    from mappo.dagger import pr_auc, roc_auc
    y = np.array([0, 0, 1, 1], bool)
    assert roc_auc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert roc_auc(np.array([0.5, 0.5, 0.5, 0.5]), y) == 0.5          # ties count half
    assert pr_auc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert roc_auc(np.ones(3), np.zeros(3, bool)) is None


def test_tolerant_precision_and_recall():
    from mappo.dagger import tolerant_pr
    lab = [(0, 1, 10), (0, 2, 50)]
    pred = [(0, 1, 12), (0, 1, 30), (1, 2, 50)]                      # other match: no hit
    r = tolerant_pr(pred, lab, 3)
    assert r["precision"] == 1 / 3 and r["recall"] == 1 / 2
    assert tolerant_pr(pred, lab, 1)["precision"] == 0.0


def test_calibration_test_and_train_matches_are_disjoint():
    from mappo.dagger import split_matches
    tr, cal, te = split_matches(np.arange(48))
    assert (tr ^ cal ^ te).all() and not (tr & cal).any() and not (tr & te).any()
    assert np.flatnonzero(cal).tolist() == [6, 14, 22, 30, 38, 46]
    assert np.flatnonzero(te).tolist() == [7, 15, 23, 31, 39, 47]


def test_matches_first_seeds_never_overlap():
    from mappo.dagger import collect_seeds, match_counts
    counts = match_counts(3, 8, 40)
    assert counts == [40, 8, 8]
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    seeds = [s for i in range(3) for s in collect_seeds(0, starts[i], counts[i])]
    assert seeds == list(range(56))
    assert match_counts(2, 8, None) == [8, 8]                        # same as before the option


# --- near-carrier weighting (Step 6e) -----------------------------------------------------

def _carrier_rows():
    """Five actor rows: near their carrier (8 m), far (25 m), our ball, loose, no carrier."""
    from outfield.env import instructions as ins
    from outfield.env import observation as ob
    x = np.zeros((5, ob.ACTOR_SIZE + ins.SIZE), np.float32)
    owner = ob.ACTOR_LAYOUT["ball"].start + ob.BALL["owner"].start
    opp0 = ob.ACTOR_LAYOUT["opponents"].start
    hb, dist = ob.OPP["has_ball"].start, ob.OPP["dist"].start
    for r, (team, d_m, has) in enumerate([(1, 8.0, True), (1, 25.0, True), (0, 8.0, False),
                                          (2, 8.0, False), (1, 8.0, False)]):
        x[r, owner + team] = 1.0
        j = opp0 + 3 * ob.OPP_SIZE                                  # opponent slot 3
        x[r, j + dist] = d_m / ob.DIST_SCALE
        x[r, j + hb] = float(has)
    return x


def test_near_carrier_rows():
    import torch
    from mappo.dagger import near_carrier
    x = _carrier_rows()
    assert near_carrier(x).tolist() == [True, False, False, False, False]
    assert near_carrier(torch.from_numpy(x)).tolist() == [True, False, False, False, False]


def test_carrier_weight_only_on_move_and_speed_of_near_rows():
    import torch
    from mappo.dagger import HEADS, carrier_weights, head_losses
    x = torch.from_numpy(_carrier_rows())
    w = carrier_weights(x, 10.0)
    assert w.tolist() == [10.0, 1.0, 1.0, 1.0, 1.0]
    assert carrier_weights(x, 1.0).tolist() == [1.0] * 5
    logp, lab, val, masks = _toy_batch(5)
    plain = head_losses(logp, lab, val, masks, 1.0)
    same = head_losses(logp, lab, val, masks, 1.0, carrier_weights(x, 1.0))
    weighted = head_losses(logp, lab, val, masks, 1.0, w)
    for j, h in enumerate(HEADS):
        assert torch.isclose(same[h], plain[h])
        nll = -logp[h].gather(-1, lab[:, j:j + 1]).squeeze(-1)
        want = (nll * w).sum() / w.sum() if h in ("move", "speed") else plain[h]
        assert torch.isclose(weighted[h], want), h


def test_label_metrics_reports_near_carrier_accuracy():
    from mappo.dagger import label_metrics, near_carrier
    actor, d = _tiny_actor_and_rows(n=40)
    d["x"][:5] = _carrier_rows().astype(np.float16)
    idx = np.arange(40)
    m = label_metrics(actor, d, idx, "cpu")
    assert m["near_carrier"]["rows"] == int(near_carrier(d["x"].astype(np.float32)).sum()) >= 1
    assert 0.0 <= m["near_carrier"]["move"] <= 1.0
    w1 = label_metrics(actor, d, idx, "cpu", carrier_weight=1.0)
    assert w1["loss_total_weighted"] == m["loss_total_weighted"]
    assert abs(m["loss_total_weighted"] - (m["loss_total"] - m["loss"]["ball"] + m["loss_ball_weighted"])) < 1e-9
