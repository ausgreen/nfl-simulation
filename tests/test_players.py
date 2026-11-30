import numpy as np
import pytest
import pandas as pd

from nflsim.players import data as PD


def _play(i, **kw):
    row = {"game_id": "2025_01_A_B", "play_id": i, "season": 2025, "week": 1, "season_type": "REG", "posteam": "A",
           "defteam": "B", "play_type": "pass", "pass_attempt": 1, "rush_attempt": 0, "sack": 0, "complete_pass": 0,
           "two_point_attempt": 0, "passing_yards": None, "receiving_yards": None, "rushing_yards": None,
           "air_yards": None, "yards_after_catch": None, "receiver_player_id": None, "receiver_player_name": None,
           "rusher_player_id": None, "rusher_player_name": None, "pass_touchdown": 0, "rush_touchdown": 0,
           "td_player_id": None, "lateral_receiving_yards": None}
    return row | kw


def test_player_games_count_like_the_box_score():
    p = pd.DataFrame([
        _play(1, complete_pass=1, passing_yards=12, receiving_yards=12, air_yards=8, yards_after_catch=4,
              receiver_player_id="WR1", receiver_player_name="W.One"),
        _play(2, air_yards=20, receiver_player_id="WR1", receiver_player_name="W.One"),  # incomplete: a target
        _play(3, sack=1, passing_yards=None),  # a sack is no target
        _play(4, complete_pass=1, passing_yards=30, receiving_yards=30, pass_touchdown=1, td_player_id="TE1",
              receiver_player_id="TE1", receiver_player_name="T.End"),
        _play(5, play_type="run", pass_attempt=0, rush_attempt=1, rushing_yards=5, rusher_player_id="RB1",
              rusher_player_name="R.Back"),
        _play(6, play_type="run", pass_attempt=0, rush_attempt=1, rushing_yards=2, two_point_attempt=1,
              rusher_player_id="RB1"),  # a two-point try isn't in the box score
    ])
    p = p[p.two_point_attempt != 1]
    g = PD.player_games(p).set_index("player_id")
    assert g.loc["WR1", ["targets", "receptions", "rec_yds", "air_yds", "yac"]].tolist() == [2, 1, 12, 28, 4]
    assert g.loc["TE1", "rec_td"] == 1 and g.loc["TE1", "rec_yds"] == 30
    assert g.loc["RB1", ["carries", "rush_yds", "targets"]].tolist() == [1, 5, 0]
    t = PD.team_games(p).iloc[0]
    assert t.pass_yds == t.rec_yds == 42


def test_pregame_shares_use_only_earlier_games_and_shrink_to_the_position():
    from nflsim.players import tables as PT

    o = {f"o{i}": 0.0 for i in range(len(PT.OUTCOMES))}
    rows = [dict(player_id="WR1", pos="WR", game_id=f"g{w}", team="A", season=2025, week=w, targets=t, carries=0.0,
                 air=0.0, team_targets=30.0, team_carries=25.0, **o) for w, t in ((1, 9.0), (2, 9.0), (3, 0.0))]
    f = pd.DataFrame(rows)
    pri = {"WR": {"target": 0.1, "carry": 0.0, "profile": np.full(len(PT.OUTCOMES), 1 / len(PT.OUTCOMES))}}
    pre = PT.pregame(f, pri, PT.Params(half_life=1e9, offseason=1.0, k_target=30.0))
    assert abs(pre.p_target[0] - 0.1) < 1e-9  # no history: the position's share
    assert abs(pre.p_target[1] - (9 + 3) / (30 + 30)) < 1e-9  # game 1 only: 9 of 30 targets, plus 30 at 10%
    assert abs(pre.p_target[2] - (18 + 3) / (60 + 30)) < 1e-9  # week 3's own zero targets aren't used for week 3


def _slate_team(pos_list, qb_at=None):
    from nflsim.players import tables as PT

    O = len(PT.OUTCOMES)
    d = pd.DataFrame({"player_id": [f"p{i}" for i in range(len(pos_list))], "pos": pos_list,
                      "p_target": [0.0 if p == "QB" else 0.2 for p in pos_list],
                      "p_carry": [0.1 if p == "QB" else 0.6 if p == "RB" else 0.02 for p in pos_list]})
    for j in range(O):
        d[f"prof{j}"] = 1.0 / O
    d["qb"] = [i == qb_at for i in range(len(pos_list))]
    return d


@pytest.mark.slow
def test_the_player_layer_assigns_plays_without_changing_the_game():
    from nflsim.data import load
    from nflsim.players.slate import Slate, STATS
    from nflsim.sim import engine as E
    from nflsim.sim.pregame import season_setup

    ds = load()
    tb = season_setup(ds, ds.current_season).tb
    start = E.kickoff_start()
    one = pd.DataFrame(index=["base"], columns=["QB", "RB", "WR", "TE"], data=1.0)
    team = _slate_team(["QB", "RB", "WR", "WR", "TE"], qb_at=0)
    y0, p0 = E.simulate(tb, start, 2000, seed=5, points=True)
    sl = Slate.build([{0: team, 1: team}], one, one)
    y1, p1 = E.simulate(tb, start, 2000, seed=5, points=True, players=sl)
    assert np.array_equal(y0, y1) and np.array_equal(p0, p1)  # its own random stream
    res = sl.result[0]
    rec = res[:, :, :, STATS.index("rec_yds")].sum(2)
    # the receivers' yards are the starter's, plus whatever a backup threw after he left (now and then a loss)
    assert np.mean(np.abs(rec - y1[0]) < 1e-9) > 0.8 and np.mean(rec >= y1[0] - 1e-9) > 0.99
    assert res[:, :, 0, STATS.index("targets")].sum() == 0  # the QB has no target share
    assert (res[:, :, :, STATS.index("rec_td")].sum(2) + res[:, :, :, STATS.index("rush_td")].sum(2)).sum() > 0
    first = sl.first_td[0]
    assert ((first >= -1) & (first < 2 * sl.size)).all()


def test_exits_scale_with_the_time_left_and_an_out_player_gets_nothing():
    from nflsim.players.slate import Slate

    one = pd.DataFrame(index=["base"], columns=["QB", "RB", "WR", "TE"], data=1.0)
    team = _slate_team(["QB", "RB", "WR"], qb_at=0)
    sl = Slate.build([{0: team, 1: team}], one, one)
    sl.exit_h[:] = 0.5
    n = 20000
    sl.begin(n, seed=1, clock=np.full(n, 1800.0))  # halftime, he hasn't left: leaves with .5 * .5 / (.5 + .25) = 1/3
    left = sl._exit[:, 0, 1] >= 0
    assert abs(left.mean() - 1 / 3) < 0.02 and (sl._exit[left, 0, 1] <= 1800).all()
    assert abs(sl._role[:, 0, 1].mean() - 1.0) < 0.02  # the role multiplier averages 1
    out = team.assign(out=[False, False, True])
    sl2 = Slate.build([{0: out, 1: team}], one, one)
    assert (sl2.tw[0, 0, :, 2] == 0).all() and (sl2.cw[0, 0, :, 2] == 0).all() and (sl2.tw[0, 1, :, 2] > 0).all()
