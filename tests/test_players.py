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
