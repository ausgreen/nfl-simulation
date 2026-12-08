import numpy as np
import pandas as pd

from nflsim import kalshi
from nflsim.live import espn
from nflsim.live.app import card_players
from nflsim.players import live as PL
from nflsim.players import tables as PT


def _setup():
    prof = {f"prof{i}": 1 / len(PT.OUTCOMES) for i in range(len(PT.OUTCOMES))}
    rows = [dict(player_id="1", name="Chris Godwin Jr.", team="TB", pos="WR", recent=True, p_target=0.2, p_carry=0.0, **prof),
            dict(player_id="2", name="Bucky Irving", team="TB", pos="RB", recent=True, p_target=0.1, p_carry=0.6, **prof),
            dict(player_id="3", name="Old Guy", team="TB", pos="WR", recent=False, p_target=0.1, p_carry=0.0, **prof),
            dict(player_id="4", name="Baker Mayfield", team="TB", pos="QB", recent=True, p_target=0.0, p_carry=0.05, **prof),
            dict(player_id="5", name="Hurt Guy", team="TB", pos="TE", recent=True, p_target=0.1, p_carry=0.0, **prof)]
    s = pd.DataFrame(rows)
    s["key"] = s.name.map(PL.name_key)
    pri = {"WR": {"target": 0.05, "carry": 0.0, "profile": np.full(len(PT.OUTCOMES), 1 / len(PT.OUTCOMES))}}
    return PL.PlayerSetup(2026, s, pd.DataFrame(), pd.DataFrame(), (0.11, 0.02), pri)


def test_name_key_matches_espn_kalshi_and_nflverse_spellings():
    assert PL.name_key("Chris Godwin Jr.") == PL.name_key("Chris Godwin") == "chris godwin"
    assert PL.name_key("James Cook III") == "james cook"
    assert PL.name_key("D.J. Moore") == PL.name_key("DJ Moore")


def test_game_players_recent_actives_less_the_out_plus_the_box_score():
    ps = _setup()
    box = [("Chris Godwin", "e1", {"targets": 3, "receptions": 2, "rec_yds": 31}),
           ("New Guy", "e9", {"targets": 1, "receptions": 1, "rec_yds": 12})]
    d = PL.game_players(ps, "TB", box=box, out=["Hurt Guy"], qb="Baker Mayfield")
    assert set(d.name) == {"Chris Godwin", "Bucky Irving", "Baker Mayfield", "New Guy", "Stand-in TE"}  # not the old or the hurt one
    g = d.set_index("name")
    assert g.loc["Chris Godwin", "now_rec_yds"] == 31 and g.loc["Chris Godwin", "now_targets"] == 3
    assert g.loc["New Guy", "p_target"] == 0.05  # no history: his position's average share
    assert bool(g.loc["Baker Mayfield", "qb"]) and not g.qb.drop("Baker Mayfield").any()


def test_skill_players_from_an_espn_summary():
    sm = {"boxscore": {"players": [{"team": {"abbreviation": "TB"}, "statistics": [
        {"name": "receiving", "labels": ["REC", "YDS", "AVG", "TD", "LONG", "TGTS"],
         "athletes": [{"athlete": {"id": "7", "displayName": "Mike Evans"}, "stats": ["3", "45", "15.0", "1", "22", "5"]}]},
        {"name": "rushing", "labels": ["CAR", "YDS", "AVG", "TD", "LONG"],
         "athletes": [{"athlete": {"id": "7", "displayName": "Mike Evans"}, "stats": ["1", "-2", "-2.0", "0", "-2"]}]}]}]},
        "injuries": [{"team": {"abbreviation": "TB"}, "injuries": [
            {"status": "Out", "athlete": {"displayName": "Hurt Guy"}},
            {"status": "Questionable", "athlete": {"displayName": "Maybe Guy"}}]}]}
    skill, out = espn.skill_players(sm)
    assert skill == {"TB": [("Mike Evans", "7", {"receptions": 3.0, "rec_yds": 45.0, "rec_td": 1.0, "targets": 5.0,
                                                  "carries": 1.0, "rush_yds": -2.0, "rush_td": 0.0})]}
    assert out == {"TB": ["Hurt Guy"]}


def test_card_players_keeps_the_whole_grid_less_trailing_zeros():
    grid = {c: list(v) for c, v in PL.SHOWN.items()}
    p = {"id": "1", "name": "A", "pos": "WR", "now": {s: 0.0 for s in ("targets", "receptions", "rec_yds", "rec_td",
                                                                           "carries", "rush_yds", "rush_td")},
         "stats": {s: {"mean": 2.0} for s in ("targets", "receptions", "rec_yds", "carries", "rush_yds")},
         "p": {"rec_yds": [max(0.0, 1 - L / 100) for L in grid["rec_yds"]], "receptions": [1 - L / 16 for L in grid["receptions"]]}}
    teams, lines = card_players({"players": [{"team": "TB", "players": [p]}], "playerLines": grid})
    q = teams[0]["players"][0]
    assert lines["receptions"] == grid["receptions"] and q["p"]["receptions"][lines["receptions"].index(15)] == 1 / 16  # 13+ etc.
    assert q["p"]["rec_yds"][lines["rec_yds"].index(50)] == 0.5 and q["p"]["rec_yds"][-1] == 0 and len(q["p"]["rec_yds"]) == 20
    assert "rush_yds" not in q["p"] and set(q["now"]) == {"rec_yds", "receptions", "rush_yds"}


def test_with_players_adds_each_games_player_markets(monkeypatch):
    monkeypatch.setitem(kalshi._slugs, "KXNFLRECYDS", "pro-football-receiving-yards")
    monkeypatch.setitem(kalshi._slugs, "KXNFLREC", "pro-football-player-receptions")
    q = kalshi.with_players({"e1": {"scores": []}}, {"e1": {"KXNFLRECYDS-X-Y-50": {"stat": "rec_yds", "line": 50}},
                                                      "e2": {"KXNFLREC-X-Z-3": {"stat": "receptions", "line": 3}}})
    assert q["e1"]["scores"] == [] and q["e1"]["players"][0]["ticker"] == "KXNFLRECYDS-X-Y-50"
    assert q["e1"]["players"][0]["url"] == "https://kalshi.com/markets/kxnflrecyds/pro-football-receiving-yards/kxnflrecyds-x"
    assert q["e2"]["players"][0]["line"] == 3


def test_missing_yards_for_listed_out_receivers_and_backs_not_qbs():
    ps = _setup()
    ps.shares["recent_t"] = [0.25, 0.10, 0.20, 0.0, 0.10]
    ps.shares["recent_c"] = [0.0, 0.60, 0.0, 0.10, 0.0]
    y, names = PL.missing_yards(ps, "TB", ["Chris Godwin", "Baker Mayfield", "Old Guy"])
    assert names == ["Chris Godwin Jr."]  # not the QB, not a player who hasn't played lately
    assert abs(y - PL.MISS_TARGET_YDS * 0.25) < 1e-9
    y, _ = PL.missing_yards(ps, "TB", ["Bucky Irving"])
    assert abs(y - (PL.MISS_TARGET_YDS * 0.10 + PL.MISS_CARRY_YDS * 0.60)) < 1e-9
    assert PL.missing_yards(ps, "TB", None) == (0.0, [])


def test_missing_db_points_for_listed_out_starting_dbs():
    ps = _setup()
    ps.dbs = pd.DataFrame({"team": ["TB", "TB", "DAL"], "name": ["Jamel Dean", "Antoine Winfield Jr.", "Trevon Diggs"],
                           "pay": [2.0, 6.0, 7.0]})
    ps.dbs["key"] = ps.dbs.name.map(PL.name_key)
    pts, names = PL.missing_db_points(ps, "TB", ["Antoine Winfield", "Chris Godwin", "Trevon Diggs"])
    assert names == ["Antoine Winfield Jr."]  # TB's only; not a receiver, not another team's DB
    assert abs(pts - (PL.MISS_DB_COUNT + PL.MISS_DB_PAY * 6.0)) < 1e-9
    assert PL.missing_db_points(ps, "TB", None) == (0.0, [])
    ps.dbs = None
    assert PL.missing_db_points(ps, "TB", ["Jamel Dean"]) == (0.0, [])


def test_game_players_leaves_out_who_missed_the_latest_game_until_he_shows_up():
    ps = _setup()
    ps.shares["latest"] = [False, True, False, True, True]  # Chris Godwin missed TB's latest game
    assert "Chris Godwin" not in set(PL.game_players(ps, "TB", qb="Baker Mayfield").name)
    d = PL.game_players(ps, "TB", box=[("Chris Godwin", "e1", {"targets": 1})], qb="Baker Mayfield").set_index("name")
    assert d.loc["Chris Godwin", "p_target"] == 0.2 and d.loc["Chris Godwin", "now_targets"] == 1  # back: his own share


def test_a_player_who_missed_the_latest_game_is_back_when_the_weeks_report_expects_him(tmp_path):
    (tmp_path / "nflverse").mkdir()
    pd.DataFrame([dict(season=2026, game_type="REG", week=13, team="TB", full_name="Chris Godwin Jr.", report_status=None),
                  dict(season=2026, game_type="REG", week=13, team="TB", full_name="Bucky Irving", report_status="Out"),
                  dict(season=2026, game_type="REG", week=12, team="TB", full_name="Old Guy", report_status="Questionable")]
                 ).to_csv(tmp_path / "nflverse" / "injuries.csv", index=False)
    from nflsim.data import load
    back = PL.returning(load(tmp_path), 2026, 13)
    assert back == {"TB": {"chris godwin"}}
    ps = _setup()
    ps.shares["latest"] = [False, True, False, True, True]
    assert "Chris Godwin Jr." in set(PL.game_players(ps, "TB", back=back["TB"]).name)
    assert "Chris Godwin Jr." not in set(PL.game_players(ps, "TB").name)


def test_a_listed_out_regular_leaves_part_of_his_share_to_a_stand_in_and_his_position():
    ps = _setup()
    ps.shares["latest"] = True
    base = PL.game_players(ps, "TB", qb="Baker Mayfield").set_index("name")
    assert "stand_in" not in base or not base.stand_in.astype(bool).any()  # nobody out: as before
    d = PL.game_players(ps, "TB", out=["Bucky Irving"], qb="Baker Mayfield")
    si = d[d.stand_in.astype(bool)]
    # no other back listed: his position's extra goes to the stand-in as well
    assert list(si.player_id) == ["stand-in:RB"]
    assert abs(si.p_carry.iloc[0] - (PL.STAND_IN["p_carry"] + PL.SAME_POS["p_carry"]) * 0.6) < 1e-9
    assert abs(si.p_target.iloc[0] - (PL.STAND_IN["p_target"] + PL.SAME_POS["p_target"]) * 0.1) < 1e-9
    g = d.set_index("name")
    assert g.loc["Chris Godwin Jr.", "p_target"] == 0.2  # another position: no bonus, just the proportional split
    # out after missing the latest game too: no stand-in (whoever replaced him is already listed)
    ps.shares["latest"] = [True, False, False, True, True]
    d = PL.game_players(ps, "TB", out=["Bucky Irving"], back={"bucky irving"}, qb="Baker Mayfield")
    assert not d.stand_in.astype(bool).any()
    # a new player in the box score at the stand-in's position takes its share
    ps.shares["latest"] = True
    d = PL.game_players(ps, "TB", out=["Bucky Irving"], box=[("Sean Tucker", "e5", {"carries": 2})], qb="Baker Mayfield")
    si = d[d.stand_in.astype(bool)].iloc[0]  # the box-score newcomer, with no history, is guessed a back (carries only)
    full = (PL.STAND_IN["p_carry"] + PL.SAME_POS["p_carry"]) * 0.6
    assert si.p_carry < full and "Sean Tucker" in set(d.name)


def test_chances_leave_out_the_stand_ins():
    import types
    d = pd.DataFrame([{"player_id": "1", "name": "A", "pos": "RB", "stand_in": False, **{f"now_{c}": 0.0 for c in PL.STATS}},
                      {"player_id": "stand-in:RB", "name": "Stand-in RB", "pos": "RB", "stand_in": True,
                       **{f"now_{c}": 0.0 for c in PL.STATS}}])
    res = np.ones((1, 50, 2, 2, len(PL.STATS))) * 5
    out = PL.chances(types.SimpleNamespace(result=res), 0, 0, d)
    assert [p["name"] for p in out] == ["A"]
