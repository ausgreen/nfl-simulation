"""Hosted worker on recorded feeds: what it publishes, when it re-simulates, and that one game's failure doesn't
stop the others. In-game states are synthesized from the week-5 snapshot (BUF @ LA, recorded before kickoff)."""

import copy
import gzip
import json
import time
from pathlib import Path

import pytest

from nflsim.hosted.publish import LocalDir, S3Compatible, max_age
from nflsim.hosted.pages import render
from nflsim.hosted.worker import CHART_PAGE, EDGES_PAGE, GAME_PAGE, PAGE, WATCH_PAGE, Worker, prices_at, props_at, read_history
from nflsim.hosted import worker
from nflsim.live import espn, feed

SNAPSHOT = Path(__file__).parent / "fixtures" / "week5_snapshot.jsonl.gz"
PRE = "401872994"  # BUF @ LA, before kickoff in the snapshot
POST = "401872980"  # TB @ DAL, final
SCOREBOARD = f"{espn.BASE}/scoreboard"

pytestmark = pytest.mark.slow  # runs the simulator


def _snapshot():
    with gzip.open(SNAPSHOT, "rt", encoding="utf-8") as f:
        return {r["url"]: r for r in map(json.loads, f)}


def _in_game(sb, event, *, period, clock, down, togo, spot, text, home_score=0, away_score=0):
    """The scoreboard with `event` in progress: LA ball at `spot` (LA's own side)."""
    sb = copy.deepcopy(sb)
    ev = next(e for e in sb["events"] if e["id"] == event)
    ev["status"].update(period=period, clock=float(clock), displayClock=f"{clock // 60}:{clock % 60:02d}")
    ev["status"]["type"].update(state="in", shortDetail=f"{clock // 60}:{clock % 60:02d} - {period}")
    c = ev["competitions"][0]
    t = {x["homeAway"]: x for x in c["competitors"]}
    t["home"]["score"], t["away"]["score"] = str(home_score), str(away_score)
    c["situation"] = {"possession": t["home"]["team"]["id"], "down": down, "distance": togo,
                      "possessionText": f"LA {spot}", "lastPlay": {"text": text}}
    return sb


def _recording(path, *scoreboards, step=5.0, extra=()):
    """A recording: the snapshot at t0, then each scoreboard `step` seconds apart, plus `extra` rows
    ({"t": seconds after t0, "url", "body"})."""
    snap = _snapshot()
    t0 = snap[SCOREBOARD]["t"]
    rows = list(snap.values()) + [{"t": t0 + step * (i + 1), "url": SCOREBOARD, "body": sb}
                                  for i, sb in enumerate(scoreboards)] + [{**r, "t": t0 + r["t"]} for r in extra]
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return t0


class Spy(LocalDir):
    def __init__(self, root):
        super().__init__(root)
        self.puts = []

    def put(self, path, data, content_type, max_age):
        self.puts.append(path)
        super().put(path, data, content_type, max_age)


@pytest.fixture(scope="module")
def model():
    from nflsim.data import load
    from nflsim.live.app import LiveModel

    return LiveModel(load())


@pytest.fixture
def replay():
    def use(path):
        rp = feed.Replay(path)
        espn.use(rp)
        return rp
    yield use
    espn.use(feed.Live())


def _worker(tmp_path, model, only):
    from nflsim.data import load

    return Worker(load(), Spy(tmp_path / "site"), only=set(only), model=model, log=lambda *a: None)


def test_first_tick_publishes_page_games_state_and_status(tmp_path, model, replay):
    replay(SNAPSHOT)
    w = _worker(tmp_path, model, [PRE, POST])
    w.start()
    assert w.tick() == 2
    site = tmp_path / "site"
    assert (site / "index.html").read_bytes() == render(PAGE).encode()
    assert {g["event"] for g in json.loads((site / "games.json").read_text())} == {PRE, POST}
    pre, post = (json.loads((site / "state" / f"{e}.json").read_text()) for e in (PRE, POST))
    assert pre["status"] == "pre" and pre["now"] == "Kickoff · LA receives" and 0 < pre["homeWin"] < 1
    assert post["now"] == "Final" and post["homeWin"] in (0.0, 1.0)
    status = json.loads((site / "status.json").read_text())
    assert status["errors"] == {} and status["live"] == 0
    assert status["skew"] > 60  # a replay's clock runs behind the viewer's, and the pages correct for it
    cards = {c["event"]: c for c in json.loads((site / "summary.json").read_text())}
    assert cards[PRE]["homeWin"] == pre["homeWin"] and len(cards[PRE]["qbs"]) == 2 and cards[POST]["state"] == "post"
    assert (site / "game.html").read_bytes() == render(GAME_PAGE).encode()
    assert (site / "edges.html").read_bytes() == render(EDGES_PAGE).encode()
    assert (site / "watch.html").read_bytes() == render(WATCH_PAGE).encode()


def test_unchanged_games_are_not_recomputed_or_republished(tmp_path, model, replay):
    rp = replay(SNAPSHOT)
    w = _worker(tmp_path, model, [PRE, POST])
    w.start()
    w.tick()
    before = len(w.publisher.puts)
    rp.advance(5)
    assert w.tick() == 0
    assert w.publisher.puts[before:] == ["status.json"]  # the heartbeat moves; nothing else changed


def test_prices_are_published_when_they_change(tmp_path, model, replay):
    replay(SNAPSHOT)
    stafford = {"1": {"LA": [{"qb": "Matthew Stafford"}]}, "2": {"KC": []}}
    quotes = [{"1": {"LA": []}, "2": {"KC": []}}, {"1": {"LA": []}, "2": {"KC": []}}, stafford, {"1": stafford["1"]}]
    w = _worker(tmp_path, model, [POST])
    w.prices, w.prices_every, w.history = lambda games: quotes.pop(0), 0.0, tmp_path / "history"
    w._logs = lambda g, now: True  # here: every game's prices (test_history_only_around_games has the window)
    w.start()
    for _ in range(4):
        w.tick()
    assert w.publisher.puts.count("kalshi.json") == 3
    (day,) = (tmp_path / "history").iterdir()
    recs = read_history(day)
    kal = [r for r in recs if r["kind"] == "kalshi"]
    assert [r.get("partial") for r in kal] == [None, True, True]
    assert kal[1]["prices"] == {"1": stafford["1"]} and kal[2]["prices"] == {} and kal[2]["gone"] == ["2"]
    assert [p for _, p in prices_at(recs)] == [{"1": {"LA": []}, "2": {"KC": []}}, stafford, {"1": stafford["1"]}]
    state = [r for r in recs if r["kind"] == "state"]
    assert len(state) == 1 and state[0]["card"]["event"] == POST and state[0]["card"]["qbs"]
    assert json.loads((tmp_path / "site" / "kalshi.json").read_text()) == {"1": stafford["1"]}



def test_player_markets_are_logged_market_by_market(tmp_path, model, replay):
    replay(SNAPSHOT)
    m = lambda bid: {"stat": "rec_yds", "player": "Puka Nacua", "team": "LA", "line": 60, "bid": bid, "ask": 0.6, "last": None}
    books = [{"1": {"A": m(0.5), "B": m(0.3)}}, {"1": {"A": m(0.5), "B": m(0.3)}}, {"1": {"A": m(0.52), "B": m(0.3)}},
             {"1": {"A": m(0.52)}}]
    w = _worker(tmp_path, model, [POST])
    w.prices, w.prices_every, w.history = (lambda games: {}), 0.0, tmp_path / "history"
    w.props = lambda games: books.pop(0)
    w._logs = lambda g, now: True
    w.start()
    for _ in range(4):
        w.tick()
    (day,) = (tmp_path / "history").iterdir()
    recs = [r for r in read_history(day) if r["kind"] == "props"]
    assert [r.get("partial") for r in recs] == [None, True, True]  # the unchanged second tick logs nothing
    assert recs[1]["prices"] == {"1": {"A": m(0.52)}} and recs[2]["prices"] == {} and recs[2]["gone"] == {"1": ["B"]}
    assert [p for _, p in props_at(recs)] == [{"1": {"A": m(0.5), "B": m(0.3)}}, {"1": {"A": m(0.52), "B": m(0.3)}},
                                             {"1": {"A": m(0.52)}}]
    assert "props.json" not in w.publisher.puts  # logged, not published

def test_history_only_around_games(tmp_path, model, replay):
    """The history has a game from `history_before` before kickoff, while in progress, and its final card (8 hours)."""
    replay(SNAPSHOT)  # BUF @ LA starts 7.8 h after the snapshot; TB @ DAL ended 3.5 days before it
    n = iter(range(100))
    w = _worker(tmp_path, model, [PRE, POST])
    w.prices, w.prices_every, w.history = (lambda games: {PRE: {"LA": [next(n)]}, POST: {"DAL": [next(n)]}}), 0.0, tmp_path / "history"
    w.start()
    w.tick()
    assert not (tmp_path / "history").exists()  # neither game is in its window: nothing logged
    w.history_before = 8 * 3600  # BUF @ LA now is
    w.tick()
    (day,) = (tmp_path / "history").iterdir()
    recs = read_history(day)
    assert {ev for r in recs if r["kind"] == "kalshi" for ev in r["prices"]} == {PRE}
    assert [r["card"]["event"] for r in recs if r["kind"] == "state"] == [PRE]  # its state once, on entering the window
    games = {g["event"]: g for g in w._games(espn.scoreboard())}
    kick = worker._kickoff(games[PRE])
    w.history_before = 900.0
    g = dict(games[PRE])
    assert w._logs({**g, "state": "pre"}, kick - 600) and not w._logs({**g, "state": "pre"}, kick - 1200)
    assert w._logs({**g, "state": "in"}, kick + 3600)
    assert w._logs({**g, "state": "post"}, kick + 4 * 3600) and not w._logs({**g, "state": "post"}, kick + 9 * 3600)


def _with_passing(summary, team, name, espn_id, comp_att, yds):
    """The summary with one passer's line in the box score."""
    summary = copy.deepcopy(summary)
    summary.setdefault("boxscore", {})["players"] = [{"team": {"abbreviation": team}, "statistics": [
        {"name": "passing", "labels": ["C/ATT", "YDS"],
         "athletes": [{"athlete": {"displayName": name, "id": espn_id}, "stats": [comp_att, str(yds)]}]}]}]
    return summary


def test_a_new_play_is_simulated_once_and_again_when_the_box_score_catches_up(tmp_path, model, replay):
    snap = _snapshot()
    sb, url = snap[SCOREBOARD]["body"], f"{espn.BASE}/summary?event={PRE}"
    kick = _in_game(sb, PRE, period=1, clock=900, down=1, togo=10, spot=25, text="Kickoff, touchback.")
    play = _in_game(sb, PRE, period=1, clock=861, down=1, togo=10, spot=37, text="Stafford pass to Nacua for 12 yards.")
    late = _with_passing(snap[url]["body"], "LAR", "Matthew Stafford", "12483", "1/1", 12)
    t0 = _recording(tmp_path / "r.jsonl.gz", kick, play, extra=[{"t": 22, "url": url, "body": late}])
    rp = replay(tmp_path / "r.jsonl.gz")
    w = _worker(tmp_path, model, [PRE])
    w.start()
    counts = []
    # kickoff state at +5, the pass at +10; its yards reach the box score at +22, read by the 4 s poll at +25
    for t in (0, 5, 10, 15, 20, 25, 30, 35, 40):
        rp.seek(t0 + t)
        counts.append(w.tick())
    assert counts == [1, 1, 1, 0, 0, 1, 0, 0, 0]
    state = json.loads((tmp_path / "site" / "state" / f"{PRE}.json").read_text())
    assert state["status"] == "in" and state["now"] == "LA ball · 1st & 10 at LA 37"
    assert next(q for q in state["qbs"] if q["team"] == "LA")["yds"] == 12
    assert json.loads((tmp_path / "site" / "status.json").read_text())["live"] == 1
    series = json.loads((tmp_path / "site" / "series" / f"{PRE}.json").read_text())  # the chart's chances over time
    assert series["home"] == "LA" and series["model"]["win"] and series["names"]["qb:LA"] == "Matthew Stafford"


def test_overtime_is_simulated(tmp_path, model, replay):
    sb = _snapshot()[SCOREBOARD]["body"]
    ot = _in_game(sb, PRE, period=5, clock=480, down=2, togo=5, spot=40, text="Run for 3 yards.",
                  home_score=34, away_score=34)
    t0 = _recording(tmp_path / "r.jsonl.gz", ot)
    rp = replay(tmp_path / "r.jsonl.gz")
    w = _worker(tmp_path, model, [PRE])
    w.start()
    rp.seek(t0 + 5)
    assert w.tick() == 1
    state = json.loads((tmp_path / "site" / "state" / f"{PRE}.json").read_text())
    assert state["overtime"] and state["clock"] == "OT 8:00" and state["now"] == "LA ball · 2nd & 5 at LA 40"
    assert 0 < state["homeWin"] < 1 and state["next"] and state["drive"]["outcomes"]
    assert all(q["median"] >= q["yds"] and q["lines"] for q in state["qbs"])
    assert all(q["state"] == "done" for q in state["quarters"])
    sc = state["scores"]  # overtime counts in the game and the 2nd half, not in the 4th quarter
    assert sc["game"]["total"][0] >= 68 and len(sc["game"]["margin"][1]) > 1 and len(sc["2H"]["total"][1]) > 1
    assert len(sc["4Q"]["total"][1]) == 1 and sum(sc["game"]["home"][1]) == sc["game"]["home"][2]
    # likely ranges: the margin with one QB hot and the other cold, both ways; totals with both cold, both hot
    def mean(p):
        return sum((p[0] + i) * c for i, c in enumerate(p[1])) / p[2]
    lo, hi = sc["game"]["margin_band"]
    assert mean(lo) < mean(sc["game"]["margin"]) < mean(hi)
    lo, hi = sc["game"]["total_band"]
    assert mean(lo) <= mean(sc["game"]["total"]) <= mean(hi) and set(sc["game"]) >= {"home_band", "away_band"}


def test_pregame_states_refresh_hourly(tmp_path, model, replay):
    rp = replay(SNAPSHOT)
    w = _worker(tmp_path, model, [PRE])
    w.start()
    w.tick()
    rp.advance(3599)
    assert w.tick() == 0
    rp.advance(1)
    assert w.tick() == 1


def test_one_failing_game_does_not_stop_the_others(tmp_path, model, replay, monkeypatch):
    rp = replay(SNAPSHOT)
    w = _worker(tmp_path, model, [PRE, POST])
    real = model.compute_state
    monkeypatch.setattr(model, "compute_state",
                        lambda s, ov=None: (_ for _ in ()).throw(RuntimeError("boom")) if s["event"] == POST else real(s, ov))
    w.start()
    w.tick()
    site = tmp_path / "site"
    assert (site / "state" / f"{PRE}.json").exists() and not (site / "state" / f"{POST}.json").exists()
    assert json.loads((site / "status.json").read_text())["errors"] == {POST: "RuntimeError: boom"}
    monkeypatch.setattr(model, "compute_state", real)
    w.tick()
    assert not (site / "state" / f"{POST}.json").exists()  # not retried right away
    rp.advance(w.retry)
    w.tick()  # retried after `retry` seconds, error cleared
    assert (site / "state" / f"{POST}.json").exists()
    assert json.loads((site / "status.json").read_text())["errors"] == {}


def test_polls_slowly_between_game_windows(tmp_path, model, replay):
    rp = replay(SNAPSHOT)  # BUF @ LA kicks off 2026-10-13T00:15Z; the snapshot is from earlier that day
    w = _worker(tmp_path, model, [PRE, POST])
    w.start()
    w.tick()
    kickoff = 1791850500.0  # 2026-10-13T00:15:00Z
    assert rp.now() < kickoff - w.soon and w.interval == w.idle_every
    rp.seek(kickoff - w.soon + 1)
    w.tick()
    assert w.interval == w.every
    assert json.loads((tmp_path / "site" / "status.json").read_text())["every"] == w.every


@pytest.mark.parametrize("path,seconds", [("state/1.json", 3), ("games.json", 3), ("status.json", 0), ("index.html", 300)])
def test_cache_times(path, seconds):
    assert max_age(path) == seconds


def test_pages_have_no_corrections_and_use_relative_urls():
    home, game, edges, watch = (render(p) for p in (PAGE, GAME_PAGE, EDGES_PAGE, WATCH_PAGE))
    for html in (home, game, edges, watch):
        for gone in ("<form", "/api/", "overrides", "live:fix", "KALSHI_", "portfolio"):  # nothing asks for an account
            assert gone not in html
        assert '<a href="watch.html"' in html  # every page has the Watch list tab
    for used in ('getJSON("games.json")', "getJSON(`state/", 'getJSON("status.json")'):
        assert used in game
    assert 'SUMMARY = "summary.json", GAME = "game.html"' in home


def test_published_pages_are_whole_files():
    for page in (PAGE, GAME_PAGE, EDGES_PAGE, WATCH_PAGE, CHART_PAGE):
        html = render(page)
        assert "/*@" not in html and "<!--@" not in html
        assert "const nfl =" in html and "--accent:" in html
        assert html.count(' aria-current="page">') == 1 and html.count('class="tabs"') == 1


def test_r2_publisher_sends_cache_headers():
    import boto3
    from botocore.stub import Stubber

    client = boto3.client("s3", endpoint_url="https://acct.r2.cloudflarestorage.com", region_name="auto",
                          aws_access_key_id="k", aws_secret_access_key="s")
    pub = S3Compatible.from_env({"R2_BUCKET": "nflsim", "R2_ACCOUNT_ID": "acct", "R2_ACCESS_KEY_ID": "k",
                                 "R2_SECRET_ACCESS_KEY": "s"}, client=client)
    with Stubber(client) as stub:
        for key, ctype, cache in (("state/1.json", "application/json", "public, max-age=3"),
                                  ("status.json", "application/json", "no-cache")):
            stub.add_response("put_object", {}, {"Bucket": "nflsim", "Key": key, "Body": b"{}", "ContentType": ctype,
                                                 "CacheControl": cache})
        pub.put("state/1.json", b"{}", "application/json", max_age("state/1.json"))
        pub.put("status.json", b"{}", "application/json", max_age("status.json"))
        stub.assert_no_pending_responses()


def test_r2_publisher_names_missing_settings():
    with pytest.raises(SystemExit, match="R2_SECRET_ACCESS_KEY, R2_ACCOUNT_ID"):
        S3Compatible.from_env({"R2_BUCKET": "nflsim", "R2_ACCESS_KEY_ID": "k"}, client=object())


def test_pregame_expectations_are_recomputed_except_for_games_under_way(tmp_path, model, replay, monkeypatch):
    replay(SNAPSHOT)
    w = _worker(tmp_path, model, [PRE, POST])
    w.start()
    w.tick()
    before = json.loads((tmp_path / "site" / "state" / f"{PRE}.json").read_text())
    (season, week), = w.weeks
    old = model.preds(season, week).reset_index()
    saved = dict(model.week_preds), dict(model.params)
    # the recomputation writes its own copy of the week's file, and the "new data" gives every QB 40 more yards
    monkeypatch.setattr(model, "_preds_path", lambda s, wk: tmp_path / "preds.parquet")
    monkeypatch.setattr(model, "compute_preds", lambda s, wk: old.assign(mu=old.mu + 40.0))
    try:
        w.preds_every = 3600.0
        w.tick()  # starts the recomputation
        w._job.join()
        w.tick()  # applies it, then recomputes the game still to start
        after = json.loads((tmp_path / "site" / "state" / f"{PRE}.json").read_text())
        p = model.preds(season, week)
    finally:
        model.week_preds, model.params = saved
    final = next(g for g in espn.games() if g["event"] == POST)
    for t in (final["home"], final["away"]):  # the game that's over keeps its numbers
        assert p.loc[t, "mu"] == old.set_index("team").loc[t, "mu"]
    for q0, q1 in zip(before["qbs"], after["qbs"]):
        assert q1["mu"] == pytest.approx(q0["mu"] + 40.0)
        assert sum(l["p"] for l in q1["lines"]) > sum(l["p"] for l in q0["lines"])
    status = json.loads((tmp_path / "site" / "status.json").read_text())
    assert status["data"]["projections"] is not None and status["data"]["stats"] is not None


def test_simulation_processes_publish_the_same_states(tmp_path, model, replay):
    rp = replay(SNAPSHOT)
    one = _worker(tmp_path / "one", model, [PRE, POST])
    one.start()
    assert one.tick() == 2
    two = _worker(tmp_path / "two", model, [PRE, POST])
    two.procs = 2
    two.start()
    try:
        assert two.tick() == 2
        rp.advance(5)
        assert two.tick() == 0  # nothing changed: nothing simulated, the processes stay up
        assert len(two._lanes) == 2 and sorted(two._lane_of.values()) == [0, 1]  # one game in each
    finally:
        two._restart_pool()
    for ev in (PRE, POST):
        a = json.loads((tmp_path / "one" / "site" / "state" / f"{ev}.json").read_text())
        b = json.loads((tmp_path / "two" / "site" / "state" / f"{ev}.json").read_text())
        assert a == b


def test_a_simulation_process_forgets_only_the_changed_games(monkeypatch):
    import threading
    from types import SimpleNamespace

    from nflsim.hosted import worker as W

    m = SimpleNamespace(lock=threading.RLock(), week_preds={(2026, 8): "old", (2026, 7): "keep"},
                        params={"2026_08_SF_ATL": 1, "2026_08_GB_DET": 2, "2026_07_SF_KC": 3})
    monkeypatch.setattr(W, "_MODEL", m)
    W._child_forget(2026, 8, ["ATL"])
    assert m.week_preds == {(2026, 7): "keep"}
    assert m.params == {"2026_08_GB_DET": 2, "2026_07_SF_KC": 3}


def test_with_the_kalshi_feed_a_live_game_takes_its_state_from_it_and_falls_back_to_espn(tmp_path, model, replay, monkeypatch):
    from nflsim.live import kalshi_feed

    snap = _snapshot()
    kick = _in_game(snap[SCOREBOARD]["body"], PRE, period=1, clock=900, down=1, togo=10, spot=25, text="Kickoff, touchback.")
    t0 = _recording(tmp_path / "r.jsonl.gz", kick)
    rp = replay(tmp_path / "r.jsonl.gz")
    rp.seek(t0 + 5)
    w = _worker(tmp_path, model, [PRE])
    w.feed = "kalshi"
    w.start()
    # Kalshi's feed is ahead of ESPN's scoreboard: Stafford has already completed a pass for 12 yards
    m = {"id": "m", "home_id": "LA", "away_id": "BUF"}
    plays = {"pbp": {"periods": [{"period_number": 1, "events": [{"plays": [
        {"sequence": 1, "clock": "15:00", "play_type": "kickoff", "possession": "BUF", "play_id": "1", "home_points": 0,
         "away_points": 0, "description": "T.Bass kicks off from BUF 35 to the LA END ZONE. Touchback at LA 35."},
        {"sequence": 2, "clock": "14:55", "play_type": "pass", "possession": "LA", "play_id": "2", "home_points": 0,
         "away_points": 0, "description": "Matthew Stafford pass complete to the right to Puka Nacua for 12 yards to the LA 47."}]}]}]}}
    details = {"last_play": {"play_id": "2"}, "quarter": 1, "clock": "14:30",
               "situation": {"down": 1, "yfd": 10, "yardline": 47, "side_team_id": "LA", "possession_team_id": "LA"}}
    monkeypatch.setattr(kalshi_feed, "milestone", lambda *a: m)
    monkeypatch.setattr(kalshi_feed, "fetch", lambda m: (details, plays))
    assert w.tick() == 1
    state = json.loads((tmp_path / "site" / "state" / f"{PRE}.json").read_text())
    assert next(q for q in state["qbs"] if q["team"] == "LA")["yds"] == 12 and state["now"] == "LA ball · 1st & 10 at LA 47"
    assert w.tick() == 0  # nothing changed
    # Kalshi's feed fails: the game goes on from ESPN's scoreboard and summary
    monkeypatch.setattr(kalshi_feed, "fetch", lambda m: (_ for _ in ()).throw(TimeoutError("no answer")))
    assert w.tick() == 1
    state = json.loads((tmp_path / "site" / "state" / f"{PRE}.json").read_text())
    assert state["now"] == "LA ball · 1st & 10 at LA 25"


def test_expectations_are_recomputed_once_just_before_a_kickoff(tmp_path, model, replay, monkeypatch):
    from nflsim.hosted.worker import _kickoff

    replay(SNAPSHOT)
    w = _worker(tmp_path, model, [PRE])
    w.start()
    w.tick()
    calls = []
    monkeypatch.setattr(model, "compute_preds", lambda s, wk: calls.append((s, wk)) or model.preds(s, wk).reset_index())
    monkeypatch.setattr(model, "_preds_path", lambda s, wk: tmp_path / "preds.parquet")
    saved = dict(model.week_preds), dict(model.params)
    try:
        w.preds_every = 1e9  # the regular run is far off
        w.preds_at = time.time()
        game = next(g for g in espn.games() if g["event"] == PRE)
        w.pre_kick = _kickoff(game) - espn.source.now() - 60  # kickoff is just outside the window: nothing yet
        w.tick()
        assert w._job is None and not calls
        w.pre_kick += 120  # inside it: one recomputation
        w.tick()
        w._job.join()
        w.tick()
        assert len(calls) == 1 and PRE in w._kicked
        w.tick()  # not again for the same game
        assert w._job is None and len(calls) == 1
    finally:
        model.week_preds, model.params = saved


def test_pages_run_in_a_browser(tmp_path, model, replay):
    """Every published page in headless Chrome: no script errors, and the main parts show up and respond (a page
    script can break in ways only a browser sees, as moving the shared helpers once did)."""
    sync_api = pytest.importorskip("playwright.sync_api")
    import functools
    import http.server
    import threading

    replay(SNAPSHOT)
    w = _worker(tmp_path, model, [PRE, POST])
    w.start()
    w.tick()
    site = tmp_path / "site"
    # the pregame game, made a game in progress, and Kalshi prices for it (replays publish none)
    st = json.loads((site / "state" / f"{PRE}.json").read_text())
    st.update(status="in", detail="8:00 - 2nd", clock="Q2 8:00", score={"away": 7, "home": 3}, lastPlay="A run for 4 yards.",
              ball={"team": st["home"], "kick": False, "situation": "2nd & 6 at LA 40"})
    st["quarters"][0].update(state="done", home=3.0, away=7.0)
    st["quarters"][1]["state"] = "live"
    (site / "state" / f"{PRE}.json").write_text(json.dumps(st))
    for name, key in (("games.json", "state"), ("summary.json", "state")):
        rows = json.loads((site / name).read_text())
        for g in rows:
            if g["event"] == PRE:
                g.update({key: "in", "detail": st["detail"], "clock": st["clock"], "awayScore": 7, "homeScore": 3,
                          "score": st["score"], "ball": st["ball"]})
        (site / name).write_text(json.dumps(rows))
    q = st["qbs"][0]
    lines = {str(ln["line"]): {"ask": round(min(max(ln["p"], 0.05), 0.95), 2), "bid": round(min(max(ln["p"] - 0.03, 0.02), 0.9), 2),
                               "last": None, "ticker": f"T-{ln['line']}"} for ln in q["lines"]}
    win = {"part": "game", "kind": "win", "team": st["home"], "x": None, "ask": 0.5, "bid": 0.47, "last": None,
           "ticker": "T-WIN", "url": "https://kalshi.com"}
    (site / "kalshi.json").write_text(json.dumps({PRE: {q["team"]: [{"qb": q["qb"], "url": "https://kalshi.com", "lines": lines}],
                                                        "scores": [win]}}))

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site))
    handler.log_message = lambda *a: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}/"
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome")
        except Exception as e:  # no Chrome on this machine
            pytest.skip(f"no Chrome: {e}")
        errors = []
        page = browser.new_page()
        page.on("pageerror", lambda e: errors.append(f"{page.url}: {e}"))

        def visit(path, ready):
            page.goto(base + path)
            page.wait_for_selector(ready, timeout=10000)

        visit("", ".card")
        assert page.locator(".card").count() == 2 and page.locator(".card.live").count() == 1
        visit(f"game.html?event={PRE}", "#head .box")
        assert "7" in page.locator("#head h1").inner_text() and page.locator("#head .wp").count() == 1
        assert not page.locator("#play").is_hidden() and page.locator("#next tr").count() > 1
        page.locator("button.watch").first.click()
        assert page.evaluate("JSON.parse(localStorage.getItem('nflsim:watch')).length") == 1
        page.click('#mkt button[data-set="scores"]')
        assert page.locator("#lines-rows tr").count() >= 2
        visit(f"game.html?event={POST}", "#head .recap")
        assert page.locator("#play").is_hidden()
        visit("edges.html", "#rows tr td")
        page.select_option("#favor", "all")
        assert page.locator("#rows tr").count() >= 2
        visit("watch.html", "#rows tr td")
        assert page.locator("#rows button.remove").count() == 1
        visit(f"chart.html?event={PRE}", "#chart p")  # no chances recorded yet: says so
        browser.close()
    srv.shutdown()
    assert errors == []
