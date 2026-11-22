from nflsim.hosted import alerts
from nflsim.hosted.alerts import Alerts


def _card(p250=0.85, p275=0.37, clock="Q4 13:47", state="in", now="ARI ball, 2nd & 5 at LA 47"):
    lines = [{"line": 250, "p": p250}, {"line": 275, "p": p275}]
    return {"event": "9", "home": "ARI", "away": "LA", "state": state, "status": state, "clock": clock,
            "score": {"home": 6, "away": 34}, "now": now, "lastPlay": "Knight rush for 5 yards",
            "qbs": [{"team": "LA", "qb": "Matthew Stafford", "yds": 249.0, "out": False, "median": 267.0,
                     "lines": lines}]}


def _quotes(b250=0.27, a250=0.33, b275=0.04, a275=0.20):
    return {"9": {"LA": [{"qb": "Matthew Stafford", "lines": {
        "250": {"bid": b250, "ask": a250, "ticker": "STAF-250"}, "275": {"bid": b275, "ask": a275, "ticker": "STAF-275"}}}]}}


def _alerts(tmp_path, sent):
    return Alerts(tmp_path, log=lambda *_: None, send=lambda *a: sent.append(a))


def test_gap_is_outside_the_quote_only():
    assert alerts.gap(0.85, 0.27, 0.33) == 0.85 - 0.33
    assert alerts.gap(0.10, 0.27, 0.33) == 0.10 - 0.27
    assert alerts.gap(0.30, 0.27, 0.33) == 0.0
    assert alerts.gap(0.30, None, 0.33) is None


def test_alerts_once_after_the_gap_holds_then_again_when_it_grows(tmp_path):
    sent = []
    a = _alerts(tmp_path, sent)
    assert a.observe(0, [_card()], _quotes()) == []  # the gap is new: wait for HOLD
    assert a.observe(30, [_card(clock="Q4 13:30")], _quotes()) == []
    r = a.observe(61, [_card(clock="Q4 13:10")], _quotes())
    assert len(r) == 1 and r[0]["market"] == "Matthew Stafford 250+ yds"  # one alert for the QB: his largest gap
    assert r[0]["gap"] == round(0.85 - 0.33, 4)
    title, body, click, prio = sent[0]
    assert "model 85%" in title and "27-33¢" in title and "249 yds" in body and prio == 4
    assert a.observe(70, [_card(clock="Q4 13:00")], _quotes()) == []  # already sent
    bigger = _quotes(b250=0.15, a250=0.20)  # 13 pts more: again, once the game's cooldown is over
    assert a.observe(80, [_card(clock="Q4 12:50")], bigger) == []
    assert a.observe(700, [_card(clock="Q4 6:00")], bigger) != []
    assert len((tmp_path / f"{r[0]['t'][:10]}.jsonl").read_text().splitlines()) == 2


def test_a_gap_that_closes_starts_the_wait_over(tmp_path):
    sent = []
    a = _alerts(tmp_path, sent)
    a.observe(0, [_card()], _quotes())
    a.observe(40, [_card(p250=0.40, p275=0.10, clock="Q4 13:30")], _quotes())  # back inside 20 pts
    assert a.observe(70, [_card(clock="Q4 13:00")], _quotes()) == []
    assert a.observe(131, [_card(clock="Q4 12:30")], _quotes()) != []  # 60 s after it reopened at 70


def test_no_alerts_when_the_state_stalls_or_the_game_is_not_live(tmp_path):
    sent = []
    a = _alerts(tmp_path, sent)
    for t in (0, 95, 120):  # the same card from 0 s: stalled (over FRESH) at 95 and 120
        a.observe(t, [_card()], _quotes())
    assert sent == []
    a.observe(130, [_card(clock="Q4 13:00")], _quotes())  # moving again: the wait starts over
    assert sent == []
    a.observe(191, [_card(clock="Q4 12:30")], _quotes())
    assert len(sent) == 1
    sent.clear()
    b = _alerts(tmp_path / "b", sent)
    for t in (0, 61):
        b.observe(t, [_card(state="post", clock=f"Final {t}")], _quotes())
    assert sent == []


def test_a_restart_does_not_resend(tmp_path):
    sent = []
    a = _alerts(tmp_path, sent)
    a.observe(0, [_card()], _quotes())
    a.observe(61, [_card(clock="Q4 13:10")], _quotes())
    b = _alerts(tmp_path, sent2 := [])
    b.observe(100, [_card(clock="Q4 12:00")], _quotes())
    b.observe(161, [_card(clock="Q4 11:50")], _quotes())
    assert len(sent) == 1 and sent2 == []


def test_waits_for_a_newer_state_and_skips_decided_markets(tmp_path):
    sent = []
    a = _alerts(tmp_path, sent)
    a.observe(0, [_card()], _quotes())
    a.observe(61, [_card()], _quotes())  # held 61 s, but the model hasn't seen a newer play since the gap opened
    assert sent == []
    a.observe(70, [_card(clock="Q4 13:10")], _quotes())
    assert len(sent) == 1
    b = _alerts(tmp_path / "b", sent2 := [])
    for t, c in ((0, "Q4 13:47"), (61, "Q4 13:10")):  # Kalshi has 250+ at 96c+: a play the model hasn't seen yet
        b.observe(t, [_card(p250=0.5, p275=0.3, clock=c)], _quotes(b250=0.96, a250=0.99, b275=0.25, a275=0.35))
    assert sent2 == []


def test_one_notification_per_game_with_the_rest_listed(tmp_path):
    sent = []
    a = _alerts(tmp_path, sent)
    q = _quotes()
    q["9"]["scores"] = [{"ticker": "TOT-45", "kind": "total", "part": "game", "team": None, "x": 44.5, "bid": .6, "ask": .62}]
    card = lambda c: {**_card(clock=c), "scores": {"game": {"total": [40, [90] + [0] * 9 + [10], 100]}}}
    a.observe(0, [card("Q4 13:47")], q)
    r = a.observe(61, [card("Q4 13:10")], q)
    assert len(r) == 2 and len(sent) == 1  # both logged, one push: Stafford's 52-pt gap first, the total's 50 listed
    assert "Stafford" in sent[0][0] and "Also: 45+ points" in sent[0][1]
