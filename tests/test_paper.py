from nflsim.hosted import paper
from nflsim.hosted.paper import Paper


def _card(clock="Q1 10:00", state="in", total=None, final=False):
    # the game total: chance of more than x from a pmf; 40 or 50 points, 45% / 55%
    pmf = [40, [45] + [0] * 9 + [55], 100] if not final else [52, [100], 100]
    return {"event": "1", "home": "H", "away": "A", "state": state, "status": state, "clock": clock,
            "kickoff": "2026-11-01T18:00Z", "qbs": [], "scores": {"game": {"total": pmf, "margin": [0, [100], 100]}}}


def _quotes(bid, ask):
    return {"1": {"scores": [{"ticker": "TOT-45", "kind": "total", "part": "game", "team": None, "x": 44.5,
                              "bid": bid, "ask": ask}]}}


def test_chance_prices_score_markets_like_the_pages():
    m = paper.markets("1", _quotes(.5, .52)["1"])["TOT-45"]
    assert abs(paper.chance(_card(), m) - 0.55) < 1e-9
    assert paper.label(_card(), m) == "45+ points"


def test_rule_3_buys_no_on_a_flat_overpriced_total_and_settles(tmp_path):
    # model: over 44.5 is 55%, so NO is 45%; NO costs 1 - bid = 52c: 7c above the model -> rule 3 (fade, Q1, 50-75c)
    p = Paper(tmp_path, rules=[r for r in paper.RULES if r.id == "3"], log=lambda *_: None)
    t = 1_800_000_000.0
    card = _card()
    for k in range(0, 65, 5):  # 60 s with the price unchanged and the state fresh: a signal
        card = dict(card, clock=f"Q1 10:{59 - k // 5:02d}")  # a new state every step
        p.observe(t + k, [card], _quotes(.48, .50))
    assert p.pending and not p.bets
    p.observe(t + 65, [card], _quotes(.48, .50))  # filled 5 s later
    assert len(p.bets) == 1 and p.bets[0]["side"] == "no" and p.bets[0]["fill"] == 0.52
    assert p.bets[0]["cost"] == 0.52 + paper.fee(0.52)
    p.observe(t + 4000, [_card(clock="Final", state="post", final=True)], _quotes(.99, 1.0))  # 52 points: over
    b = p.bets[0]
    assert b["pay"] == 0 and abs(b["pl"] + b["cost"]) < 1e-9
    again = Paper(tmp_path)  # the ledger is read back after a restart: no second bet on the same market
    assert len(again.bets) == 1 and again.bets[0]["pay"] == 0 and ("3", "TOT-45", "no") in again.taken


def test_a_moving_price_is_not_quiet(tmp_path):
    p = Paper(tmp_path, rules=[r for r in paper.RULES if r.id == "3"], log=lambda *_: None)
    t = 1_800_000_000.0
    for k in range(0, 80, 5):
        bid = .48 if k < 40 else .47  # NO went from 52c to 53c within every 60 s look-back
        p.observe(t + k, [_card(clock=f"Q1 10:{59 - k // 5:02d}")], _quotes(bid, .50))
    assert not p.pending and not p.bets


def test_pregame_bets_only_in_the_last_3_hours(tmp_path):
    rule2 = [r for r in paper.RULES if r.id == "2"]
    q = {"1": {"H": [{"qb": "Joe Q", "lines": {"225": {"ticker": "QB-225", "bid": .58, "ask": .60}}}]}}
    card = {"event": "1", "home": "H", "away": "A", "state": "pre", "status": "pre", "clock": "Q1 15:00",
            "kickoff": "2026-11-22T18:00Z", "qbs": [{"team": "H", "qb": "Joe Q", "lines": [{"line": 225, "p": .5}]}]}
    ko = paper._ts(card["kickoff"])
    for start, bets in ((ko - 8 * 3600, 0), (ko - 2 * 3600, 1)):  # NO costs 42c, the model has it at 50%
        p = Paper(tmp_path / str(bets), rules=rule2, log=lambda *_: None)
        for k in range(0, 70, 5):
            p.observe(start + k, [dict(card, feedTime=k)], q)  # a new state every step
        assert len(p.bets) == bets
    assert p.bets[0]["kickoff"] == card["kickoff"]


def test_rule_7_sells_a_long_shot_the_model_rates_lower(tmp_path):
    # Kalshi: 45+ points at 7-8c, so NO costs 93c; the model has over 44.5 at 1% -> NO 99%: 6c above -> buy NO at once
    rule7 = [r for r in paper.RULES if r.id == "7"]
    card = lambda c: dict(_card(clock=c), scores={"game": {"total": [40, [99] + [0] * 9 + [1], 100]}})
    p = Paper(tmp_path, rules=rule7, log=lambda *_: None)
    t = 1_800_000_000.0
    p.observe(t, [card("Q4 5:00")], _quotes(.07, .08))
    p.observe(t + 5, [card("Q4 4:55")], _quotes(.07, .08))
    assert len(p.bets) == 1 and p.bets[0]["side"] == "no" and p.bets[0]["fill"] == 0.93
    q = Paper(tmp_path / "b", rules=rule7, log=lambda *_: None)  # the model only 2c above the price: no bet
    near = lambda c: dict(_card(clock=c), scores={"game": {"total": [40, [95] + [0] * 9 + [5], 100]}})
    for k in (0, 5, 10):
        q.observe(t + k, [near(f"Q4 5:{k:02d}")], _quotes(.07, .08))
    assert not q.bets and not q.pending
