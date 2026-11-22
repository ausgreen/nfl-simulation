"""Paper trading: the worker runs each candidate strategy's rule on every published state and Kalshi price, and keeps
a ledger of the 1-contract bets each would have made, held to settlement. No Kalshi account is involved.

The rules are the five from the 2026-11-01 backtest (data/live/analysis/nov01/bt5.py), the one pre-registered on
2026-11-09 (fade the model on game-winner favorites in Q2-Q3) and the one pre-registered on 2026-11-20 (rule 7: sell
Kalshi's long shots the model rates well below the price; data/live/analysis/tails/), on the backtest's terms
(nov01/backtest.py):

- a signal needs a tight quote (bid > 0, ask < 1, spread <= 10c), a price in 3c..97c, a model chance in 1%..99% (both
  ranges per rule: `prices`, `chances`) and a
  state younger than 90 s (halftime and pregame excepted); pregame only from 3 h until 60 s before kickoff;
- the price is what buying the side costs: YES the ask, NO 1 - the bid. "follow": the model is G or more above the
  price; "fade": the price is G or more above the model;
- "quiet": the price is the same as 60 s before and the state is at most 30 s old (the backtest's test was "moved at
  most 1c", but in floating point a 1c move nearly always failed it: 0.52 - 0.51 > 0.01); "model_moved": the model's
  chance of the side moved 2c+ in the last 15 s, the way of the bet (up to follow, down to fade); "any": no trigger;
- the fill is the side's price 5 s after the signal (the backtest's next 5 s step), plus Kalshi's taker fee;
- one bet per rule, market and side; settled at 1 or 0 from the game's final card (the model's chance is then the
  outcome), or from Kalshi's quote once the market is settled there.

The ledger is <dir>/ledger.jsonl ({"kind": "fill"} and {"kind": "settle"} records), read back after a restart.
`report()` is what paper.json and paper.html show.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DELAY = 5.0  # seconds from a signal to its fill
FLAT = 60.0  # "quiet": the price's look-back
MOVED = 15.0  # "model_moved": the model's look-back
KEEP = 90.0  # seconds of history kept per market
PRE_HOURS = 3.0  # pregame signals only from this long before kickoff (the backtest's window)


@dataclass(frozen=True)
class Rule:
    id: str
    text: str
    dirn: str  # "follow" or "fade"
    gap: float
    trig: str  # "quiet", "model_moved" or "any"
    groups: tuple[str, ...]
    phases: tuple[str, ...]
    band: tuple[float, float]  # the side's price, lo <= price < hi
    sides: tuple[str, ...]
    prices: tuple[float, float] = (.03, .97)  # any signal's price, lo <= price <= hi
    chances: tuple[float, float] = (.01, .99)  # the model's chance of the side, lo < p < hi


QTR = ("qtr/half win", "qtr/half spread", "qtr/half total")
RULES = (
    Rule("1", "YES on quarter/half markets at 25–50¢ when the price is 15¢+ above the model, Q3, market flat 60 s",
         "fade", .15, "quiet", QTR, ("Q3",), (.25, .5), ("yes",)),
    Rule("2", "NO on QB passing yards under 50¢ when the model is 3¢+ above the price, pregame, market flat 60 s",
         "follow", .03, "quiet", ("QB yards",), ("pre",), (0, .5), ("no",)),
    Rule("3", "NO on game totals at 50–75¢ when the price is 3¢+ above the model, Q1, market flat 60 s",
         "fade", .03, "quiet", ("game total",), ("Q1",), (.5, .75), ("no",)),
    Rule("4", "YES on game spreads at 50¢+ when the price is 15¢+ above the model, Q2, just after the model dropped 2¢+",
         "fade", .15, "model_moved", ("game spread",), ("Q2",), (.5, 1.01), ("yes",)),
    Rule("5", "YES on quarter/half spreads at 50–75¢ when the model is 10¢+ above, 2nd half, just after the model rose 2¢+",
         "follow", .10, "model_moved", ("qtr/half spread",), ("Q3", "Q4"), (.5, .75), ("yes",)),
    Rule("6", "The game-winner favorite at 50–75¢ when its price is 3¢+ above the model, Q2–Q3, market flat 60 s",
         "fade", .03, "quiet", ("game win",), ("Q2", "Q3"), (.5, .75), ("yes", "no")),
    # 2026-11-20 tail check, 45 games Oct 18-Nov 10: Kalshi's long shots under 10% that the model put 5+ pts lower;
    # buying the favorite, one bet per market: +1.0c a contract, 90% CI -2.1c..+3.5c (not significant; tracked forward)
    Rule("7", "The favorite at 90–99¢ (Kalshi's long shot under 10%) when the model is 4¢+ above its price, any market",
         "follow", .04, "any", ("QB yards", "game win", "game spread", "game total", "team total") + QTR,
         ("pre", "Q1", "Q2", "Q3", "Q4"), (.90, .99), ("yes", "no"), prices=(.90, .99), chances=(.01, 1.0)),
)


def fee(price: float) -> float:
    """Kalshi's taker fee per contract: 7% of p(1 - p), rounded up to the cent."""
    return math.ceil(0.07 * price * (1 - price) * 100 - 1e-9) / 100


def last_name(n) -> str:
    n = unicodedata.normalize("NFD", str(n or "").lower())
    n = re.sub(r"[̀-ͯ]", "", n)
    n = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", n)
    n = re.sub(r"[^a-z ]", " ", n).strip().split()
    return n[-1] if n else ""


def clock_seconds(c) -> float | None:
    if not c:
        return None
    if c == "Final":
        return 0.0
    m = re.match(r"Q(\d) (\d+):(\d+)", c)
    if m:
        return (4 - int(m[1])) * 900 + int(m[2]) * 60 + int(m[3])
    return 0.0 if c.startswith(("OT", "End")) else None


def phase(card: dict) -> str:
    state = card.get("state") or card.get("status")
    if state != "in":
        return state or "none"
    c = clock_seconds(card.get("clock"))
    c = 3600.0 if c is None else c
    return "Q1" if c > 2700 else "Q2" if c > 1800 else "Q3" if c > 900 else "Q4"


def group(kind: str, part: str) -> str:
    if part != "game":
        return {"win": "qtr/half win", "spread": "qtr/half spread", "total": "qtr/half total"}.get(kind, "")
    return {"win": "game win", "spread": "game spread", "total": "game total", "team": "team total",
            "pass": "QB yards"}.get(kind, "")


def _above(pmf, x: float) -> float | None:
    """Chance of more than x from a [lowest value, counts, games] pmf (live.app._pmf)."""
    if not isinstance(pmf, list) or len(pmf) < 2 or not isinstance(pmf[1], list):
        return None
    n = (pmf[2] if len(pmf) > 2 else None) or 1.0
    return sum(c for i, c in enumerate(pmf[1]) if pmf[0] + i > x) / n


def markets(event: str, quotes: dict) -> dict[str, dict]:
    """A game's Kalshi markets from kalshi.json: key -> {kind, part, team, x, qb, bid, ask, label}."""
    out = {}
    for team, rows in (quotes or {}).items():
        if team == "scores":
            for m in rows:
                key = m.get("ticker") or f"{event}-{m.get('part')}-{m.get('kind')}-{m.get('team')}-{m.get('x')}"
                out[key] = {k: m.get(k) for k in ("kind", "part", "team", "x", "bid", "ask")} | {"qb": None}
            continue
        for q in rows:
            for line, m in (q.get("lines") or {}).items():
                key = m.get("ticker") or f"{event}-{team}-{last_name(q.get('qb'))}-{line}"
                out[key] = {"kind": "pass", "part": "game", "team": team, "x": float(line), "qb": q.get("qb"),
                            "bid": m.get("bid"), "ask": m.get("ask")}
    return out


def chance(card: dict, m: dict) -> float | None:
    """The model's chance of a market's YES from a game's summary card (as data/live/analysis/nov01/extract.py and
    the pages' scoreChance price it)."""
    if m["kind"] == "pass":
        for q in card.get("qbs") or []:
            if q.get("team") == m["team"] and last_name(q.get("qb")) == last_name(m["qb"]):
                return next((float(l["p"]) for l in q.get("lines") or [] if l.get("line") == int(m["x"])), None)
        return None
    s = (card.get("scores") or {}).get(m["part"])
    if not s:
        return None
    home = m["team"] == card.get("home")
    if m["kind"] == "win":
        a0, a1 = _above(s.get("margin"), 0.5), _above(s.get("margin"), -0.5)
        if a0 is None or a1 is None:
            return None
        tie = a1 - a0
        if m["team"] == "TIE":
            return tie
        return (a0 if home else 1 - a1) + (tie / 2 if m["part"] == "game" else 0)
    if m["kind"] == "spread":
        a = _above(s.get("margin"), m["x"] if home else -m["x"])
        return None if a is None else a if home else 1 - a
    if m["kind"] == "total":
        return _above(s.get("total"), m["x"])
    if m["kind"] == "team":
        return _above(s.get("home" if home else "away"), m["x"])
    return None


def label(card: dict, m: dict) -> str:
    n = None if m["x"] is None else math.floor(m["x"] + 0.5)
    part = {"game": "", "1H": " 1st half", "2H": " 2nd half", "1Q": " Q1", "2Q": " Q2", "3Q": " Q3", "4Q": " Q4"}.get(
        m["part"], f" {m['part']}")
    if m["kind"] == "pass":
        return f"{m['qb']} {int(m['x'])}+ yds"
    if m["kind"] == "win":
        return ("Tie" if m["team"] == "TIE" else f"{m['team']} wins") + part
    if m["kind"] == "spread":
        return f"{m['team']} by {n}+{part}"
    if m["kind"] == "total":
        return f"{n}+ points{part}"
    return f"{m['team']} scores {n}+{part}"


def _ago(hist: deque, now: float, secs: float) -> float | None:
    """The last value at least `secs` old (None if the history doesn't reach back that far)."""
    v = None
    for t, x in hist:
        if t > now - secs:
            break
        v = x
    return v


class Paper:
    def __init__(self, root: Path | str, rules=RULES, log=print):
        self.root = Path(root)
        self.rules = rules
        self.log = log
        self.bets: list[dict] = []  # every fill, settled or not
        self.taken: set[tuple] = set()  # (rule, market, side)
        self.pending: dict[tuple, dict] = {}  # (rule, market, side) -> signal waiting for its fill
        self.prices: dict[tuple, deque] = {}  # (market, side) -> (t, price)
        self.model: dict[tuple, deque] = {}  # (market, side) -> (t, chance)
        self.cards: dict[str, tuple] = {}  # event -> (card hash, when it last changed)
        self._load()

    @property
    def ledger(self) -> Path:
        return self.root / "ledger.jsonl"

    def _load(self) -> None:
        if not self.ledger.exists():
            return
        by_id = {}
        for line in self.ledger.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("kind") == "fill" and r.get("phase") == "pre" and "kickoff" not in r:
                continue  # the first day's pregame bets came days before kickoff, outside the tested window
            if r.get("kind") == "fill":
                by_id[r["id"]] = r
                self.bets.append(r)
                self.taken.add((r["rule"], r["mkt"], r["side"]))
            elif r.get("kind") == "settle" and r.get("id") in by_id:
                by_id[r["id"]].update(pay=r["pay"], pl=r["pl"], settled=r["t"])

    def _write(self, r: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with self.ledger.open("a") as f:
            f.write(json.dumps(r, separators=(",", ":"), sort_keys=True) + "\n")

    def observe(self, now: float, cards: list[dict], quotes: dict) -> bool:
        """One tick: every game's summary card and kalshi.json. Returns whether the ledger changed."""
        changed = False
        for card in cards:
            ev = card.get("event")
            if not ev or "scores" not in card and not card.get("qbs"):
                continue  # no computed state yet
            h = hash(json.dumps(card, sort_keys=True, default=str))  # changed: as a history "state" record
            if self.cards.get(ev, (None,))[0] != h:
                self.cards[ev] = (h, now)
            changed |= self._game(now, card, markets(ev, quotes.get(ev) or {}))
        return changed

    def _game(self, now: float, card: dict, mkts: dict) -> bool:
        ev, ph = card["event"], phase(card)
        changed = False
        updated = now - self.cards[ev][1]
        clock = clock_seconds(card.get("clock"))
        kickoff = _ts(card.get("kickoff"))
        fresh = updated <= 90 or clock == 1800 or ph == "pre"
        ok_time = fresh and (ph != "pre" or kickoff is not None and kickoff - PRE_HOURS * 3600 <= now <= kickoff - 60)
        final = ph == "post"
        for key, m in mkts.items():
            p_yes = chance(card, m)
            bid, ask = m["bid"], m["ask"]
            for side in ("yes", "no"):
                price = ask if side == "yes" else None if bid is None else 1 - bid
                p = None if p_yes is None else p_yes if side == "yes" else 1 - p_yes
                ph_key = (key, side)
                if price is not None:
                    _push(self.prices.setdefault(ph_key, deque()), now, price)
                if p is not None:
                    _push(self.model.setdefault(ph_key, deque()), now, p)
                for (rid, mk, sd), sig in list(self.pending.items()):  # fills due
                    if (mk, sd) == ph_key and now >= sig["t"] + DELAY:
                        del self.pending[(rid, mk, sd)]
                        if not final and price is not None and 0 < price < 1:
                            self._fill(now, sig, price)
                            changed = True
                if final or not ok_time or price is None or p is None:
                    continue
                tight = bid is not None and ask is not None and bid > 0 and ask < 1 and ask - bid <= 0.10
                if not tight:
                    continue
                grp = group(m["kind"], m["part"])
                for r in self.rules:
                    k = (r.id, key, side)
                    if k in self.taken or k in self.pending or side not in r.sides or grp not in r.groups \
                            or ph not in r.phases or not r.band[0] <= price < r.band[1] \
                            or not r.prices[0] <= price <= r.prices[1] or not r.chances[0] < p < r.chances[1]:
                        continue
                    gap = p - price if r.dirn == "follow" else price - p
                    if gap < r.gap - 1e-9:
                        continue
                    if r.trig == "quiet":
                        before = _ago(self.prices[ph_key], now, FLAT)
                        if before is None or abs(price - before) > 0.005 or updated > 30:  # unchanged (see the docstring)
                            continue
                    elif r.trig == "model_moved":
                        before = _ago(self.model[ph_key], now, MOVED)
                        moved = None if before is None else p - before
                        if moved is None or (moved < 0.02 - 1e-9 if r.dirn == "follow" else moved > -0.02 + 1e-9):
                            continue
                    self.pending[k] = {"t": now, "rule": r.id, "mkt": key, "side": side, "event": ev,
                                       "game": f"{card.get('away')}@{card.get('home')}", "market": label(card, m),
                                       "signal_price": price, "model": round(p, 4), "phase": ph,
                                       "clock": card.get("clock"), "kickoff": card.get("kickoff")}
        changed |= self._settle(now, card, mkts, final)
        return changed

    def _fill(self, now: float, sig: dict, price: float) -> None:
        cost = round(price + fee(price), 4)
        r = {**sig, "kind": "fill", "id": f"{sig['rule']}:{sig['mkt']}:{sig['side']}", "signal_t": _iso(sig["t"]),
             "t": _iso(now), "fill": round(price, 4), "cost": cost}
        self._write(r)
        self.bets.append(r)
        self.taken.add((r["rule"], r["mkt"], r["side"]))
        self.log(f"paper: rule {r['rule']} bought {r['side'].upper()} {r['game']} {r['market']} at "
                 f"{price * 100:.0f}¢ (model {r['model'] * 100:.0f}%)")

    def _settle(self, now: float, card: dict, mkts: dict, final: bool) -> bool:
        changed = False
        for b in self.bets:
            if "pay" in b or b["event"] != card["event"] or b["mkt"] not in mkts:
                continue
            m = mkts[b["mkt"]]
            yes = None
            if final:
                p = chance(card, m)
                if p is not None and (p <= 1e-9 or p >= 1 - 1e-9):
                    yes = round(p)
            if yes is None and m["bid"] is not None and m["ask"] is not None:  # settled on Kalshi
                if m["bid"] >= 0.99:
                    yes = 1
                elif m["ask"] <= 0.01:
                    yes = 0
            if yes is None:
                continue
            pay = yes if b["side"] == "yes" else 1 - yes
            b.update(pay=pay, pl=round(pay - b["cost"], 4), settled=_iso(now))
            self._write({"kind": "settle", "id": b["id"], "t": _iso(now), "pay": pay, "pl": b["pl"]})
            self.log(f"paper: rule {b['rule']} {b['game']} {b['market']} {b['side'].upper()} settled "
                     f"{'won' if pay else 'lost'} ({b['pl']:+.2f})")
            changed = True
        return changed

    def report(self, now: float) -> dict:
        rules = []
        for r in self.rules:
            bs = [b for b in self.bets if b["rule"] == r.id]
            done = [b for b in bs if "pay" in b]
            staked = sum(b["cost"] for b in done)
            pl = sum(b["pl"] for b in done)
            rules.append({"id": r.id, "text": r.text, "bets": len(bs), "open": len(bs) - len(done), "settled": len(done),
                          "won": sum(b["pay"] for b in done), "staked": round(staked, 2), "pl": round(pl, 2),
                          "roi": round(pl / staked, 4) if staked else None,
                          "games": len({b["event"] for b in done}),
                          "open_cost": round(sum(b["cost"] for b in bs if "pay" not in b), 2)})
        keep = ("rule", "event", "game", "market", "side", "phase", "clock", "t", "fill", "cost", "model", "pay", "pl")
        return {"updated": _iso(now), "rules": rules,
                "bets": [{k: b.get(k) for k in keep} for b in sorted(self.bets, key=lambda b: b["t"], reverse=True)]}


def _push(d: deque, t: float, v: float) -> None:
    if not d or d[-1][1] != v or t - d[-1][0] > 30:
        d.append((t, v))
    while len(d) > 2 and d[1][0] < t - KEEP:  # keep one point older than the look-backs
        d.popleft()


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds")


def _ts(s) -> float | None:
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None
