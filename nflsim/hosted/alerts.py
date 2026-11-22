"""Big-gap alerts: a push notification when the model and Kalshi disagree by a lot for a while during a game, to find
the situations where the model fails to adapt (2026-11-15: LA up 34-6 with 13:47 left, the model had Stafford 250+ at
85% and Kalshi at 30c; the model didn't see the Rams running out the clock). A diagnostic, not a betting signal.

- A market's gap is how far the model's chance is outside Kalshi's quote: above the ask, or below the bid (inside it,
  no gap). Only live games (state "in"), quotes with a bid and an ask, and a game state updated in the last 90 s.
  Markets Kalshi has at 95c+ either way are skipped: usually a play the model's feed hasn't shown yet. Whole-game
  markets only (PARTS): in replays of Week 10, quarter and half markets near a period's end were mostly feed lag.
- A market's lines move together, so one alert per family: a QB's passing-yard lines, or one part of the game's
  winner, spread, total or team-total lines, by its largest gap.
- The family's largest gap must stay GAP or more for HOLD seconds and through a newer state of the game (the feeds
  lag each other by up to ~30 s after a big play: the model must have seen at least one more play and still
  disagree). It alerts again only when the gap grows REGAP more or turns to the other side.
- One notification per game at a time (its largest gap, with up to 3 more), then none for COOLDOWN seconds; families
  that become ready meanwhile wait for the next one.
- Every alert is appended to <root>/<UTC date>.jsonl with the game's state, for reviewing them later. With an ntfy
  topic (NTFY_TOPIC, from the environment or .env; NTFY_SERVER, default https://ntfy.sh) it is also pushed to the
  phone; ALERT_LINK (e.g. https://nfl.austingreen.net/) makes the notification open the game's page.
"""

from __future__ import annotations

import json
import os
import threading
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from .paper import chance, label, last_name, markets

GAP = 0.20  # the model this far outside the quote ...
HOLD = 60.0  # ... for this many seconds
REGAP = 0.10  # alert again when the gap grows this much more
FRESH = 90.0  # the game's state changed at most this long ago
DECIDED = 0.95  # markets Kalshi has at 95c+ either way are skipped
COOLDOWN = 600.0  # at most one notification per game this often
PARTS = ("game",)  # whole-game markets only: quarter and half markets near a period's end are mostly feed lag


def family(m: dict) -> tuple:
    """Lines that move together: one QB's passing yards, or one kind of market for one part of the game."""
    if m["kind"] == "pass":
        return ("pass", m["team"], last_name(m["qb"]))
    return (m["kind"], m["part"], m["team"] if m["kind"] in ("team", "spread") else None)


def gap(p: float | None, bid, ask) -> float | None:
    """The model's chance minus the quote's nearer side when outside it (+ above the ask, − below the bid), else 0."""
    if p is None or bid is None or ask is None or not 0 <= bid <= ask <= 1:
        return None
    return p - ask if p > ask else p - bid if p < bid else 0.0


def config(env=None) -> dict:
    from ..kalshi_ws import _dotenv
    env = {**_dotenv(), **os.environ} if env is None else env
    return {"topic": env.get("NTFY_TOPIC") or None, "server": (env.get("NTFY_SERVER") or "https://ntfy.sh").rstrip("/"),
            "link": env.get("ALERT_LINK") or None}


def ntfy(server: str, topic: str, title: str, body: str, click: str | None = None, priority: int = 3,
         timeout: float = 10.0) -> None:
    """Publish with ntfy's JSON form (headers can't carry UTF-8 such as ¢)."""
    msg = {"topic": topic, "title": title, "message": body, "priority": priority, "tags": ["warning"]}
    if click:
        msg["click"] = click
    req = urllib.request.Request(server, data=json.dumps(msg).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=timeout).close()


class Alerts:
    def __init__(self, root: Path | str, topic: str | None = None, server: str = "https://ntfy.sh",
                 link: str | None = None, gap: float = GAP, hold: float = HOLD, regap: float = REGAP,
                 cooldown: float = COOLDOWN, log=print, send=None):
        self.root, self.topic, self.server, self.link = Path(root), topic, server, link
        self.min_gap, self.hold, self.regap, self.cooldown, self.log = gap, hold, regap, cooldown, log
        self.send = send if send is not None else self._send  # tests pass their own
        self.since: dict[tuple, tuple] = {}  # (event, family) -> (when its gap reached min_gap, the card's hash then)
        self.pushed: dict[str, float] = {}  # event -> when its last notification went out
        self.sent: dict[tuple, float] = {}  # (event, family) -> the signed gap last alerted
        self.cards: dict[str, tuple] = {}  # event -> (card hash, when it last changed)
        self._load()

    def _load(self) -> None:
        """Alerts already sent today or yesterday (UTC), so a restart doesn't send them again."""
        for f in sorted(self.root.glob("*.jsonl"))[-2:]:
            for line in f.read_text().splitlines():
                try:
                    r = json.loads(line)
                    self.sent[(r["event"], tuple(r["family"]))] = r["gap"]
                except (ValueError, KeyError, TypeError):
                    continue

    def observe(self, now: float, cards: list[dict], quotes: dict) -> list[dict]:
        """One tick: every game's summary card and kalshi.json. Returns the alerts sent."""
        out = []
        for card in cards:
            ev = card.get("event")
            if not ev or (card.get("state") or card.get("status")) != "in":
                continue
            h = hash(json.dumps({k: card.get(k) for k in ("clock", "score", "now", "qbs", "scores")}, sort_keys=True,
                                default=str))
            if self.cards.get(ev, (None,))[0] != h:
                self.cards[ev] = (h, now)
            if now - self.cards[ev][1] > FRESH:  # the state has stalled (a feed problem, a long review)
                for k in [k for k in self.since if k[0] == ev]:
                    del self.since[k]
                continue
            best: dict[tuple, dict] = {}
            for key, m in markets(ev, quotes.get(ev) or {}).items():
                if m["part"] not in PARTS:
                    continue
                p = chance(card, m)
                g = gap(p, m["bid"], m["ask"])
                if g is None or m["bid"] >= DECIDED or m["ask"] <= 1 - DECIDED:
                    continue  # Kalshi has it settled or nearly: usually a play the model's feed hasn't shown yet
                f = family(m)
                if f not in best or abs(g) > abs(best[f]["gap"]):
                    best[f] = {"gap": g, "p": p, "m": m, "key": key}
            ready = []
            for f, b in best.items():
                k = (ev, f)
                if abs(b["gap"]) < self.min_gap:
                    self.since.pop(k, None)
                    continue
                t0, h0 = self.since.setdefault(k, (now, h))
                last = self.sent.get(k)
                again = last is None or (b["gap"] > 0) != (last > 0) or abs(b["gap"]) >= abs(last) + self.regap
                if now - t0 >= self.hold and h != h0 and again:  # held, and the model has seen a newer play since
                    ready.append((f, b))
            if ready and now - self.pushed.get(ev, -1e18) >= self.cooldown:
                ready.sort(key=lambda fb: -abs(fb[1]["gap"]))
                out += self._alert(now, card, ready)
                self.pushed[ev] = now
                for f, b in ready:
                    self.sent[(ev, f)] = b["gap"]
        return out

    def _alert(self, now: float, card: dict, ready: list) -> list[dict]:
        """Log every market that's ready; push one notification for the game, led by the largest gap."""
        sc = card.get("score") or {}
        t = datetime.fromtimestamp(now, timezone.utc).isoformat(timespec="seconds")

        def text(b):
            m, p = b["m"], b["p"]
            return f"{label(card, m)}: model {p:.0%}, Kalshi {m['bid'] * 100:.0f}-{m['ask'] * 100:.0f}¢"

        rs = []
        for f, b in ready:
            m, p, g = b["m"], b["p"], b["gap"]
            rs.append({"t": t, "event": card["event"], "family": list(f), "market": label(card, m), "ticker": b["key"],
                       "model": round(p, 4), "bid": m["bid"], "ask": m["ask"], "gap": round(g, 4),
                       "clock": card.get("clock"), "score": sc, "now": card.get("now"),
                       "lastPlay": card.get("lastPlay"), "game": f"{card.get('away')}@{card.get('home')}",
                       "qbs": [{k: q.get(k) for k in ("team", "qb", "yds", "out", "median")}
                               for q in card.get("qbs") or []]})
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / f"{t[:10]}.jsonl").open("a") as fh:
            for r in rs:
                fh.write(json.dumps(r, separators=(",", ":"), default=str) + "\n")
        f, b = ready[0]
        m, g = b["m"], b["gap"]
        lines = [f"{card.get('away')} {sc.get('away', '')}, {card.get('home')} {sc.get('home', '')}, "
                 f"{card.get('clock') or ''}".strip(", "),
                 card.get("now") or "",
                 f"Last: {card['lastPlay']}" if card.get("lastPlay") else ""]
        for q in card.get("qbs") or []:
            if m["kind"] == "pass" and q.get("team") == m["team"] and last_name(q.get("qb")) == last_name(m["qb"]):
                lines.append(f"{q['qb']}: {q['yds']:.0f} yds so far, model median {q['median']:.0f}"
                             f"{' (marked out)' if q.get('out') else ''}")
        lines.append(f"Model {abs(g) * 100:.0f} pts {'above the ask' if g > 0 else 'below the bid'}.")
        if len(ready) > 1:
            lines.append("Also: " + "; ".join(text(b2) for _, b2 in ready[1:4]))
        title = f"{card.get('away')}@{card.get('home')} {text(b)}"
        self.log(f"alert: {title}")
        click = f"{self.link.rstrip('/')}/game.html?event={card['event']}" if self.link else None
        self.send(title, "\n".join(x for x in lines if x), click, 4 if abs(g) >= 0.35 else 3)
        return rs

    def _send(self, title: str, body: str, click: str | None, priority: int) -> None:
        if not self.topic:
            return

        def go():
            try:
                ntfy(self.server, self.topic, title, body, click, priority)
            except Exception as e:  # a failed push never stops the worker
                self.log(f"alert push failed: {type(e).__name__}: {e}")
        threading.Thread(target=go, daemon=True).start()
