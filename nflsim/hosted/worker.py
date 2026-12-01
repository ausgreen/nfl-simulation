"""Hosted worker: the only process that talks to ESPN or runs the simulator. Viewers read the files it publishes
(docs/hosting-plan.md):

    index.html          every game at a glance, live games first (the home page)
    game.html           one game (`?event=<id>`; no corrections)
    edges.html          the model's chances vs Kalshi's prices (summary.json + kalshi.json)
    watch.html          the viewer's watched lines and positions (kept in their browser; summary.json + kalshi.json)
    chart.html          one game's chances over time, the model's and Kalshi's (`?event=<id>`; series/<event>.json)
    summary.json        its cards (live.app.summary of each game's last computed state)
    games.json          this week's games (espn.games)
    state/<event>.json  LiveModel.compute_state for the game, from ESPN's feed as is
    series/<event>.json the game's chances over time (series.Series: from every state and price published, rebuilt
                        from the history files after a restart; re-published at most every `series_every` seconds
                        unless the game's state changed)
    status.json         heartbeat: when the worker last checked, per-game errors
    kalshi.json         Kalshi's passing-yard prices for the games (`prices`, e.g. kalshi.live_prices; each tick,
                        or every `prices_every` seconds; not published when `prices` is None, as in replays)

Each tick reads the scoreboard once and re-simulates a game when its signature changes. ESPN's box score lags the
scoreboard (in the 2026-10-12 BUF @ LA recording, 23 of 24 completions' yards arrived 20-60 s after the play), so
the summary of each game in progress is also re-read every `box_every` seconds, and the game re-simulated when its
passing lines change. Games before kickoff are recomputed every `pregame_every` seconds. A file is re-published only when its bytes
change. Errors in one game are logged and reported in status.json; they don't stop the others, and the game is
retried after `retry` seconds (a failing upstream, e.g. Open-Meteo for the week's predictions, isn't hammered).
With no game in progress or starting within `soon` seconds, the scoreboard is polled every `idle_every` seconds.

With `history` (a directory), every change of a game in progress, or from `history_before` seconds (15 min) before
its kickoff (its current state is logged when it enters that window), and its final card, is also appended to
<history>/<UTC date>.jsonl.gz, one JSON record per line: {"t", "kind": "kalshi", "prices"} (kalshi.json) or {"t", "kind": "state", "card"} (the game's summary card:
clock, score, win chance, each QB's yards and line chances, the score distributions). A file's first "kalshi" record
has every game's prices; later ones (with "partial": true) only the games whose prices changed, and "gone": the games
no longer listed. `read_history` reads them back; `prices_at` replays the "kalshi" records into whole snapshots.
With `props` too (e.g. kalshi_ws.Book.player_prices), Kalshi's receiving-yards, receptions and rushing-yards markets
(kalshi.PLAYER_SERIES) go into the same files as {"t", "kind": "props", "prices": {event: {ticker: {"stat", "player",
"team", "line", "bid", "ask", "last"}}}}, for the same games: a file's first record has them all, later ones
("partial") only the markets that changed and "gone": {event: [tickers]} (~250 markets a game, most of them moving
every few seconds: whole games would make the files several times larger); `props_at(records)` replays them. They
aren't published.

Data upkeep (both off unless set, as in replays and tests): with `refresh`, the stats, schedules and play-by-play are
re-downloaded every `refresh_every` seconds while no game is on or about to start, and everything is recomputed from
them. With `preds_every`, the pregame expected yards of the week's QBs are recomputed (in a background thread, ~15 s)
that often while a game is still to start, and once more `pre_kick` seconds before each game's kickoff (the latest
weather forecast and Kalshi's QB list: on 2026-11-01 a storm over ATL @ TB, worth ~26 yards a QB, showed up only
after the last 3-hourly run); each game keeps the numbers it had at kickoff. status.json's `data` says when each
last happened.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .. import kalshi
from ..data import Dataset
from ..live import espn
from ..live.app import LiveModel, _f, summary
from .publish import max_age
from .pages import render
from .alerts import Alerts
from .paper import Paper
from .series import Series

PAGE = Path(__file__).with_name("index.html")
GAME_PAGE = Path(__file__).with_name("game.html")
EDGES_PAGE = Path(__file__).with_name("edges.html")
WATCH_PAGE = Path(__file__).with_name("watch.html")
CHART_PAGE = Path(__file__).with_name("chart.html")
PAPER_PAGE = Path(__file__).with_name("paper.html")


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds")


@dataclass
class GameTrack:
    sig: tuple | None = None  # signature of the last computed state
    box: tuple | None = None  # its box score (espn.box)
    computed: float | None = None  # feed clock of the last computation
    polled: float | None = None  # feed clock of the last summary fetch
    error: str | None = None
    failed: float | None = None  # feed clock of the last error
    out: dict | None = None  # the last computed state


@dataclass
class Worker:
    ds: Dataset
    publisher: object
    every: float = 5.0  # seconds between ticks while a game is about to start
    live_every: float = 2.0  # ... while a game is in progress
    box_every: float = 4.0
    pregame_every: float = 3600.0
    idle_every: float = 60.0
    soon: float = 900.0
    retry: float = 60.0
    only: set[str] | None = None  # restrict to these events (tests)
    prices: Callable[[list], dict] | None = None  # games -> market prices (kalshi.live_prices)
    history: Path | None = None  # where to append every published change (None: nowhere)
    history_before: float = 900.0  # ... for games in progress, and from this long before kickoff (and the final card)
    _windowed: set = field(default_factory=set)  # games whose state is in the history since they entered its window
    prices_every: float = 0.0  # 0: every tick, as often as the scoreboard is read
    priced: float | None = None  # wall clock of the last price fetch
    _logged: tuple[str, dict] | None = None  # (history file, prices) of the last "kalshi" record
    props: Callable[[list], dict] | None = None  # games -> player-market prices (kalshi_ws.Book.player_prices); logged only
    _props_logged: tuple[str, dict] | None = None  # ... of the last "props" record
    refresh: Callable[[], None] | None = None  # re-downloads stats, schedules and play-by-play (cli: nflverse)
    refresh_every: float = 86400.0
    refreshed: float | None = None  # wall clock of the last data refresh (default: when passing.csv was written)
    preds_every: float | None = None  # seconds between recomputations of the week's pregame expectations
    pre_kick: float = 1200.0  # ... and once more this long before each game's kickoff (with preds_every set)
    _kicked: set = field(default_factory=set)  # games whose pre-kickoff recomputation has started
    preds_at: float | None = None  # wall clock the last recomputation started
    projected: float | None = None  # wall clock the last recomputation was applied
    weeks: set = field(default_factory=set)  # (season, week) of the games on the scoreboard
    _job: threading.Thread | None = None
    _job_out: dict | None = None
    log: object = print
    model: LiveModel = None
    games: dict[str, GameTrack] = field(default_factory=dict)
    published: dict[str, str] = field(default_factory=dict)  # path -> hash of the bytes last published
    computations: int = 0
    interval: float = 0.0  # seconds until the next tick, set by tick()
    procs: int = 1  # simulation processes (1: in this one)
    wake: threading.Event = field(default_factory=threading.Event)  # set it to tick now (e.g. a market moved)
    _lanes: list = field(default_factory=list)  # one single-process executor per simulation process
    _lane_of: dict = field(default_factory=dict)  # event -> lane: a game is always simulated in the same process
    series: Series = field(default_factory=Series)
    feed: str = "espn"  # "kalshi": live games' state from Kalshi's live data (live.kalshi_feed), ESPN as fallback
    _kalshi_down: set = field(default_factory=set)  # games on ESPN because Kalshi's feed failed (logged once)
    series_every: float = 10.0
    paper: Paper | None = None  # paper trading of the candidate strategies on every state and price (hosted.paper)
    alerts: Alerts | None = None  # push alerts on big model-vs-Kalshi gaps (hosted.alerts)
    _series_at: dict = field(default_factory=dict)  # event -> monotonic time series/<event>.json was last published

    def __post_init__(self):
        self.model = self.model or LiveModel(self.ds)
        if self.refreshed is None:
            stats = self.ds.data_dir / "nflverse" / "passing.csv"
            self.refreshed = stats.stat().st_mtime if stats.exists() else 0.0

    # --- publishing ---------------------------------------------------------------------------------------------

    def put(self, path: str, data: bytes, content_type: str = "application/json") -> bool:
        h = hashlib.sha256(data).hexdigest()
        if self.published.get(path) == h:
            return False
        self.publisher.put(path, data, content_type, max_age(path))
        self.published[path] = h
        return True

    def put_json(self, path: str, obj) -> bool:
        return self.put(path, json.dumps(obj, default=_f, separators=(",", ":"), sort_keys=True).encode())

    def record(self, kind: str, t: float, **fields) -> None:
        """Append one record to today's history file (a gzip member per record; gzip readers read them all)."""
        if self.history is None:
            return
        path = Path(self.history) / f"{datetime.fromtimestamp(t, timezone.utc):%Y-%m-%d}.jsonl.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps({"t": _iso(t), "kind": kind, **fields}, default=_f, separators=(",", ":"), sort_keys=True)
        with gzip.open(path, "at") as f:
            f.write(line + "\n")

    def _logs(self, g: dict, now: float) -> bool:
        """Whether a game's changes go to the history: in progress, from `history_before` seconds before kickoff, and
        its final card (a game that ended in the last 8 hours). The rest of the day only made the files large."""
        if g["state"] == "in":
            return True
        if g["state"] == "pre":
            return _kickoff(g) - now <= self.history_before
        return now - _kickoff(g) <= 8 * 3600

    def _record_prices(self, t: float, quotes: dict) -> None:
        """A "kalshi" record: every game's prices in a file's first one, after that only the games that changed."""
        day = f"{datetime.fromtimestamp(t, timezone.utc):%Y-%m-%d}"
        if self._logged is None or self._logged[0] != day:
            if not quotes:  # no game in its logging window yet: the day's first record waits for one
                return
            self.record("kalshi", t, prices=quotes)
        else:
            last = self._logged[1]
            changed = {ev: v for ev, v in quotes.items() if last.get(ev) != v}
            gone = sorted(ev for ev in last if ev not in quotes)
            if not changed and not gone:
                return
            self.record("kalshi", t, prices=changed, partial=True, **({"gone": gone} if gone else {}))
        self._logged = (day, json.loads(json.dumps(quotes, default=_f)))

    def _record_props(self, t: float, props: dict) -> None:
        """A "props" record: every market in a file's first one, after that only the markets that changed."""
        day = f"{datetime.fromtimestamp(t, timezone.utc):%Y-%m-%d}"
        props = json.loads(json.dumps(props, default=_f))
        if self._props_logged is None or self._props_logged[0] != day:
            if not props:
                return
            self.record("props", t, prices=props)
        else:
            last = self._props_logged[1]
            changed, gone = {}, {}
            for ev in set(props) | set(last):
                now_, before = props.get(ev, {}), last.get(ev, {})
                diff = {k: v for k, v in now_.items() if before.get(k) != v}
                left = sorted(k for k in before if k not in now_)
                if diff:
                    changed[ev] = diff
                if left:
                    gone[ev] = left
            if not changed and not gone:
                return
            self.record("props", t, prices=changed, partial=True, **({"gone": gone} if gone else {}))
        self._props_logged = (day, props)

    # --- the loop -----------------------------------------------------------------------------------------------

    def start(self) -> None:
        """Publish the page and set up every game on the scoreboard, so the first update of a game is fast."""
        self.put("index.html", render(PAGE).encode(), "text/html; charset=utf-8")
        self.put("game.html", render(GAME_PAGE).encode(), "text/html; charset=utf-8")
        self.put("edges.html", render(EDGES_PAGE).encode(), "text/html; charset=utf-8")
        self.put("watch.html", render(WATCH_PAGE).encode(), "text/html; charset=utf-8")
        self.put("chart.html", render(CHART_PAGE).encode(), "text/html; charset=utf-8")
        self.put("paper.html", render(PAPER_PAGE).encode(), "text/html; charset=utf-8")
        if self.paper is not None:
            self.put_json("paper.json", self.paper.report(espn.source.now()))
        if self.history is not None:  # today's series so far (yesterday's file too: a night game crosses UTC midnight)
            now = espn.source.now()
            for day in sorted({datetime.fromtimestamp(now - 86400, timezone.utc), datetime.fromtimestamp(now, timezone.utc)}):
                path = Path(self.history) / f"{day:%Y-%m-%d}.jsonl.gz"
                if path.exists():
                    try:
                        self.series.from_history(iter_history(path))
                    except Exception as e:  # a damaged file: the series start over
                        self.log(f"series: {path.name}: {type(e).__name__}: {e}")
        sb = espn.scoreboard()
        for g in self._games(sb):
            try:
                self.model.game_params(espn.situation(g["event"], sb))
            except Exception as e:  # reported again, per game, by tick()
                self.log(f"warm-up {g['away']} @ {g['home']}: {type(e).__name__}: {e}")

    def _games(self, sb: dict) -> list[dict]:
        return [g for g in espn.games(sb) if self.only is None or g["event"] in self.only]

    def _due(self, g: dict, t: GameTrack, sig: tuple, now: float) -> bool:
        """The state must be recomputed (the box score aside)."""
        if t.sig is None or sig != t.sig:
            return True
        return g["state"] == "pre" and now - t.computed >= self.pregame_every

    def _busy(self, games: list[dict], now: float) -> bool:
        """A game is in progress or starts within `soon` seconds."""
        def starting(g):
            try:
                return datetime.fromisoformat(g["kickoff"].replace("Z", "+00:00")).timestamp() - now <= self.soon
            except (KeyError, ValueError):
                return True
        return any(g["state"] == "in" or (g["state"] == "pre" and starting(g)) for g in games)

    def _upkeep(self, games: list[dict], now: float) -> None:
        """The daily data refresh (when quiet) and the pregame expectations' recomputation (see the module doc)."""
        wall = time.time()
        if self.refresh and self._job is None and wall - self.refreshed >= self.refresh_every and not self._busy(games, now):
            try:
                self.refresh()
                self.refreshed = wall
                self.log("data: refreshed stats, schedules and play-by-play")
            except Exception as e:  # try again in an hour
                self.refreshed = wall - self.refresh_every + 3600
                self.log(f"data refresh failed: {type(e).__name__}: {e}")
            else:
                self.model.reset()
                self._restart_pool()
                self.preds_at = None  # recompute the expectations from the new data now
                for t in self.games.values():
                    t.sig = None
        if self._job is not None and not self._job.is_alive():
            out, self._job, self._job_out = self._job_out or {}, None, None
            frozen = {team for g in games if g["state"] != "pre" for team in (g["home"], g["away"])}
            changed = {}
            for (season, week), fresh in out.items():
                if isinstance(fresh, Exception):
                    self.log(f"projections {season} week {week} failed: {type(fresh).__name__}: {fresh}")
                    continue
                week_changed = self.model.update_preds(season, week, fresh, frozen)
                if week_changed:
                    self._forget(season, week, sorted(week_changed))
                changed |= week_changed
            self.projected = wall
            moved = [f"{t} {a:.0f}->{b:.0f}" for t, (a, b) in sorted(changed.items()) if a is None or abs(a - b) >= 1]
            self.log(f"projections: {', '.join(moved) if moved else 'no change'}")
            for g in games:
                if g["state"] == "pre" and (g["home"] in changed or g["away"] in changed):
                    self.games.setdefault(g["event"], GameTrack()).sig = None
        # just before kickoff: the latest forecast (a storm can appear an hour before) and Kalshi's QB list (who
        # starts) for the games about to start; one recomputation covers every game in that kickoff window
        due = [g["event"] for g in games if g["state"] == "pre" and g["event"] not in self._kicked
               and 0 <= _kickoff(g) - now <= self.pre_kick]
        if (self.preds_every and self._job is None and self.weeks and any(g["state"] == "pre" for g in games)
                and (due or self.preds_at is None or wall - self.preds_at >= self.preds_every)):
            self.preds_at, weeks = wall, sorted(self.weeks)
            if due:
                self._kicked.update(due)
                self.log(f"projections: refreshing before kickoff ({len(due)} game{'s' if len(due) > 1 else ''})")

            def job():
                out = {}
                for key in weeks:
                    try:
                        out[key] = self.model.compute_preds(*key)
                    except Exception as e:
                        out[key] = e
                self._job_out = out
            self._job = threading.Thread(target=job, daemon=True)
            self._job.start()

    def _interval(self, games: list[dict], now: float) -> float:
        if any(g["state"] == "in" for g in games):
            return self.live_every
        return self.every if self._busy(games, now) else max(self.every, self.idle_every)

    # --- simulation: in this process, or in `procs` processes ---------------------------------------------------

    def _restart_pool(self, terminate: bool = False) -> None:
        """New processes after the data changed (they hold their own model); `terminate`: stop them now,
        mid-simulation (on exit: otherwise Python waits for the running ones to finish)."""
        for lane in self._lanes:
            procs = list(getattr(lane, "_processes", {}).values()) if terminate else []
            lane.shutdown(wait=False, cancel_futures=True)
            for p in procs:
                p.terminate()
        self._lanes = []

    def _forget(self, season: int, week: int, teams: list[str]) -> None:
        """The week's expectations changed for `teams`: each process re-reads them and re-anchors those games (the
        call is queued behind its current simulation, so the next one sees the change)."""
        for lane in self._lanes:
            lane.submit(_child_forget, season, week, teams)

    def _computed(self, states: list[dict]):
        """(index, state or exception, seconds) for each game state, as each simulation finishes. With several
        processes each game always goes to the same one, which anchors it once (~15 s) and keeps it."""
        if self.procs <= 1:
            for i, s in enumerate(states):
                started = time.perf_counter()
                try:
                    yield i, self.model.compute_state(s), time.perf_counter() - started
                except Exception as e:
                    yield i, e, time.perf_counter() - started
            return
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor, as_completed

        for season in {s["season"] for s in states}:  # built (and cached on disk) here once, not in every process
            self.model.setup(season)
        for season, week in {(s["season"], s["week"]) for s in states}:
            self.model.preds(season, week)
        if not self._lanes:
            ctx = multiprocessing.get_context("spawn")
            self._lanes = [ProcessPoolExecutor(1, mp_context=ctx, initializer=_child_init,
                                               initargs=(str(self.ds.data_dir),)) for _ in range(self.procs)]
        futures = {}
        for i, s in enumerate(states):
            lane = self._lane_of.setdefault(s["event"], len(self._lane_of) % self.procs)
            futures[self._lanes[lane].submit(_child_compute, s)] = i
        for f in as_completed(futures):
            try:
                out, secs = f.result()
                yield futures[f], out, secs
            except Exception as e:
                yield futures[f], e, 0.0

    def _poll_box(self, g: dict, t: GameTrack, now: float) -> bool:
        return g["state"] == "in" and (t.polled is None or now - t.polled >= self.box_every)

    def tick(self) -> int:
        """One pass: scoreboard, games.json, changed games, status.json. Returns the number of games computed."""
        now = espn.source.now()
        sb = espn.scoreboard()
        games = self._games(sb)
        self.put_json("games.json", games)
        self._upkeep(games, now)  # before the games: what it changes is recomputed in this tick
        n = 0
        polls = []  # (g, track, situation, signature, due): games whose summary is read this tick
        fast = []  # (g, track, situation): live games read from Kalshi's feed this tick
        for g in games:
            ev = g["event"]
            t = self.games.setdefault(ev, GameTrack())
            try:
                if t.error and now - t.failed < self.retry:
                    continue
                sit = espn.situation(ev, sb)
                self.weeks.add((sit["season"], sit["week"]))
                if self.feed == "kalshi" and g["state"] == "in":
                    fast.append((g, t, sit))
                    continue
                sig = espn.signature(sit)
                due = self._due(g, t, sig, now)
                if due or self._poll_box(g, t, now):
                    polls.append((g, t, sit, sig, due))
            except Exception as e:
                self._failed(g, t, e, now)
        jobs = []  # (g, track, state, signature, box)
        for (g, t, sit), s in zip(fast, self._kalshi_states(fast)):
            if isinstance(s, Exception):  # Kalshi's feed failed: ESPN's this tick
                if g["event"] not in self._kalshi_down:
                    self._kalshi_down.add(g["event"])
                    self.log(f"{g['away']} @ {g['home']}: Kalshi feed: {type(s).__name__}: {s}; using ESPN")
                sig = espn.signature(sit)
                due = self._due(g, t, sig, now)
                if due or self._poll_box(g, t, now):
                    polls.append((g, t, sit, sig, due))
                continue
            if g["event"] in self._kalshi_down:
                self._kalshi_down.discard(g["event"])
                self.log(f"{g['away']} @ {g['home']}: Kalshi feed back")
            sig, box = espn.signature(s), espn.box(s)
            if self._due(g, t, sig, now) or box != t.box:
                jobs.append((g, t, s, sig, box))
        for (g, t, sit, sig, due), sm in zip(polls, self._summaries([p[0]["event"] for p in polls])):
            try:
                if isinstance(sm, Exception):
                    raise sm
                s = espn.add_summary(sit, sm)
                t.polled = now
                box = espn.box(s)
                if due or box != t.box:
                    jobs.append((g, t, s, sig, box))
            except Exception as e:
                self._failed(g, t, e, now)
        for i, out, secs in self._computed([j[2] for j in jobs]):
            g, t, s, sig, box = jobs[i]
            if isinstance(out, Exception):
                self._failed(g, t, out, now)
                continue
            self.computations += 1
            n += 1
            t.sig, t.box, t.computed, t.error, t.out = sig, box, now, None, out
            wrote = self.put_json(f"state/{g['event']}.json", out)
            if wrote:
                card = summary(out, g)
                if self._logs(g, now):
                    self.record("state", now, card=card)
                    self._windowed.add(g["event"])
                self.series.add_state(now, card)
                self._series_at.pop(g["event"], None)  # a new state: publish the series now
            self.log(f"{g['away']} @ {g['home']} {out['clock']}: {out['now']} ({secs:.1f} s{'' if wrote else ', unchanged'})")
        if self.history is not None:  # a game entering its window: its current state, though unchanged
            for g in games:
                t = self.games.get(g["event"])
                if g["event"] not in self._windowed and t is not None and t.out is not None and self._logs(g, now):
                    self.record("state", now, card=summary(t.out, g))
                    self._windowed.add(g["event"])
        cards = [summary(self.games[g["event"]].out, g) for g in games]
        self.put_json("summary.json", cards)
        if self.prices and (self.priced is None or time.monotonic() - self.priced >= self.prices_every):
            self.priced = time.monotonic()
            props = None
            try:
                quotes = self.prices(games)
                if self.props is not None:
                    try:
                        props = self.props(games)
                    except Exception as e:  # the pages go without player prices this time
                        self.log(f"props: {type(e).__name__}: {e}")
                if self.put_json("kalshi.json", kalshi.with_players(quotes, props) if props else quotes):
                    skip = {g["event"] for g in games if not self._logs(g, now)}
                    self._record_prices(now, {ev: v for ev, v in quotes.items() if ev not in skip})
                    self.series.add_prices(now, quotes)
            except Exception as e:  # the page keeps the last prices
                self.log(f"prices: {type(e).__name__}: {e}")
                quotes = None
            if props and self.history is not None:
                try:
                    skip = {g["event"] for g in games if not self._logs(g, now)}
                    self._record_props(now, {ev: v for ev, v in props.items() if ev not in skip})
                except Exception as e:  # logging only: never stops the worker
                    self.log(f"props: {type(e).__name__}: {e}")
            if self.paper is not None and quotes is not None:
                try:
                    if self.paper.observe(now, cards, quotes):
                        self.put_json("paper.json", self.paper.report(now))
                except Exception as e:  # paper trading never stops the worker
                    self.log(f"paper: {type(e).__name__}: {e}\n{traceback.format_exc()}")
            if self.alerts is not None and quotes is not None:
                try:
                    self.alerts.observe(now, cards, quotes)
                except Exception as e:  # alerts never stop the worker
                    self.log(f"alerts: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        for ev in sorted(self.series.dirty & {g["event"] for g in games}):
            if time.monotonic() - self._series_at.get(ev, -1e9) >= self.series_every:
                self.put_json(f"series/{ev}.json", self.series.json(ev))
                self.series.dirty.discard(ev)
                self._series_at[ev] = time.monotonic()
        self.interval = self._interval(games, now)
        skew = time.time() - now  # a replay's virtual clock runs behind the viewer's: the pages correct for it
        self.put_json("status.json", {
            "updated": _iso(now), "every": self.interval, "live": sum(g["state"] == "in" for g in games),
            **({"skew": round(skew)} if abs(skew) > 60 else {}),
            "errors": {ev: t.error for ev, t in self.games.items() if t.error},
            "data": {"stats": _iso(self.refreshed) if self.refreshed else None,
                     "projections": _iso(self.projected) if self.projected else None}})
        return n

    def _summaries(self, events: list[str]) -> list:
        """ESPN's summary of each game (or the exception), fetched in parallel."""
        if len(events) <= 1:
            out = []
            for ev in events:
                try:
                    out.append(espn.summary(ev))
                except Exception as e:
                    out.append(e)
            return out
        from concurrent.futures import ThreadPoolExecutor

        def one(ev):
            try:
                return espn.summary(ev)
            except Exception as e:
                return e
        with ThreadPoolExecutor(min(8, len(events))) as pool:
            return list(pool.map(one, events))

    def _kalshi_states(self, fast: list) -> list:
        """Each live game's state from Kalshi's live data (or the exception), fetched in parallel."""
        from ..live import kalshi_feed

        def one(item):
            g, _, sit = item
            try:
                m = kalshi_feed.milestone(g["event"], g["away"], g["home"], g["kickoff"])
                if m is None:
                    raise LookupError("no Kalshi milestone for this game")
                return kalshi_feed.game_state(sit, m, *kalshi_feed.fetch(m))
            except Exception as e:
                return e
        if not fast:
            return []
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(min(8, len(fast))) as pool:
            return list(pool.map(one, fast))

    def _failed(self, g: dict, t: GameTrack, e: Exception, now: float) -> None:
        t.error, t.failed = f"{type(e).__name__}: {e}", now
        self.log(f"{g['away']} @ {g['home']}: {t.error}")
        if e.__traceback__ is not None:
            traceback.print_exception(e)

    def run(self, until=None) -> None:
        """Tick every `interval` seconds (wall clock) until `until()` is true, Ctrl-C or SIGTERM (docker stop)."""
        import signal

        if threading.current_thread() is threading.main_thread():
            def stop(*_):
                raise KeyboardInterrupt
            signal.signal(signal.SIGTERM, stop)  # so the simulation processes are shut down too
        self.start()
        try:
            while not (until and until()):
                t0 = time.monotonic()
                try:
                    self.tick()
                except Exception as e:  # the scoreboard itself failed: keep the last files, try again
                    self.log(f"tick failed: {type(e).__name__}: {e}")
                # the next tick: after `interval`, or as soon as something sets `wake`
                self.wake.wait(max(0.0, (self.interval or self.every) - (time.monotonic() - t0)))
                self.wake.clear()
        except KeyboardInterrupt:
            pass
        finally:
            self._restart_pool(terminate=True)


_MODEL: LiveModel | None = None  # in a simulation process


def _child_init(data_dir: str) -> None:
    global _MODEL
    from ..data import load

    _MODEL = LiveModel(load(data_dir))


def _child_forget(season: int, week: int, teams: list[str]) -> None:
    with _MODEL.lock:
        _MODEL.week_preds.pop((season, week), None)
        prefix = f"{season}_{week:02d}_"
        for gid in [g for g in _MODEL.params if g.startswith(prefix) and set(g[len(prefix):].split("_")) & set(teams)]:
            _MODEL.params.pop(gid)


def _child_compute(s: dict) -> tuple[dict, float]:
    started = time.perf_counter()
    return _MODEL.compute_state(s), time.perf_counter() - started


def _kickoff(g: dict) -> float:
    """A games.json row's kickoff as a Unix time (inf if unknown)."""
    try:
        return datetime.fromisoformat(g["kickoff"].replace("Z", "+00:00")).timestamp()
    except (KeyError, ValueError, AttributeError):
        return float("inf")


def iter_history(path: Path | str):
    """The records of one history file (Worker.history), oldest first, one at a time: a Sunday's file is ~130 MB
    compressed and several GB as Python objects, more than the server's memory."""
    with gzip.open(path, "rt") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def read_history(path: Path | str) -> list[dict]:
    """The records of one history file (Worker.history), oldest first."""
    return list(iter_history(path))


def props_at(records):
    """(t, {event: {ticker: market}}) after each "props" record of read_history, partial records filled in."""
    book: dict = {}
    for r in records:
        if r["kind"] != "props":
            continue
        if not r.get("partial"):
            book = {}
        for ev, tickers in (r.get("gone") or {}).items():
            for k in tickers:
                book.get(ev, {}).pop(k, None)
        for ev, ms in r["prices"].items():
            book.setdefault(ev, {}).update(ms)
        book = {ev: ms for ev, ms in book.items() if ms}
        yield r["t"], {ev: dict(ms) for ev, ms in book.items()}


def prices_at(records: list[dict]):
    """(t, every game's prices) after each "kalshi" record of read_history, partial records filled in."""
    prices = {}
    for r in records:
        if r["kind"] != "kalshi":
            continue
        if not r.get("partial"):
            prices = {}
        prices = {**{ev: v for ev, v in prices.items() if ev not in r.get("gone", ())}, **r["prices"]}
        yield r["t"], prices
