"""The player layer for a game about to start or under way (docs/player-model.md, step 5).

    ps = player_setup(ds, season)                 # cached in data/live/player_setup_<season>.pkl
    rows = game_players(ps, team, box=..., out=..., qb=...)   # one team's players, a Slate.build input
    chances(slate, row, team)                     # each player's simulated numbers, as the pages show them

`player_setup` fits what the backtest fits (players.tables): each player's target and carry share and target profile
after his latest game (a "next game" row, his earlier games decayed as for any other game), the position-situation
multipliers and the throwaway rates, from the 5 seasons before plus this one so far.

A team's players for a game: those active for it in any of its last RECENT games and in its latest one (or on the
week's injury report as expected back: `returning`), less the ones ESPN's injury report lists as out; once the game is under way, also anyone in ESPN's box score (a player with no history gets his
position's average share), with what he has so far (`now_` columns).
"""

from __future__ import annotations

import hashlib
import os
import pickle
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import Dataset
from ..nflverse import FRANCHISE, nflverse_dir
from ..sim.data import player_pbp_dir, sim_pbp_dir
from . import data as PD
from . import tables as PT
from .slate import STATS, Slate

RECENT = 3  # a team's last games whose active players count as its players for the next one
WINDOW = 5
YARD_LINES = tuple(range(5, 205, 5))  # the chances published per player: P(>= line); Kalshi's lines are on this grid
REC_LINES = tuple(range(1, 16))
SHOWN = {"rec_yds": YARD_LINES, "receptions": REC_LINES, "rush_yds": YARD_LINES}


@dataclass
class PlayerSetup:
    season: int
    shares: pd.DataFrame  # one row per player: player_id, name, key (normalized name), team, pos, recent, p_target, p_carry, prof*
    target_mult: pd.DataFrame
    carry_mult: pd.DataFrame
    no_target: tuple
    priors: dict
    dbs: pd.DataFrame | None = None  # each team's usual starting DBs: team, name, key, pay (db_starters)


def name_key(name: str) -> str:
    """'Chris Godwin Jr.' -> 'chris godwin'; 'D.J. Moore' -> 'dj moore' (to match ESPN's, Kalshi's and nflverse's names)."""
    n = unicodedata.normalize("NFD", str(name)).encode("ascii", "ignore").decode().lower()
    n = re.sub(r"[.'’]", "", n)
    n = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", n)
    return " ".join(n.replace("-", " ").split())


def _key(ds: Dataset, season: int) -> tuple:
    here = Path(__file__).parent
    code = hashlib.md5(b"".join((here / m).read_bytes() for m in ("live.py", "tables.py", "data.py"))
                       + (here.parent / "sim" / "tables.py").read_bytes()).hexdigest()
    files = [d / f"pbp_{s}.parquet" for s in range(season - WINDOW - 1, season + 1)
             for d in (player_pbp_dir(ds), sim_pbp_dir(ds))]
    files += [nflverse_dir(ds) / "snaps.csv", nflverse_dir(ds) / "players.csv", nflverse_dir(ds) / CONTRACTS]
    files += [nflverse_dir(ds) / "snap_counts" / f"snap_counts_{s}.parquet" for s in (season - 1, season)]
    return code, tuple((p.name, p.stat().st_mtime) for p in files if p.exists())


def player_setup(ds: Dataset, season: int, cache: bool = True, log=print) -> PlayerSetup:
    key = _key(ds, season)
    path = ds.data_dir / "live" / f"player_setup_{season}.pkl"
    if cache and path.exists():
        try:
            with open(path, "rb") as f:
                k, ps = pickle.load(f)
            if k == key:
                return ps
        except Exception:  # unreadable: rebuilt below
            pass
    log(f"players: fitting shares for {season} ...")
    seasons = [s for s in range(season - WINDOW - 1, season + 1) if (player_pbp_dir(ds) / f"pbp_{s}.parquet").exists()
               and (sim_pbp_dir(ds) / f"pbp_{s}.parquet").exists()]
    plays = PD.plays(ds, seasons)
    f = PT.frame(ds, seasons, plays)
    pri = PT.priors(f[f.season < season])
    # each player's "next game": his latest team and position, nothing played yet (pregame uses earlier games only)
    last = f.groupby("player_id").tail(1)
    last = last[last.season >= season - 1]
    nxt = last[["player_id", "team", "pos"]].assign(game_id="next", season=season, week=99, team_targets=1.0,
                                                   team_carries=1.0)
    for c in f.columns:
        if c not in nxt:
            nxt[c] = 0.0 if f[c].dtype.kind in "fi" else None
    both = pd.concat([f, nxt[f.columns]], ignore_index=True).sort_values(["player_id", "season", "week"])
    pre = PT.pregame(both.reset_index(drop=True), pri)
    fit = pre[pre.season.between(season - WINDOW, season - 1) & (pre.game_id != "next")]
    mt, mc = PT.fit_situations(plays[plays.season.between(season - WINDOW, season - 1)], fit)
    no_target = PT.fit_no_target(plays[plays.season.between(season - WINDOW, season - 1)])
    out = pre[pre.game_id == "next"].copy()
    # recent: active in one of his team's last RECENT games (this season's; before week 1, last season's)
    tg = f[["game_id", "team", "season", "week"]].drop_duplicates(["game_id", "team"])
    tg = tg[tg.season == (season if (tg.season == season).any() else season - 1)]
    recent = tg.sort_values("week").groupby("team").tail(RECENT)
    act = f.merge(recent[["game_id", "team"]], on=["game_id", "team"])
    out["recent"] = [(p, t) in set(zip(act.player_id, act.team)) for p, t in zip(out.player_id, out.team)]
    # latest: active in his team's latest game too. In season, a player who missed it plays the next only ~1 time in 3
    # (WR/TE/RB with 50%+ of the snaps in one of the last 3 games, 2017-26: 29-38%, vs 89-93% for the ones who played
    # it); ESPN's out list doesn't name players on injured reserve. Before week 1, last season's games all count.
    if (tg.season == season).any():
        lt = recent.groupby("team").tail(1)
        la = f.merge(lt[["game_id", "team"]], on=["game_id", "team"])
        lat = set(zip(la.player_id, la.team))
        out["latest"] = [(p, t) in lat for p, t in zip(out.player_id, out.team)]
    else:
        out["latest"] = out.recent
    # his share of the team's targets and carries over those games (missing_share)
    tot = act.drop_duplicates(["game_id", "team"]).groupby("team")[["team_targets", "team_carries"]].sum()
    mine = act.groupby(["player_id", "team"])[["targets", "carries"]].sum().reset_index()
    mine["recent_t"] = mine.targets / mine.team.map(tot.team_targets)
    mine["recent_c"] = mine.carries / mine.team.map(tot.team_carries)
    out = out.merge(mine[["player_id", "team", "recent_t", "recent_c"]], on=["player_id", "team"], how="left")
    out[["recent_t", "recent_c"]] = out[["recent_t", "recent_c"]].fillna(0.0)
    names = pd.read_csv(nflverse_dir(ds) / "players.csv", usecols=["gsis_id", "display_name"]).dropna()
    names = names.drop_duplicates("gsis_id").set_index("gsis_id").display_name
    out["name"] = out.player_id.map(names).fillna(out.player_id)
    out["key"] = out.name.map(name_key)
    keep = ["player_id", "name", "key", "team", "pos", "recent", "latest", "recent_t", "recent_c", "p_target", "p_carry"] + \
        [f"prof{i}" for i in range(len(PT.OUTCOMES))]
    try:
        dbs = db_starters(ds, season)
    except Exception as e:  # no adjustment for missing DBs
        log(f"players: no DB starters for {season}: {e}")
        dbs = None
    ps = PlayerSetup(season, out[keep].reset_index(drop=True), mt, mc, no_target, pri, dbs)
    if cache:  # written whole then renamed: other processes may be reading it
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        with open(tmp, "wb") as fh:
            pickle.dump((key, ps), fh)
        os.replace(tmp, path)
    return ps


# QB passing yards vs v3's expectation, per whole share of the team's targets (carries) in its last RECENT games held
# by players who don't play (not QBs: a QB change is v3's, the starter's own expectation): 2016-2025, 4,350 team-games
# (experiments/player_signal/missing.py; docs/player-model.md). Fit on 2016-21 alone (-40.2, +11.6), it cut v3's squared
# error on 2022-25 in 90% of game resamples; points don't move (the lines know). A missing running back: a few more passes.
MISS_TARGET_YDS, MISS_CARRY_YDS = -36.2, 14.0


def missing_share(ps: PlayerSetup, team: str, out) -> tuple[float, float, list]:
    """(share of the team's recent targets, of its recent carries, names) held by its recent players listed out."""
    outk = {name_key(n) for n in (out or ())}
    d = ps.shares[(ps.shares.team == team) & ps.shares.recent & ps.shares.key.isin(outk)] if outk else ps.shares.iloc[:0]
    if "recent_t" not in d:  # a set-up from before missing_share
        return 0.0, 0.0, []
    d = d[((d.recent_t > 0) | (d.recent_c > 0)) & (d.pos != "QB")]
    return float(d.recent_t.sum()), float(d.recent_c.sum()), list(d.name)


def missing_yards(ps: PlayerSetup, team: str, out) -> tuple[float, list]:
    """The change to the team's QB's expected passing yards for its missing players, and their names."""
    t, c, names = missing_share(ps, team, out)
    return MISS_TARGET_YDS * t + MISS_CARRY_YDS * c, names


# A player who missed his team's latest game and is on this week's injury report with no game status or Questionable
# plays the next 90% / 67% of the time (WR/TE/RB, 2017-25; not listed at all, as on injured reserve: 22%).
BACK_STATUS = {"", "Questionable"}
_reports: dict = {}


def returning(ds: Dataset, season: int, week: int) -> dict[str, set]:
    """{team: name keys} on the week's injury report (data/nflverse/injuries.csv) with no game status or Questionable:
    the ones expected back (game_players' `back`). Re-read when the file changes."""
    path = nflverse_dir(ds) / "injuries.csv"
    try:
        mt = path.stat().st_mtime
    except OSError:
        return {}
    if _reports.get("key") != (str(path), mt):
        inj = pd.read_csv(path, low_memory=False, usecols=["season", "game_type", "week", "team", "full_name", "report_status"])
        inj = inj[inj.game_type == "REG"]
        _reports.update(key=(str(path), mt), inj=inj)
    inj = _reports["inj"]
    d = inj[(inj.season == season) & (inj.week == week) & inj.report_status.fillna("").isin(BACK_STATUS)]
    out: dict[str, set] = {}
    for t, n in zip(d.team.replace(FRANCHISE), d.full_name.astype(str)):
        out.setdefault(t, set()).add(name_key(n))
    return out


# A player listed out who was active in his team's latest game: part of his share goes to players new to the rotation
# (a stand-in at his position: simulated, never shown), part, beyond the proportional split, to the teammates at his
# position; the rest is split in proportion among everyone, as before. Players with no targets (carries) in the
# team's last 3 games took 19% (21%) of a listed-out regular's targets (carries) above their usual share, and his
# position's regulars 28% (10%) more than in proportion (2012-26; data/live/analysis/rb2out/replace.py). With the
# proportional rule alone, a lead back whose #2 is out took 94% of the backs' carries in the model, 72% in fact.
STAND_IN = {"p_target": 0.19, "p_carry": 0.21}
SAME_POS = {"p_target": 0.28, "p_carry": 0.10}


def stand_ins(kept: pd.DataFrame, gone: pd.DataFrame, priors: dict) -> pd.DataFrame:
    """`kept` (a team's players) with the shares of `gone` (its listed-out players who'd have played) passed on as
    STAND_IN / SAME_POS say: the same-position bonus added to `kept`'s p_target / p_carry, and one stand-in row per
    position (player_id "stand-in:<pos>", stand_in True, his position's prior target profile) appended."""
    d = kept.copy()
    d["stand_in"] = d.get("stand_in", False)
    gone = gone[gone.pos.isin(["WR", "TE", "RB"])]
    new = []
    for pos, g in gone.groupby("pos"):
        same = (d.pos == pos) & ~d.stand_in.astype(bool)
        row = {"p_target": 0.0, "p_carry": 0.0}
        for c in ("p_target", "p_carry"):
            s = float(g[c].sum())
            row[c] = STAND_IN[c] * s
            w = d.loc[same, c]
            if w.sum() > 0:
                d.loc[same, c] = w + SAME_POS[c] * s * w / w.sum()
            else:  # nobody left at his position: the stand-in takes it
                row[c] += SAME_POS[c] * s
        pr = priors.get(pos, {}).get("profile", np.full(len(PT.OUTCOMES), 1 / len(PT.OUTCOMES)))
        new.append({"player_id": f"stand-in:{pos}", "name": f"Stand-in {pos}", "key": f"stand-in {pos.lower()}",
                    "team": g.team.iloc[0] if "team" in g else None, "pos": pos, "recent": True, "latest": True,
                    "stand_in": True, **row, **{f"prof{i}": v for i, v in enumerate(pr)}})
    if new:
        d = pd.concat([d, pd.DataFrame(new)], ignore_index=True)
    return d


def game_players(ps: PlayerSetup, team: str, box: list | None = None, out: set | None = None,
                 qb: str | None = None, back: set | None = None) -> pd.DataFrame:
    """One team's players for Slate.build. box: ESPN's box score rows for the team (espn.add_summary's `skill`:
    (name, espn id, {stat: value})); out: names listed as out (injury report); back: name keys expected back
    (`returning`: kept even if they missed the team's latest game); qb: the starting QB's name (his
    the kneels and scrambles)."""
    d = ps.shares[(ps.shares.team == team) & ps.shares.recent].copy()
    if "latest" in d:  # a set-up from before `latest` keeps everyone recent
        d = d[d.latest | d.key.isin(back or ())]
    d = d[(d.pos != "OTH") | (d.p_target + d.p_carry > 0.002)]
    outk = {name_key(n) for n in (out or ())}
    gone = d[d.key.isin(outk)]
    if "latest" in gone:  # out after missing the latest game too: whoever replaced him is already here
        gone = gone[gone.latest]
    d = stand_ins(d[~d.key.isin(outk)], gone, ps.priors)
    for c in STATS:
        d[f"now_{c}"] = 0.0
    d["espn_id"] = None
    if box:
        new = []
        for name, eid, st in box:
            k = name_key(name)
            hit = d.index[d.key == k]
            if not len(hit):  # not among the recent actives: his row from any team, else his position's average
                row = ps.shares[ps.shares.key == k].head(1).copy()
                if not len(row):
                    pos = "WR" if st.get("targets", 0) or st.get("receptions", 0) else "RB"
                    pr = ps.priors.get(pos, {"target": 0.01, "carry": 0.005, "profile": np.full(len(PT.OUTCOMES), 1 / len(PT.OUTCOMES))})
                    row = pd.DataFrame([{"player_id": f"espn:{eid}", "name": name, "key": k, "pos": pos, "recent": True,
                                         "p_target": pr["target"], "p_carry": pr["carry"],
                                         **{f"prof{i}": v for i, v in enumerate(pr["profile"])}}])
                row = row.assign(team=team, **{f"now_{c}": 0.0 for c in STATS}, espn_id=None, stand_in=False)
                new.append(row)
                si = d.index[d.stand_in.astype(bool) & (d.pos == row.pos.iloc[0])]
                for c in ("p_target", "p_carry"):  # he's the stand-in (or one of them): its share is his now
                    d.loc[si, c] = (d.loc[si, c] - float(row[c].iloc[0])).clip(lower=0.0)
                d = pd.concat([d, row], ignore_index=True)
                hit = d.index[d.key == k]
            i = hit[0]
            d.loc[i, "espn_id"] = eid
            d.loc[i, "name"] = name  # ESPN's spelling, as the page shows it
            for c in STATS:
                if c in st:
                    d.loc[i, f"now_{c}"] = float(st[c])
    d["qb"] = d.key == name_key(qb) if qb else False
    return d.reset_index(drop=True)


def _q(v: np.ndarray) -> dict:
    return {"mean": round(float(v.mean()), 2), "p10": float(np.percentile(v, 10)), "median": float(np.median(v)),
            "p90": float(np.percentile(v, 90))}


def chances(slate: Slate, row: int, team: int, players: pd.DataFrame, min_touches: float = 0.5) -> list[dict]:
    """Each player's simulated numbers (players: the game_players frame of that team, in slate order): what he has
    now, mean / 10th / 50th / 90th percentile of each stat at the end, and P(>= line) on SHOWN's grid, for players
    who get at least `min_touches` targets or carries on average (or have some already); not the stand-ins."""
    res = slate.result[row, :, team]  # (n, P, stats)
    out = []
    for j, p in enumerate(players.itertuples(index=False)):
        if getattr(p, "stand_in", False) == True:  # noqa: E712 (NaN on rows from before stand-ins)
            continue
        x = res[:, j]
        tgt, car = x[:, STATS.index("targets")].mean(), x[:, STATS.index("carries")].mean()
        now = {c: float(getattr(p, f"now_{c}")) for c in STATS}
        if tgt < min_touches and car < min_touches and not any(now.values()):
            continue
        r = {"id": p.player_id, "name": p.name, "pos": p.pos, "now": now,
             "stats": {c: _q(x[:, STATS.index(c)]) for c in ("targets", "receptions", "rec_yds", "carries", "rush_yds")},
             "td": round(float(np.mean((x[:, STATS.index("rec_td")] + x[:, STATS.index("rush_td")]) > 0)), 4)}
        r["p"] = {c: [round(float(np.mean(x[:, STATS.index(c)] >= L)), 4) for L in ls] for c, ls in SHOWN.items()
                  if (c != "rush_yds" or car >= 0.2 or now["carries"]) and (c == "rush_yds" or tgt >= 0.2 or now["targets"])}
        out.append(r)
    return sorted(out, key=lambda r: -(r["stats"]["rec_yds"]["mean"] + r["stats"]["rush_yds"]["mean"]))


# Points the opposing offense scores beyond the line's implied points when a team's usual starting DBs are listed out:
# per DB, and per % of the salary cap his contract pays a year (raw APY / that season's cap). 2019-25, 3,035
# team-games, the injury report's out list (experiments/player_signal/quality.py, docs/player-model.md). Fit on 2019-22,
# it beat a placebo (the same shifts on random games) in a 2024-25 backtest: spread Brier in-game in 92% of game
# resamples, total in 97%. A 5%-of-cap DB out: about +1.2 points.
MISS_DB_COUNT, MISS_DB_PAY = -0.04, 0.256
DB_POS = {"CB", "S", "DB", "FS", "SS"}
CONTRACTS = "quality/historical_contracts.parquet"
# salary cap by season, $M (2026: the league's projection)
CAP = {2017: 167.0, 2018: 177.2, 2019: 188.2, 2020: 198.2, 2021: 182.5, 2022: 208.2, 2023: 224.8, 2024: 255.4,
       2025: 279.2, 2026: 301.2}
NO_CONTRACT_PAY = 0.5  # % of the cap, about a minimum deal


def db_pay(ds: Dataset, season: int) -> dict:
    """{pfr id: the APY of the contract a DB is on in `season`, as a % of that season's cap} (nflverse contracts)."""
    path = nflverse_dir(ds) / CONTRACTS
    if not path.exists():
        return {}
    pl = pd.read_csv(nflverse_dir(ds) / "players.csv", usecols=["gsis_id", "pfr_id"]).dropna()
    g2p = dict(zip(pl.gsis_id, pl.pfr_id))
    ct = pd.read_parquet(path, columns=["gsis_id", "position", "year_signed", "contract_history"])
    ct = ct[ct.position.isin(["CB", "S"]) & ct.gsis_id.isin(g2p)]
    ct = ct.sort_values("year_signed").drop_duplicates("gsis_id", keep="last")
    cap = CAP.get(season, CAP[max(CAP)])
    out = {}
    for gid, hist in zip(ct.gsis_id, ct.contract_history):
        cur = [h for h in (hist if hist is not None else ()) if h.get("year_signed") and h.get("apy")
               and h.get("contract_type") not in ("Practice", "", None)
               and h["year_signed"] <= season < h["year_signed"] + max(h.get("yrs") or 1, 1)]
        if cur:
            out[g2p[gid]] = 100 * max(cur, key=lambda h: h["year_signed"])["apy"] / cap
    return out


def db_starters(ds: Dataset, season: int) -> pd.DataFrame:
    """Each team's usual starting DBs: 60%+ of the defense's snaps in 2+ of its last RECENT games (this season's and
    last's), with their pay (`db_pay`)."""
    files = [nflverse_dir(ds) / "snap_counts" / f"snap_counts_{s}.parquet" for s in (season - 1, season)]
    files = [f for f in files if f.exists()]
    if not files:
        return pd.DataFrame(columns=["team", "name", "key", "pay"])
    sn = pd.concat([pd.read_parquet(f, columns=["game_id", "season", "game_type", "week", "team", "player",
                                                "pfr_player_id", "position", "defense_pct"]) for f in files])
    sn = sn[sn.game_type == "REG"].copy()
    sn["team"] = sn.team.replace(FRANCHISE)
    games = sn[["game_id", "team", "season", "week"]].drop_duplicates().sort_values(["season", "week"])
    last = games.groupby("team").tail(RECENT)[["game_id", "team"]]
    db = sn[sn.position.isin(DB_POS) & (sn.defense_pct >= 0.6)].merge(last, on=["game_id", "team"])
    st = db.groupby(["team", "pfr_player_id"]).agg(n=("game_id", "size"), name=("player", "last")).reset_index()
    st = st[st.n >= 2]
    st["pay"] = st.pfr_player_id.map(db_pay(ds, season)).fillna(NO_CONTRACT_PAY)
    st["key"] = st.name.map(name_key)
    return st[["team", "name", "key", "pay"]].reset_index(drop=True)


def missing_db_points(ps: PlayerSetup, team: str, out) -> tuple[float, list]:
    """Points the team's opponent gains beyond the implied points for the team's usual starting DBs listed out, and
    their names."""
    if ps.dbs is None or not out:
        return 0.0, []
    keys = {name_key(n) for n in out}
    m = ps.dbs[(ps.dbs.team == team) & ps.dbs.key.isin(keys)]
    if not len(m):
        return 0.0, []
    return MISS_DB_COUNT * len(m) + MISS_DB_PAY * float(m.pay.sum()), list(m.name)
