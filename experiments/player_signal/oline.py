"""Does a missing offensive line show in the play mix? Per team-game (offense): the usual starting linemen (60%+ of
the offense's snaps in 2+ of its last 3 games, same season) who didn't play, vs how the game's sack, scramble,
interception and completion rates, pass lean and yards per run missed the simulator's team ratings (offense + the
opponent's defense, from earlier games), and the QB's passing yards vs v3 (wf_base), points vs the implied points.

usage: uv run python experiments/player_signal/oline.py [--from 2017] [--to 2025]
"""
import argparse

import numpy as np
import numpy.linalg as la
import pandas as pd

from nflsim.data import load
from nflsim.nflverse import FRANCHISE
from nflsim.sim import data as D, pregame as PG, tables as T, teams as TM

ap = argparse.ArgumentParser()
ap.add_argument("--from", dest="s0", type=int, default=2017)
ap.add_argument("--to", dest="s1", type=int, default=2025)
a = ap.parse_args()
ds = load()
OL = {"T", "G", "C", "OL", "G/T", "C/G", "G/C", "OT"}
TACKLE = {"T", "OT", "G/T"}

# --- who's missing
sn = pd.read_csv("data/nflverse/snaps.csv", low_memory=False)
sn = sn[(sn.game_type == "REG") & sn.season.between(a.s0, a.s1)].copy()
sn["team"] = sn.team.replace(FRANCHISE)
ol = sn[sn.position.isin(OL)]
games = sn[["game_id", "team", "season", "week"]].drop_duplicates().sort_values(["team", "season", "week"])
rows = []
for team, g in games.groupby("team"):
    g = g.reset_index(drop=True)
    for i in range(3, len(g)):
        if g.season[i] != g.season[i - 3]:
            continue
        prev = ol[ol.game_id.isin(g.game_id[i - 3:i]) & (ol.team == team)]
        st = prev[prev.offense_pct >= 0.6].groupby("pfr_player_id").agg(n=("game_id", "size"), pos=("position", "first"))
        st = st[st.n >= 2]
        now = ol[(ol.game_id == g.game_id[i]) & (ol.team == team)].set_index("pfr_player_id").offense_pct
        played = st.index.isin(now.index)
        part = np.array([now.get(p, 0.0) for p in st.index])
        rows.append({"game_id": g.game_id[i], "team": team, "season": g.season[i], "week": g.week[i],
                     "n_st": len(st), "miss": int((~played).sum()),
                     "miss_t": int((~played & st.pos.isin(TACKLE).to_numpy()).sum()),
                     "miss_i": int((~played & ~st.pos.isin(TACKLE).to_numpy()).sum()),
                     "left": int((played & (part < 0.5)).sum())})  # played but left early (in-game injury)
m = pd.DataFrame(rows)
m = m[m.n_st >= 4]  # a settled line
print(len(m), "team-games;", m.miss.value_counts().sort_index().to_dict(), "missing starters")

# --- how the game missed the ratings
MET = ("sack", "scr", "int", "comp", "pass", "run")
out = []
for season in range(a.s0, a.s1 + 1):
    su = PG.season_setup(ds, season)
    prep = T.prepare(D.load(ds, [season]))
    res = TM.play_residuals(su.tb, prep)
    rates = TM.league_rates(su.tb, prep)
    g = res.groupby(["game_id", "off", "def"])
    s, c = g[list(MET)].sum(min_count=1), g[list(MET)].count()
    s.columns = [f"{k}_s" for k in MET]
    c.columns = [f"{k}_n" for k in MET]
    gg = pd.concat([s, c], axis=1).reset_index()
    rt = su.ratings.set_index(["game_id", "team"])
    for k in MET:
        o = rt[f"off_{k}"].reindex(list(zip(gg.game_id, gg.off))).to_numpy()
        d = rt[f"def_{k}"].reindex(list(zip(gg.game_id, gg["def"]))).to_numpy()
        scale = rates[k] * (1 - rates[k]) if TM.METRICS[k][1] else 1.0
        gg[f"{k}_x"] = (o + d) * scale  # expected per-play shift from the ratings
        gg[k] = gg[f"{k}_s"] / gg[f"{k}_n"] - gg[f"{k}_x"]  # per play, beyond the ratings
    gg["season"] = season
    out.append(gg)
r = pd.concat(out).rename(columns={"off": "team"})
m = m.merge(r, on=["game_id", "team", "season"])
wf = pd.read_parquet("data/live/analysis/model_improve/wf_base.parquet")
m = m.merge(wf[["game_id", "team", "mu", "yards"]], on=["game_id", "team"], how="left")
raw = pd.read_csv("data/nflverse/schedules.csv")
sch = PG.implied(raw).set_index("game_id").join(raw.set_index("game_id")[["home_team"]])
sch["home_team"] = sch.home_team.replace(FRANCHISE)
s = sch.reindex(m.game_id)
home = (m.team.to_numpy() == s.home_team.to_numpy())
m["res_p"] = np.where(home, s.home_score - s.imp0, s.away_score - s.imp1)
m["res_y"] = m.yards - m.mu
m.to_parquet("data/live/analysis/player_signal_oline.parquet")

# --- results
print("\nper play beyond the ratings, by usual starters missing (sack/scr/int per dropback, comp per throw, "
      "pass lean, run yds/carry); QB yds vs v3; points vs implied")
cols = ["sack", "scr", "int", "comp", "pass", "run", "res_y", "res_p"]
m["bin"] = m.miss.clip(upper=3)
t = m.groupby("bin")[cols].mean()
t.insert(0, "n", m.groupby("bin").size())
print(t.round(4).to_string())


def fit(y, X, w=None):
    w = np.ones(len(y)) if w is None else w / w.mean()  # normalized: the residual variance is per game
    W = np.sqrt(w)
    b, *_ = la.lstsq(X * W[:, None], y * W, rcond=None)
    e = y - X @ b
    cov = la.inv((X * w[:, None]).T @ X) * (w * e ** 2).sum() / (w.sum() - X.shape[1])
    return b, np.sqrt(np.diag(cov))


print("\nper missing starter (weighted by the plays it counts): coef (se), t-stat; tackles vs interior")
for k in cols:
    d = m.dropna(subset=[k])
    w = d[f"{k}_n"].to_numpy(float) if f"{k}_n" in d else None
    b, se = fit(d[k].to_numpy(), np.column_stack([np.ones(len(d)), d.miss]), w)
    b2, se2 = fit(d[k].to_numpy(), np.column_stack([np.ones(len(d)), d.miss_t, d.miss_i]), w)
    halves = []
    for h0, h1 in ((a.s0, (a.s0 + a.s1) // 2), ((a.s0 + a.s1) // 2 + 1, a.s1)):
        dd = d[d.season.between(h0, h1)]
        ww = dd[f"{k}_n"].to_numpy(float) if f"{k}_n" in dd else None
        bh, _ = fit(dd[k].to_numpy(), np.column_stack([np.ones(len(dd)), dd.miss]), ww)
        halves.append(bh[1])
    print(f"{k:6s} {b[1]:+.4f} ({se[1]:.4f}) t={b[1]/se[1]:+.1f} | tackle {b2[1]:+.4f} ({se2[1]:.4f}) "
          f"interior {b2[2]:+.4f} ({se2[2]:.4f}) | halves {halves[0]:+.4f} {halves[1]:+.4f}")
base = {k: (m[f"{k}_s"].sum() + 0) / m[f"{k}_n"].sum() for k in ("sack", "scr", "int")}
print("\nmean residual per play overall (for scale):", {k: round(v, 4) for k, v in base.items()},
      "league sack rate ~", round(float(TM.league_rates(su.tb, prep)["sack"]), 4))
