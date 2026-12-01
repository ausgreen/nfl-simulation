"""Does a missing defense show in the opposing offense's game? Per team-game (defense): the usual starters (60%+ of
the defense's snaps in 2+ of its last 3 games, same season) in the secondary (CB, S) and the front (DL, LB) who
didn't play, or (what's known before the game) were listed Out on the injury report; vs how the opposing offense's
game missed the simulator's team ratings, its QB's passing yards vs v3 (wf_base) and its points vs the implied points.

usage: uv run python experiments/player_signal/defense.py [--from 2017] [--to 2025]
Needs data/nflverse/snap_counts/snap_counts_<season>.parquet (nflverse's snap_counts release, with the defense columns).
"""
import argparse
from pathlib import Path

import numpy as np
import numpy.linalg as la
import pandas as pd

from nflsim.data import load
from nflsim.nflverse import FRANCHISE
from nflsim.players.live import name_key
from nflsim.sim import data as D, pregame as PG, tables as T, teams as TM

ap = argparse.ArgumentParser()
ap.add_argument("--from", dest="s0", type=int, default=2017)
ap.add_argument("--to", dest="s1", type=int, default=2025)
a = ap.parse_args()
ds = load()
GROUPS = {"db": {"CB", "S", "DB", "FS", "SS"}, "front": {"DL", "DE", "DT", "NT", "LB"}}
MET = ("sack", "scr", "int", "comp", "pass", "run")

sn = pd.concat([pd.read_parquet(f"data/nflverse/snap_counts/snap_counts_{s}.parquet") for s in range(a.s0, a.s1 + 1)])
sn = sn[sn.game_type == "REG"].copy()
sn["team"] = sn.team.replace(FRANCHISE)
sn["key"] = sn.player.map(name_key)
inj = pd.read_csv("data/nflverse/injuries.csv", low_memory=False)
inj = inj[(inj.game_type == "REG") & (inj.report_status == "Out")].copy()
inj["team"] = inj.team.replace(FRANCHISE)
out_set = set(zip(inj.season, inj.week, inj.team, inj.full_name.astype(str).map(name_key)))

games = sn[["game_id", "team", "season", "week"]].drop_duplicates().sort_values(["team", "season", "week"])
rows = []
for team, g in games.groupby("team"):
    g = g.reset_index(drop=True)
    tsn = sn[sn.team == team]
    for i in range(3, len(g)):
        if g.season[i] != g.season[i - 3]:
            continue
        prev = tsn[tsn.game_id.isin(g.game_id[i - 3:i]) & (tsn.defense_pct >= 0.6)]
        st = prev.groupby("pfr_player_id").agg(n=("game_id", "size"), pos=("position", "first"), key=("key", "first"))
        st = st[st.n >= 2]
        now = tsn[(tsn.game_id == g.game_id[i]) & (tsn.defense_snaps > 0)].pfr_player_id
        r = {"game_id": g.game_id[i], "def": team, "season": g.season[i], "week": g.week[i]}
        for grp, pos in GROUPS.items():
            s = st[st.pos.isin(pos)]
            r[f"n_{grp}"] = len(s)
            r[f"miss_{grp}"] = int((~s.index.isin(now)).sum())
            r[f"out_{grp}"] = sum((g.season[i], g.week[i], team, k) in out_set for k in s.key)
        rows.append(r)
m = pd.DataFrame(rows)
m = m[(m.n_db >= 3) & (m.n_front >= 4)]
print(len(m), "team-games; secondary starters missing", m.miss_db.value_counts().sort_index().to_dict(),
      "listed Out", m.out_db.value_counts().sort_index().to_dict())
print("listed Out that didn't play: db %.2f front %.2f; didn't play that were listed Out: db %.2f front %.2f" % (
    m.out_db.sum() and (np.minimum(m.out_db, m.miss_db).sum() / m.out_db.sum()),
    m.out_front.sum() and (np.minimum(m.out_front, m.miss_front).sum() / m.out_front.sum()),
    np.minimum(m.out_db, m.miss_db).sum() / m.miss_db.sum(), np.minimum(m.out_front, m.miss_front).sum() / m.miss_front.sum()))

# per game, how the offense facing that defense missed the ratings (cached: ~2 min to build)
cache = Path(f"data/live/analysis/game_residuals_{a.s0}_{a.s1}.parquet")
if cache.exists():
    r = pd.read_parquet(cache)
else:
    out = []
    for season in range(a.s0, a.s1 + 1):
        su = PG.season_setup(ds, season)
        prep = T.prepare(D.load(ds, [season]))
        res = TM.play_residuals(su.tb, prep)
        rates = TM.league_rates(su.tb, prep)
        g = res.groupby(["game_id", "off", "def"])
        s, c = g[list(MET)].sum(min_count=1), g[list(MET)].count()
        s.columns, c.columns = [f"{k}_s" for k in MET], [f"{k}_n" for k in MET]
        gg = pd.concat([s, c], axis=1).reset_index()
        rt = su.ratings.set_index(["game_id", "team"])
        for k in MET:
            o = rt[f"off_{k}"].reindex(list(zip(gg.game_id, gg.off))).to_numpy()
            d = rt[f"def_{k}"].reindex(list(zip(gg.game_id, gg["def"]))).to_numpy()
            scale = rates[k] * (1 - rates[k]) if TM.METRICS[k][1] else 1.0
            gg[k] = gg[f"{k}_s"] / gg[f"{k}_n"] - (o + d) * scale
        gg["season"] = season
        out.append(gg)
    r = pd.concat(out)
    r.to_parquet(cache)
m = m.merge(r, on=["game_id", "def", "season"])
wf = pd.read_parquet("data/live/analysis/model_improve/wf_base.parquet")
m = m.merge(wf[["game_id", "team", "mu", "yards"]].rename(columns={"team": "off"}), on=["game_id", "off"], how="left")
raw = pd.read_csv("data/nflverse/schedules.csv")
sch = PG.implied(raw).set_index("game_id").join(raw.set_index("game_id")[["home_team"]])
sch["home_team"] = sch.home_team.replace(FRANCHISE)
s = sch.reindex(m.game_id)
home = m.off.to_numpy() == s.home_team.to_numpy()
m["res_p"] = np.where(home, s.home_score - s.imp0, s.away_score - s.imp1)
m["res_y"] = m.yards - m.mu
m.to_parquet("data/live/analysis/player_signal_defense.parquet")


def fit(y, X, w=None):
    w = np.ones(len(y)) if w is None else w / w.mean()
    W = np.sqrt(w)
    b, *_ = la.lstsq(X * W[:, None], y * W, rcond=None)
    e = y - X @ b
    cov = la.inv((X * w[:, None]).T @ X) * (w * e ** 2).sum() / (len(y) - X.shape[1])
    return b, np.sqrt(np.diag(cov))


cols = ["sack", "scr", "int", "comp", "pass", "run", "res_y", "res_p"]
print("\nopposing offense per play beyond the ratings, by secondary starters missing; QB yds vs v3; points vs implied")
m["bin"] = m.miss_db.clip(upper=3)
t = m.groupby("bin")[cols].mean()
t.insert(0, "n", m.groupby("bin").size())
print(t.round(4).to_string())
mid = (a.s0 + a.s1) // 2
for pre in ("miss", "out"):
    print(f"\nper starter ({'did not play' if pre == 'miss' else 'listed Out'}), secondary and front together: "
          "coef (se); halves of the seasons")
    for k in cols:
        d = m.dropna(subset=[k])
        w = d[f"{k}_n"].to_numpy(float) if f"{k}_n" in d else None
        X = np.column_stack([np.ones(len(d)), d[f"{pre}_db"], d[f"{pre}_front"]])
        b, se = fit(d[k].to_numpy(), X, w)
        hv = []
        for h0, h1 in ((a.s0, mid), (mid + 1, a.s1)):
            dd = d[d.season.between(h0, h1)]
            ww = dd[f"{k}_n"].to_numpy(float) if f"{k}_n" in dd else None
            bh, _ = fit(dd[k].to_numpy(), np.column_stack([np.ones(len(dd)), dd[f"{pre}_db"], dd[f"{pre}_front"]]), ww)
            hv.append(bh[1:])
        print(f"{k:6s} db {b[1]:+.4f} ({se[1]:.4f}) t={b[1]/se[1]:+.1f} [{hv[0][0]:+.4f} {hv[1][0]:+.4f}] | "
              f"front {b[2]:+.4f} ({se[2]:.4f}) t={b[2]/se[2]:+.1f} [{hv[0][1]:+.4f} {hv[1][1]:+.4f}]")
