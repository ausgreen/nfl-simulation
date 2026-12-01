"""Does it matter who's missing? Per team-game: the share of the team's targets (carries) in its last 3 games that went
to players who didn't play this game, vs the QB's passing yards minus v3's expectation (wf_base) and the team's points
minus the line's implied points.

usage: uv run python experiments/player_signal/missing.py
"""
import numpy as np, pandas as pd
from nflsim.data import load
from nflsim.players import data as PD, tables as PT
from nflsim.sim import pregame as PG

ds = load()
S = range(2016, 2027)
plays = PD.plays(ds, S)
f = PT.frame(ds, S, plays)  # active players per game, with targets, carries, team totals
games = f[["game_id", "team", "season", "week"]].drop_duplicates(["game_id", "team"]).sort_values(["team", "season", "week"])
rows = []
for team, g in games.groupby("team"):
    g = g.reset_index(drop=True)
    for i in range(3, len(g)):
        if g.season[i] != g.season[i - 3]:
            continue  # last 3 games in the same season
        prev = f[f.game_id.isin(g.game_id[i - 3:i]) & (f.team == team)]
        tt = prev.drop_duplicates("game_id").team_targets.sum()
        tc = prev.drop_duplicates("game_id").team_carries.sum()
        by = prev.groupby(["player_id", "pos"])[["targets", "carries"]].sum().reset_index()
        now = set(f.player_id[(f.game_id == g.game_id[i]) & (f.team == team)])
        miss = by[~by.player_id.isin(now) & (by.pos != "QB")]  # a QB change is v3's (the starter's own expectation)
        rows.append({"game_id": g.game_id[i], "team": team, "season": g.season[i], "week": g.week[i],
                     "miss_t": miss.targets.sum() / tt, "miss_c": miss.carries.sum() / tc,
                     "miss_wr": miss.targets[miss.pos == "WR"].sum() / tt, "miss_te": miss.targets[miss.pos == "TE"].sum() / tt,
                     "miss_rb_t": miss.targets[miss.pos == "RB"].sum() / tt,
                     "top_out": float(len(miss) and (miss.targets.max() / tt >= 0.18))})
m = pd.DataFrame(rows)
wf = pd.read_parquet("data/live/analysis/model_improve/wf_base.parquet")
m = m.merge(wf[["game_id", "team", "mu", "yards"]], on=["game_id", "team"])
raw = pd.read_csv("data/nflverse/schedules.csv")
sch = PG.implied(raw).set_index("game_id").join(raw.set_index("game_id")[["home_team"]])
from nflsim.nflverse import FRANCHISE
sch["home_team"] = sch.home_team.replace(FRANCHISE)
pts = []
for r in m.itertuples():
    s = sch.loc[r.game_id]
    home = r.team == s.home_team
    pts.append(((s.home_score if home else s.away_score), (s.imp0 if home else s.imp1)))
m["pts"], m["imp"] = zip(*pts)
m["res_y"] = m.yards - m.mu
m["res_p"] = m.pts - m.imp
m.to_parquet("data/live/analysis/player_signal_missing.parquet")
print(len(m), "team-games;", m.miss_t.describe().round(3).to_dict())
m["bin"] = pd.cut(m.miss_t, [-0.01, 0.0, 0.05, 0.10, 0.20, 0.30, 1.0])
print(m.groupby("bin", observed=True).agg(n=("res_y", "size"), yards=("res_y", "mean"), se=("res_y", lambda x: x.std() / np.sqrt(len(x))),
                                          pts=("res_p", "mean")).round(2).to_string())
import numpy.linalg as la
for target in ("res_y", "res_p"):
    d = m.dropna(subset=[target])
    X = np.column_stack([np.ones(len(d)), d.miss_wr, d.miss_te, d.miss_rb_t, d.miss_c])
    b, *_ = la.lstsq(X, d[target], rcond=None)
    e = d[target] - X @ b
    se = np.sqrt(np.diag(la.inv(X.T @ X)) * e.var())
    print(target, "coef per 100pct missing: WR %.1f (%.1f), TE %.1f (%.1f), RB targets %.1f (%.1f), carries %.1f (%.1f)" % tuple(np.ravel(list(zip(b[1:], se[1:])))))
    for s0, s1 in ((2016, 2021), (2022, 2026)):
        dd = d[d.season.between(s0, s1)]; X2 = np.column_stack([np.ones(len(dd)), dd.miss_t]); b2, *_ = la.lstsq(X2, dd[target], rcond=None)
        print(f"   {s0}-{s1}: all missing targets coef {b2[1]:.1f}")
