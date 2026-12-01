"""Players back from an absence: per team-game, the share of the team's targets in its games this season before the
last 3 held by players who sat out those 3 and play again now, vs the QB's yards minus v3's expectation.
usage: uv run python experiments/player_signal/returning.py   (after missing.py)"""
import numpy as np, pandas as pd
from nflsim.data import load
from nflsim.players import data as PD, tables as PT

ds = load(); S = range(2016, 2027)
plays = PD.plays(ds, S); f = PT.frame(ds, S, plays)
games = f[["game_id", "team", "season", "week"]].drop_duplicates(["game_id", "team"]).sort_values(["team", "season", "week"])
rows = []
for team, g in games.groupby("team"):
    g = g.reset_index(drop=True)
    for i in range(4, len(g)):
        same = g.season == g.season[i]
        early = g.game_id[same & (g.index < i - 3)]
        if g.season[i - 3] != g.season[i] or not len(early):
            continue
        last3 = set(f.player_id[f.game_id.isin(g.game_id[i - 3:i]) & (f.team == team)])
        now = set(f.player_id[(f.game_id == g.game_id[i]) & (f.team == team)])
        e = f[f.game_id.isin(early) & (f.team == team)]
        tt = e.drop_duplicates("game_id").team_targets.sum(); tc = e.drop_duplicates("game_id").team_carries.sum()
        by = e.groupby(["player_id", "pos"])[["targets", "carries"]].sum().reset_index()
        back = by[by.player_id.isin(now - last3) & (by.pos != "QB")]
        rows.append({"game_id": g.game_id[i], "team": team, "season": g.season[i], "back_t": back.targets.sum() / tt,
                     "back_c": back.carries.sum() / tc})
r = pd.DataFrame(rows)
m = pd.read_parquet("data/live/analysis/player_signal_missing.parquet").merge(r, on=["game_id", "team", "season"])
m = m[m.season.between(2016, 2025)]
print(len(m), "team-games; with someone back:", (m.back_t > 0.02).sum())
m["bin"] = pd.cut(m.back_t, [-0.01, 0.0, 0.05, 0.10, 0.20, 1.0])
print(m.groupby("bin", observed=True).res_y.agg(["size", "mean", lambda x: x.std() / np.sqrt(len(x))]).round(2).to_string())
X = np.column_stack([np.ones(len(m)), m.miss_t, m.miss_c, m.back_t, m.back_c])
b, *_ = np.linalg.lstsq(X, m.res_y, rcond=None); e = m.res_y - X @ b
print("coef miss_t %.1f miss_c %.1f back_t %.1f back_c %.1f" % tuple(b[1:]), "se", np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * e.var())[1:].round(1))
