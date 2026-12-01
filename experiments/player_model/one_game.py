"""One game simulated from kickoff with the player layer: team outcomes unchanged, receivers' yards = the passers',
each player's simulated numbers vs what he did.  usage: one_game.py <game_id>"""
import sys, time
import numpy as np, pandas as pd
from nflsim.data import Dataset
from nflsim.sim import engine as E, pregame as PG, data as D
from nflsim.players import data as PD, tables as PT
from nflsim.players.slate import Slate, STATS

gid = sys.argv[1] if len(sys.argv) > 1 else "2025_10_KC_DEN"
season = int(gid[:4])
ds = Dataset()
t0 = time.time()
starters = PG.starters_map(ds)
setup = PG.season_setup(ds, season, starters)
g = D.load(ds, [season]); g = g[g.game_id == gid]
home, away = g.home_team.iloc[0], g.away_team.iloc[0]
mu = PG._expected_yards(ds, gid, [starters.get((gid, home)), starters.get((gid, away))])
sched = PG.implied(pd.read_csv(ds.data_dir / "nflverse" / "schedules.csv")); line = sched[sched.game_id == gid].iloc[0]
games = pd.DataFrame({"game_id": [gid], "home": [home], "away": [away], "mu0": [mu.get(starters.get((gid, home)), np.nan)],
                      "mu1": [mu.get(starters.get((gid, away)), np.nan)], "imp0": [line.imp0], "imp1": [line.imp1]})
an = PG.game_params(setup, games, n=2000)
print(f"set-up {time.time() - t0:.0f} s")

plays = PD.plays(ds, range(season - 6, season + 1))
f = PT.frame(ds, range(season - 6, season + 1), plays)
pri = PT.priors(f[f.season < season])
pre = PT.pregame(f, pri)
mt, mc = PT.fit_situations(plays[plays.season.between(season - 5, season - 1)], pre[pre.season.between(season - 5, season - 1)])
team = {}
for k, t in ((0, home), (1, away)):
    d = pre[(pre.game_id == gid) & (pre.team == t)].copy()
    d["qb"] = d.player_id == starters.get((gid, t))
    d["name"] = d.player_id.map(pd.read_csv("data/nflverse/players.csv").set_index("gsis_id").display_name).fillna(d.player_id)
    team[k] = d
ko = PG.kickoff_frame(an)
n = 4000
y0, p0 = E.simulate(setup.tb, ko, n, seed=3, points=True)
sl = Slate.build([team, team], mt, mc)
y1, p1 = E.simulate(setup.tb, ko, n, seed=3, points=True, players=sl)
print("team outcomes identical with the player layer:", np.array_equal(y0, y1) and np.array_equal(p0, p1))
res = np.concatenate([sl.result[0], sl.result[1]])  # (2n, 2, P, stats)
yy = np.concatenate([y1[0], y1[1]])
for k in (0, 1):
    rec = res[:, k, :, STATS.index("rec_yds")].sum(1)
    qb_full = yy[:, k]
    print(f"team {k}: receivers' yards >= starter's in {np.mean(rec >= qb_full - 1e-9):.1%} of games, equal in {np.mean(np.abs(rec - qb_full) < 1e-9):.1%}"
          f" (the rest: a backup QB threw some)")
act = PD.player_games(plays[plays.game_id == gid]).set_index("player_id")
for k, t in ((0, home), (1, away)):
    rows = []
    for j, pid in enumerate(sl.ids[0][k]):
        x = res[:, k, j]
        if x[:, [0, 4]].mean() < 0.3:
            continue
        a = act.loc[pid] if pid in act.index else None
        rows.append(dict(player=sl.names[0][k][j], pos=team[k].pos.iloc[j], sim_targets=x[:, 0].mean(), sim_rec_yds=x[:, 2].mean(),
                         rec_yds_p10_p90=f"{np.percentile(x[:, 2], 10):.0f}-{np.percentile(x[:, 2], 90):.0f}",
                         sim_carries=x[:, 4].mean(), sim_rush_yds=x[:, 5].mean(),
                         act_targets=a.targets if a is not None else 0, act_rec_yds=a.rec_yds if a is not None else 0,
                         act_carries=a.carries if a is not None else 0, act_rush_yds=a.rush_yds if a is not None else 0))
    print(f"\n{t}")
    print(pd.DataFrame(rows).sort_values("sim_targets", ascending=False).round(1).to_string(index=False))
td = np.concatenate([sl.first_td[0], sl.first_td[1]])
print("\nfirst TD: no TD", f"{np.mean(td < 0):.1%}")
