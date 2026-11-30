"""Score a player backtest: calibration, Brier vs the last-8-games baseline, mean bias.  usage: score.py [SEASON]"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "experiments/player_model")
S = int(sys.argv[1]) if len(sys.argv) > 1 else 2025
R = pd.read_parquet(f"data/live/analysis/player_model/bt_{S}.parquet")
LINES = {"rec_yds": (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 125, 150), "receptions": (1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
         "rush_yds": (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 125)}
pd.set_option("display.width", 200)
print(f"{S}: {len(R)} player-games ({R.game_id.nunique()} games)\n")

print("mean per player-game, simulated vs actual:")
for pos in ("WR", "TE", "RB", "QB"):
    x = R[R.pos == pos]
    print(f"  {pos} ({len(x)}): targets {x.mean_targets.mean():.2f} / {x.act_targets.mean():.2f}, receptions {x.mean_rec.mean():.2f} / {x.act_receptions.mean():.2f}, "
          f"rec yds {x.mean_rec_yds.mean():.1f} / {x.act_rec_yds.mean():.1f}, carries {x.mean_carries.mean():.2f} / {x.act_carries.mean():.2f}, rush yds {x.mean_rush_yds.mean():.1f} / {x.act_rush_yds.mean():.1f}")
team = R.groupby(["game_id", "team"])[["mean_rec_yds", "act_rec_yds", "mean_targets", "act_targets", "mean_carries", "act_carries"]].sum().mean()
print("  per team-game:", team.round(1).to_dict())

print("\nBrier (lower is better) on player-games with a baseline; model / baseline / skill vs baseline:")
rows = []
for stat, ls in LINES.items():
    for L in ls:
        p, b = R[f"p_{stat}_{L}"], R[f"b_{stat}_{L}"]
        y = (R[f"act_{'receptions' if stat == 'receptions' else stat}"] >= L).astype(float)
        m = b.notna() & ((p > 0.02) | (y > 0))  # leave out the lines nobody could reach
        bm, bb = ((p[m] - y[m]) ** 2).mean(), ((b[m] - y[m]) ** 2).mean()
        rows.append(dict(stat=stat, line=L, n=int(m.sum()), rate=y[m].mean(), model=bm, baseline=bb, skill=1 - bm / bb))
B = pd.DataFrame(rows)
print(B.round(4).to_string(index=False))

print("\ncalibration, all lines pooled (predicted bin: mean predicted, actual rate, n):")
for stat, ls in LINES.items():
    P = np.concatenate([R[f"p_{stat}_{L}"].to_numpy() for L in ls])
    Y = np.concatenate([(R[f"act_{stat}"] >= L).to_numpy(float) for L in ls])
    bins = np.array([0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0001])
    i = np.digitize(P, bins) - 1
    t = pd.DataFrame({"bin": i, "p": P, "y": Y}).groupby("bin").agg(pred=("p", "mean"), act=("y", "mean"), n=("y", "size"))
    print(f"  {stat}: " + "  ".join(f"{r.pred:.2f}->{r.act:.2f}" for r in t.itertuples()))
