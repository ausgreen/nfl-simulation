"""Two player-backtest arms on the same player-games: Brier and log loss per market, QB rushing, QB passing lines.
usage: compare.py SEASON LABEL_A LABEL_B"""
import sys
import numpy as np, pandas as pd
S, A, B = int(sys.argv[1]), sys.argv[2], sys.argv[3]
d = "data/live/analysis/player_model"
LINES = {"rec_yds": (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 125, 150), "receptions": tuple(range(1, 11)),
         "rush_yds": (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 125)}
a = pd.read_parquet(f"{d}/bt_{S}{A}.parquet").set_index(["game_id", "player_id"])
b = pd.read_parquet(f"{d}/bt_{S}{B}.parquet").set_index(["game_id", "player_id"])
idx = a.index.intersection(b.index); a, b = a.loc[idx], b.loc[idx]
rng = np.random.default_rng(0)
games = np.array(sorted({g for g, _ in idx}))
gi = pd.Index(games).get_indexer(idx.get_level_values(0))


def scores(x, stat, ls, mask=None):
    y = np.concatenate([(a[f"act_{stat}"] >= L).to_numpy(float) for L in ls])
    p = np.concatenate([x[f"p_{stat}_{L}"].to_numpy() for L in ls])
    g = np.tile(gi, len(ls))
    if mask is not None:
        m = np.tile(mask, len(ls)); y, p, g = y[m], p[m], g[m]
    return (p - y) ** 2, g


print(f"{S}: {A} vs {B}, {len(idx)} player-games")
for stat, ls in LINES.items():
    for label, mask in (("all", None), ("QBs", (a.pos == "QB").to_numpy()), ("non-QBs", (a.pos != "QB").to_numpy())):
        if stat != "rush_yds" and label != "all":
            continue
        ea, g = scores(a, stat, ls, mask); eb, _ = scores(b, stat, ls, mask)
        per = np.bincount(g, ea - eb, minlength=len(games)); cnt = np.bincount(g, minlength=len(games))
        boot = [per[w].sum() / cnt[w].sum() for w in rng.integers(0, len(games), (1000, len(games)))]
        print(f"  {stat:10s} {label:8s} Brier {ea.mean():.5f} -> {eb.mean():.5f}  ({B} better in {np.mean(np.array(boot) > 0):.0%} of game resamples)")
qa, qb = a[a.pos == "QB"], b[b.pos == "QB"]
print(f"  QB rushing per game: carries {qa.mean_carries.mean():.2f} / {qb.mean_carries.mean():.2f} (actual {qa.act_carries.mean():.2f}), "
      f"yards {qa.mean_rush_yds.mean():.1f} / {qb.mean_rush_yds.mean():.1f} (actual {qa.act_rush_yds.mean():.1f})")
QA = pd.read_parquet(f"{d}/qb_{S}{A}.parquet").dropna(subset=["act_pass_yds"]).set_index(["game_id", "player_id"])
QB = pd.read_parquet(f"{d}/qb_{S}{B}.parquet").dropna(subset=["act_pass_yds"]).set_index(["game_id", "player_id"])
i2 = QA.index.intersection(QB.index); QA, QB = QA.loc[i2], QB.loc[i2]
cols = [c for c in QA.columns if c.startswith("p_pass_")]
ya = np.concatenate([(QA.act_pass_yds >= int(c.split("_")[-1])).to_numpy(float) for c in cols])
ba = np.mean((np.concatenate([QA[c].to_numpy() for c in cols]) - ya) ** 2)
bb = np.mean((np.concatenate([QB[c].to_numpy() for c in cols]) - ya) ** 2)
print(f"  QB passing lines ({len(i2)} starts): Brier {ba:.5f} -> {bb:.5f}; mean simulated yards {QA.mean_pass_yds.mean():.1f} / {QB.mean_pass_yds.mean():.1f} (actual {QA.act_pass_yds.mean():.1f})")
