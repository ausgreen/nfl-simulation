"""How often skill players leave a game, from snap counts: r = his share of the offense's snaps in a game over his
usual share (decayed mean of earlier games). A full game: r near 1 (log r ~ Normal(0, s)); an exit at a uniform time:
r = U * that, U ~ Uniform(0, 1). Fit the mixture (exit chance h, role spread s) by maximum likelihood per position."""
import numpy as np, pandas as pd
from scipy import optimize, stats
from nflsim.data import load
from nflsim.players import tables as PT

ds = load()
s = pd.read_csv("data/nflverse/snaps.csv", usecols=["game_id", "season", "week", "game_type", "pfr_player_id", "offense_pct"])
s = s[(s.game_type == "REG") & (s.season.between(2016, 2025))]
ids = pd.read_csv("data/nflverse/players.csv", usecols=["gsis_id", "pfr_id"]).dropna().drop_duplicates("pfr_id")
s = s.merge(ids, left_on="pfr_player_id", right_on="pfr_id").rename(columns={"gsis_id": "player_id"})
s["pos"] = s.player_id.map(PT.position(ds)).fillna("OTH")
s = s[s.pos.isin(["WR", "TE", "RB"])].sort_values(["player_id", "season", "week"]).reset_index(drop=True)
s["games"] = s.groupby("player_id").cumcount()
s["usual"] = s.groupby("player_id").offense_pct.transform(lambda x: x.shift().ewm(halflife=4).mean())
x = s[(s.games >= 3) & (s.usual >= 0.5) & (s.offense_pct > 0)].copy()
x["r"] = (x.offense_pct / x.usual).clip(1e-3, 3)


def nll(theta, r):
    h, ls = 1 / (1 + np.exp(-theta[0])), np.exp(theta[1])
    full = stats.lognorm.pdf(r, ls)  # log r ~ N(0, s)
    # exit: r = U * R, U ~ U(0,1), R lognormal: density of r = E[1/R; R > r]  (numerically, on a grid of R)
    q = np.exp(np.linspace(-4 * ls, 4 * ls, 81))
    w = stats.lognorm.pdf(q, ls); w /= w.sum()
    ex = ((q[None, :] > r[:, None]) * w[None, :] / q[None, :]).sum(1)
    return -np.log((1 - h) * full + h * ex + 1e-12).sum()


rows = []
for pos, g in x.groupby("pos"):
    r = g.r.to_numpy()
    fit = optimize.minimize(nll, [-3.0, np.log(0.2)], args=(r,), method="Nelder-Mead")
    h, sd = 1 / (1 + np.exp(-fit.x[0])), np.exp(fit.x[1])
    rows.append(dict(pos=pos, player_games=len(r), exit_per_game=h, role_sd=sd, share_under_half=(r < 0.5).mean()))
print(pd.DataFrame(rows).round(3).to_string(index=False))
