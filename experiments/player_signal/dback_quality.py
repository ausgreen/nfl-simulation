"""Does a missing GOOD defensive back move the opposing QB? Per team-game (defense), the usual starting DBs (60%+ of
the defense's snaps in 2+ of the last 3 games, same season) who didn't play (or were listed Out), weighted by quality:

- pay: the APY of the contract he's on that season, as a share of that season's salary cap (raw: rookie deals and
  old contracts aren't normalized yet, see docs/player-model.md);
- coverage: yards per target he allowed in earlier games (this season and last, PFR advanced stats since 2018),
  shrunk to the league with K targets, as yards saved per game vs a league-average defender
  ((league - his) yards/target x his targets per game).

Outcomes as in defense.py: the opposing QB's passing yards vs v3 (wf_base), completions per throw beyond the ratings,
points vs the implied points. Regressions control for the count of missing starters, so the quality terms are what a
good one adds over an average one.

usage: uv run python experiments/player_signal/dback_quality.py [--from 2019] [--to 2025]
Needs data/nflverse/snap_counts/ and data/nflverse/quality/ (historical_contracts.parquet, advstats_week_def_<s>.parquet)
and data/live/analysis/game_residuals_2017_2025.parquet (from defense.py).
"""
import argparse

import numpy as np
import numpy.linalg as la
import pandas as pd

from nflsim.nflverse import FRANCHISE
from nflsim.players.live import name_key
from nflsim.sim import pregame as PG

ap = argparse.ArgumentParser()
ap.add_argument("--from", dest="s0", type=int, default=2019)
ap.add_argument("--to", dest="s1", type=int, default=2025)
ap.add_argument("--k", type=float, default=80.0, help="shrinkage: pseudo-targets at the league yards/target")
a = ap.parse_args()
DB = {"CB", "S", "DB", "FS", "SS"}
CAP = {2016: 155.27, 2017: 167.0, 2018: 177.2, 2019: 188.2, 2020: 198.2, 2021: 182.5, 2022: 208.2, 2023: 224.8,
       2024: 255.4, 2025: 279.2, 2026: 301.2}  # salary cap, $M

# --- pay per (pfr id, season)
pl = pd.read_csv("data/nflverse/players.csv").dropna(subset=["gsis_id", "pfr_id"])
g2p = dict(zip(pl.gsis_id, pl.pfr_id))
ct = pd.read_parquet("data/nflverse/quality/historical_contracts.parquet", columns=["gsis_id", "position", "contract_history"])
ct = ct[ct.position.isin(["CB", "S", "SAF", "FS", "SS", "DB"]) & ct.gsis_id.isin(g2p)]
pay = {}
for gid, hist in zip(ct.gsis_id, ct.contract_history):
    if hist is None:
        continue
    cs = sorted((h for h in hist if h.get("year_signed") and h.get("apy") and h.get("contract_type") != "Practice"),
                key=lambda h: h["year_signed"])
    for season in range(a.s0, a.s1 + 1):
        cur = [h for h in cs if h["year_signed"] <= season < h["year_signed"] + max(h.get("yrs") or 1, 1)]
        if cur:
            pay[(g2p[gid], season)] = 100 * cur[-1]["apy"] / CAP[season]  # % of the cap
print(f"pay for {len(pay)} DB-seasons")

# --- coverage per (pfr id, game): from earlier games, this season and last
adv = pd.concat([pd.read_parquet(f"data/nflverse/quality/advstats_week_def_{s}.parquet")
                 for s in range(max(a.s0 - 1, 2018), a.s1 + 1)])
adv = adv[adv.game_type == "REG"].sort_values(["season", "week"])
lg_ypt = adv.def_yards_allowed.sum() / adv.def_targets.sum()

sn = pd.concat([pd.read_parquet(f"data/nflverse/snap_counts/snap_counts_{s}.parquet") for s in range(a.s0, a.s1 + 1)])
sn = sn[sn.game_type == "REG"].copy()
sn["team"] = sn.team.replace(FRANCHISE)
sn["key"] = sn.player.map(name_key)
inj = pd.read_csv("data/nflverse/injuries.csv", low_memory=False)
inj = inj[(inj.game_type == "REG") & (inj.report_status == "Out")].copy()
inj["team"] = inj.team.replace(FRANCHISE)
out_set = set(zip(inj.season, inj.week, inj.team, inj.full_name.astype(str).map(name_key)))
cum = {}  # pfr id -> per (season, week) list for the earlier-games lookup
for pid, d in adv.groupby("pfr_player_id"):
    cum[pid] = (d.season.to_numpy(), d.week.to_numpy(), d.def_targets.fillna(0).to_numpy(),
                d.def_yards_allowed.fillna(0).to_numpy())


def coverage(pid, season, week):
    """(league - his shrunk) yards/target x his targets per game, from earlier games this season and last."""
    if pid not in cum:
        return 0.0
    s, w, t, y = cum[pid]
    k = ((s == season) & (w < week)) | (s == season - 1)
    if not k.any():
        return 0.0
    T, Y = t[k].sum(), y[k].sum()
    ypt = (Y + a.k * lg_ypt) / (T + a.k)
    return (lg_ypt - ypt) * T / k.sum()


games = sn[["game_id", "team", "season", "week"]].drop_duplicates().sort_values(["team", "season", "week"])
rows = []
for team, g in games.groupby("team"):
    g = g.reset_index(drop=True)
    tsn = sn[(sn.team == team) & sn.position.isin(DB)]
    for i in range(3, len(g)):
        if g.season[i] != g.season[i - 3]:
            continue
        season, week = g.season[i], g.week[i]
        prev = tsn[tsn.game_id.isin(g.game_id[i - 3:i]) & (tsn.defense_pct >= 0.6)]
        st = prev.groupby("pfr_player_id").agg(n=("game_id", "size"), key=("key", "first"))
        st = st[st.n >= 2]
        if len(st) < 3:
            continue
        now = set(tsn.pfr_player_id[(tsn.game_id == g.game_id[i]) & (tsn.defense_snaps > 0)])
        r = {"game_id": g.game_id[i], "def": team, "season": season, "week": week, "n_db": len(st)}
        for pre, gone in (("miss", [p not in now for p in st.index]),
                          ("out", [(season, week, team, k) in out_set for k in st.key])):
            ids = st.index[np.array(gone, bool)]
            r[f"{pre}_n"] = len(ids)
            r[f"{pre}_pay"] = sum(pay.get((p, season), np.nan) for p in ids) if len(ids) else 0.0
            r[f"{pre}_cov"] = sum(coverage(p, season, week) for p in ids)
            r[f"{pre}_top"] = float(any(pay.get((p, season), 0) >= 4.0 for p in ids))  # a 4%+-of-cap DB out
        r["team_pay"] = np.nansum([pay.get((p, season), np.nan) for p in st.index])
        rows.append(r)
m = pd.DataFrame(rows)
print(len(m), "team-games; with pay for every missing starter:", int(m.miss_pay.notna().sum()),
      "| a 4%+-of-cap DB didn't play:", int(m.miss_top.sum()), "listed Out:", int(m.out_top.sum()))

r = pd.read_parquet("data/live/analysis/game_residuals_2017_2025.parquet")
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
m.to_parquet("data/live/analysis/player_signal_dback_quality.parquet")


def fit(y, X, w=None):
    w = np.ones(len(y)) if w is None else w / w.mean()
    W = np.sqrt(w)
    b, *_ = la.lstsq(X * W[:, None], y * W, rcond=None)
    e = y - X @ b
    cov = la.inv((X * w[:, None]).T @ X) * (w * e ** 2).sum() / (len(y) - X.shape[1])
    return b, np.sqrt(np.diag(cov))


print(f"\nleague yards/target {lg_ypt:.2f}; quality of the missing (didn't play): pay % of cap",
      m.miss_pay[m.miss_n > 0].describe().round(2)[["mean", "50%", "max"]].to_dict(),
      "coverage yds/game saved", m.miss_cov[m.miss_n > 0].describe().round(2)[["mean", "min", "max"]].to_dict())
mid = (a.s0 + a.s1) // 2
for pre in ("miss", "out"):
    d0 = m.dropna(subset=[f"{pre}_pay"])
    print(f"\n{'did not play' if pre == 'miss' else 'listed Out'} ({len(d0)} games): coef (se) [halves], "
          "with the count of missing starters as a control")
    for k in ("res_y", "comp", "res_p"):
        d = d0.dropna(subset=[k])
        w = d[f"{k}_n"].to_numpy(float) if f"{k}_n" in d else None
        for q in ("pay", "cov", "top"):
            X = lambda dd: np.column_stack([np.ones(len(dd)), dd[f"{pre}_n"], dd[f"{pre}_{q}"]])
            b, se = fit(d[k].to_numpy(), X(d), w)
            hv = []
            for h0, h1 in ((a.s0, mid), (mid + 1, a.s1)):
                dd = d[d.season.between(h0, h1)]
                hv.append(fit(dd[k].to_numpy(), X(dd), dd[f"{k}_n"].to_numpy(float) if w is not None else None)[0][2])
            unit = {"pay": "per % of cap", "cov": "per yd/game saved", "top": "4%+ DB out"}[q]
            print(f"  {k:5s} {unit:18s} {b[2]:+.4f} ({se[2]:.4f}) t={b[2]/se[2]:+.1f} [{hv[0]:+.4f} {hv[1]:+.4f}]"
                  f"   count {b[1]:+.4f} ({se[1]:.4f})")
