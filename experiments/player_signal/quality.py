"""Missing players weighted by quality, for every position group, with an out-of-sample check.

Per team-game, a group's usual starters (60%+ of the unit's snaps in 2+ of its last 3 games, same season) who didn't
play, or (what's known before the game) were listed Out, weighted by quality:

- pay_raw: the APY of his contract that season as a % of that season's cap;
- pay: normalized pay, an estimate of his market value: a veteran deal's APY as a % of the cap in the year it was
  signed (so old deals aren't shrunk by cap growth); on a rookie deal (Drafted / UDFA / ERFA), what players drafted
  in the same round and group got on their next deal (median, as a % of the cap that year, from deals signed before
  this season); undrafted on a rookie deal: the 25th percentile of round 7;
- stat (not for linemen on offense, which have no public per-player numbers): coverage for DBs and LBs, yards saved
  per game vs a league-average defender ((league - his) yards/target allowed, shrunk with 80 targets, x his targets
  per game); pressures for DL and LBs, pressures per game above the group's average (shrunk with 4 games); from
  earlier games this season and last (PFR advanced stats, since 2018); tackling for DL and LBs, tackles not missed
  per game vs a league-average tackler (missed rate shrunk with 30 attempts).

Outcomes: for the defense groups, the offense facing them; for the offensive line, its own offense. The QB's passing
yards vs v3 (wf_base), sacks per dropback, completions per throw and yards per run beyond the team ratings, points vs the implied
points. Regressions control for the count of missing starters. Out of sample: fit on the early seasons, apply
count + quality terms (no intercept) to the late seasons, and compare the squared error with no adjustment
(bootstrap over games).

usage: uv run python experiments/player_signal/quality.py [--from 2019] [--split 2022] [--to 2025]
Needs data/nflverse/snap_counts/, data/nflverse/quality/ (contracts, advstats_week_def_<s>) and
data/live/analysis/game_residuals_2017_2025.parquet (defense.py). Writes data/live/analysis/quality/<group>.parquet.
"""
import argparse
from pathlib import Path

import numpy as np
import numpy.linalg as la
import pandas as pd

from nflsim.nflverse import FRANCHISE
from nflsim.players.live import name_key
from nflsim.sim import pregame as PG

ap = argparse.ArgumentParser()
ap.add_argument("--from", dest="s0", type=int, default=2019)
ap.add_argument("--split", type=int, default=2022, help="last season of the fit for the out-of-sample check")
ap.add_argument("--to", dest="s1", type=int, default=2025)
a = ap.parse_args()
OUT = Path("data/live/analysis/quality")
OUT.mkdir(parents=True, exist_ok=True)
CAP = {y: c for y, c in zip(range(2006, 2027), (102.0, 109.0, 116.0, 123.0, 130.0, 120.0, 120.6, 123.0, 133.0, 143.28,
                                                  155.27, 167.0, 177.2, 188.2, 198.2, 182.5, 208.2, 224.8, 255.4, 279.2,
                                                  301.2))}  # salary cap, $M (2010: uncapped, 130 used)
# group: (snap positions, contract positions, side, pct column, min starters, stats)
GROUPS = {
    "db": ({"CB", "S", "DB", "FS", "SS"}, {"CB", "S"}, "def", "defense_pct", 3, ("cov",)),
    "lb": ({"LB", "ILB", "OLB", "MLB"}, {"LB"}, "def", "defense_pct", 1, ("cov", "pres", "tkl")),
    "dl": ({"DL", "DE", "DT", "NT"}, {"IDL", "ED"}, "def", "defense_pct", 2, ("pres", "tkl")),
    "ol": ({"T", "G", "C", "OL", "G/T", "C/G", "G/C", "OT"}, {"LT", "RT", "LG", "RG", "C"}, "off", "offense_pct", 4, ()),
}
ROOKIE = {"Drafted", "UDFA", "ERFA"}
SECOND = {"UFA", "Extension", "Franchise", "Transition", "RFA", "SFA"}

# --- pay
pl = pd.read_csv("data/nflverse/players.csv").dropna(subset=["gsis_id", "pfr_id"])
g2p = dict(zip(pl.gsis_id, pl.pfr_id))
ct = pd.read_parquet("data/nflverse/quality/historical_contracts.parquet",
                     columns=["gsis_id", "position", "year_signed", "draft_round", "contract_history"])
ct = ct[ct.gsis_id.isin(g2p)].sort_values("year_signed").drop_duplicates("gsis_id", keep="last")
cpos = dict(zip(ct.gsis_id, ct.position))
career = {}
for gid, rnd, hist in zip(ct.gsis_id, ct.draft_round, ct.contract_history):
    if hist is None:
        continue
    cs = sorted((h for h in hist if h.get("year_signed") and h.get("apy") and h.get("contract_type") not in ("Practice", "", None)),
                key=lambda h: h["year_signed"])
    if cs:
        career[gid] = (rnd, cs)
group_of = {cp: g for g, v in GROUPS.items() for cp in v[1]}
# next-deal value by (group, round): (year signed, % of cap) of the first non-rookie deal after a rookie one
nxt = []
for gid, (rnd, cs) in career.items():
    g = group_of.get(cpos[gid])
    if g is None or not (rnd == rnd) or cs[0]["contract_type"] != "Drafted":
        continue
    later = [h for h in cs[1:] if h["contract_type"] in SECOND and h["year_signed"] > cs[0]["year_signed"]]
    if later and int(later[0]["year_signed"]) in CAP:
        h = later[0]
        nxt.append((g, int(rnd), int(h["year_signed"]), 100 * h["apy"] / CAP[int(h["year_signed"])]))
nxt = pd.DataFrame(nxt, columns=["g", "rnd", "year", "pct"])


def rookie_value(g, rnd, season):
    d = nxt[(nxt.g == g) & (nxt.year < season)]
    if rnd == rnd and rnd:
        return float(d.pct[d.rnd == int(rnd)].median()) if (d.rnd == int(rnd)).any() else np.nan
    return float(d.pct[d.rnd == 7].quantile(0.25))


rv_cache = {}
pay_raw, pay_norm, stage = {}, {}, {}
for gid, (rnd, cs) in career.items():
    g = group_of.get(cpos[gid])
    if g is None:
        continue
    for season in range(a.s0, a.s1 + 1):
        cur = [h for h in cs if h["year_signed"] <= season < h["year_signed"] + max(h.get("yrs") or 1, 1)]
        if not cur:
            continue
        h = cur[-1]
        key = (g2p[gid], season)
        pay_raw[key] = 100 * h["apy"] / CAP[season]
        if h["contract_type"] in ROOKIE:
            k2 = (g, rnd if rnd == rnd else None, season)
            if k2 not in rv_cache:
                rv_cache[k2] = rookie_value(g, rnd, season)
            pay_norm[key], stage[key] = rv_cache[k2], "rookie"
        else:
            pay_norm[key], stage[key] = 100 * h["apy"] / CAP[int(h["year_signed"])], "vet"
print(f"pay for {len(pay_raw)} player-seasons ({sum(v == 'rookie' for v in stage.values())} on rookie deals)")

# --- stats per (pfr id) from earlier games
adv = pd.concat([pd.read_parquet(f"data/nflverse/quality/advstats_week_def_{s}.parquet")
                 for s in range(max(a.s0 - 1, 2018), a.s1 + 1)])
adv = adv[adv.game_type == "REG"]
lg_ypt = adv.def_yards_allowed.sum() / adv.def_targets.sum()
lg_miss = adv.def_missed_tackles.sum() / (adv.def_tackles_combined.sum() + adv.def_missed_tackles.sum())
cum = {pid: (d.season.to_numpy(), d.week.to_numpy(), d.def_targets.fillna(0).to_numpy(),
             d.def_yards_allowed.fillna(0).to_numpy(), d.def_pressures.fillna(0).to_numpy(),
             d.def_tackles_combined.fillna(0).to_numpy(), d.def_missed_tackles.fillna(0).to_numpy())
       for pid, d in adv.groupby("pfr_player_id")}


def stat(pid, season, week, kind, lg_pres):
    if pid not in cum:
        return 0.0
    s, w, t, y, p, tk, mt = cum[pid]
    k = ((s == season) & (w < week)) | (s == season - 1)
    n = k.sum()
    if not n:
        return 0.0
    if kind == "cov":
        T = t[k].sum()
        return (lg_ypt - (y[k].sum() + 80 * lg_ypt) / (T + 80)) * T / n
    if kind == "tkl":  # tackles not missed vs a league-average tackler, per game (missed rate shrunk with 30 attempts)
        A, M = tk[k].sum() + mt[k].sum(), mt[k].sum()
        return (lg_miss - (M + 30 * lg_miss) / (A + 30)) * A / n
    return (p[k].sum() + 4 * lg_pres) / (n + 4) - lg_pres


sn = pd.concat([pd.read_parquet(f"data/nflverse/snap_counts/snap_counts_{s}.parquet") for s in range(a.s0, a.s1 + 1)])
sn = sn[sn.game_type == "REG"].copy()
sn["team"] = sn.team.replace(FRANCHISE)
sn["key"] = sn.player.map(name_key)
inj = pd.read_csv("data/nflverse/injuries.csv", low_memory=False)
inj = inj[(inj.game_type == "REG") & (inj.report_status == "Out")].copy()
inj["team"] = inj.team.replace(FRANCHISE)
out_set = set(zip(inj.season, inj.week, inj.team, inj.full_name.astype(str).map(name_key)))

res = pd.read_parquet("data/live/analysis/game_residuals_2017_2025.parquet")
wf = pd.read_parquet("data/live/analysis/model_improve/wf_base.parquet")[["game_id", "team", "mu", "yards"]]
raw = pd.read_csv("data/nflverse/schedules.csv")
sch = PG.implied(raw).set_index("game_id").join(raw.set_index("game_id")[["home_team"]])
sch["home_team"] = sch.home_team.replace(FRANCHISE)


def build(group):
    pos, _, side, pct, min_n, stats = GROUPS[group]
    gs = sn[sn.position.isin(pos)]
    lg_pres = 0.0
    if "pres" in stats:  # league pressures per game among this group's players with a game logged
        ids = set(gs.pfr_player_id)
        d = adv[adv.pfr_player_id.isin(ids)]
        lg_pres = d.def_pressures.sum() / len(d)
    games = sn[["game_id", "team", "season", "week"]].drop_duplicates().sort_values(["team", "season", "week"])
    rows = []
    for team, g in games.groupby("team"):
        g = g.reset_index(drop=True)
        tsn = gs[gs.team == team]
        for i in range(3, len(g)):
            if g.season[i] != g.season[i - 3]:
                continue
            season, week = g.season[i], g.week[i]
            prev = tsn[tsn.game_id.isin(g.game_id[i - 3:i]) & (tsn[pct] >= 0.6)]
            st = prev.groupby("pfr_player_id").agg(n=("game_id", "size"), key=("key", "first"))
            st = st[st.n >= 2]
            if len(st) < min_n:
                continue
            snapcol = "defense_snaps" if side == "def" else "offense_snaps"
            now = set(tsn.pfr_player_id[(tsn.game_id == g.game_id[i]) & (tsn[snapcol] > 0)])
            r = {"game_id": g.game_id[i], "team": team, "season": season, "week": week, "n_st": len(st)}
            for pre, gone in (("miss", [p not in now for p in st.index]),
                              ("out", [(season, week, team, k) in out_set for k in st.key])):
                ids = st.index[np.array(gone, bool)]
                r[f"{pre}_n"] = len(ids)
                r[f"{pre}_pay_raw"] = sum(pay_raw.get((p, season), 0.5) for p in ids)  # no contract found: ~minimum
                r[f"{pre}_pay"] = sum(np.nan_to_num(pay_norm.get((p, season), 0.5), nan=0.5) for p in ids)
                for kind in stats:
                    r[f"{pre}_{kind}"] = sum(stat(p, season, week, kind, lg_pres) for p in ids)
            r["unit_pay"] = sum(np.nan_to_num(pay_norm.get((p, season), 0.5), nan=0.5) for p in st.index)
            rows.append(r)
    m = pd.DataFrame(rows)
    # outcomes: the offense facing a defense group, or the line's own offense
    on = "def" if side == "def" else "off"
    m = m.rename(columns={"team": on}).merge(res, on=["game_id", on, "season"])
    m = m.merge(wf.rename(columns={"team": "off"}), on=["game_id", "off"], how="left")
    s = sch.reindex(m.game_id)
    home = m.off.to_numpy() == s.home_team.to_numpy()
    m["res_p"] = np.where(home, s.home_score - s.imp0, s.away_score - s.imp1)
    m["res_y"] = m.yards - m.mu
    m["home"] = home
    return m


def fit(y, X, w=None):
    w = np.ones(len(y)) if w is None else w / w.mean()
    W = np.sqrt(w)
    b, *_ = la.lstsq(X * W[:, None], y * W, rcond=None)
    e = y - X @ b
    cov = la.inv((X * w[:, None]).T @ X) * (w * e ** 2).sum() / (len(y) - X.shape[1])
    return b, np.sqrt(np.diag(cov))


OUTCOMES = ("res_y", "res_p", "sack", "comp", "run")
rng = np.random.default_rng(0)
summary = []
for group in GROUPS:
    m = build(group)
    m.to_parquet(OUT / f"{group}.parquet")
    stats = GROUPS[group][5]
    # how well each pay measure lines up with the stats, among usual starters (unit level: unit pay vs nothing here)
    print(f"\n=== {group}: {len(m)} team-games; starters missing (didn't play)",
          m.miss_n.clip(upper=3).value_counts().sort_index().to_dict(), "listed Out", m.out_n.clip(upper=3).value_counts().sort_index().to_dict())
    for pre in ("miss", "out"):
        for q in ("pay_raw", "pay") + tuple(stats):
            for k in OUTCOMES:
                d = m.dropna(subset=[k])
                w = d[f"{k}_n"].to_numpy(float) if f"{k}_n" in d else None
                X = np.column_stack([np.ones(len(d)), d[f"{pre}_n"], d[f"{pre}_{q}"]])
                b, se = fit(d[k].to_numpy(), X, w)
                # out of sample: fit early, apply late
                tr, te = d[d.season <= a.split], d[d.season > a.split]
                wtr = tr[f"{k}_n"].to_numpy(float) if w is not None else None
                bt, _ = fit(tr[k].to_numpy(), np.column_stack([np.ones(len(tr)), tr[f"{pre}_n"], tr[f"{pre}_{q}"]]), wtr)
                adj = te[f"{pre}_n"].to_numpy() * bt[1] + te[f"{pre}_{q}"].to_numpy() * bt[2]
                y = te[k].to_numpy()
                wte = te[f"{k}_n"].to_numpy(float) if w is not None else np.ones(len(te))
                gain = wte * (y ** 2 - (y - adj) ** 2)  # > 0: the adjustment helped
                bs = np.array([gain[i].sum() for i in rng.integers(0, len(gain), (1000, len(gain)))])
                summary.append(dict(group=group, pre=pre, q=q, outcome=k, coef=b[2], se=b[2] and se[2], t=b[2] / se[2],
                                    cnt=b[1], cnt_se=se[1], coef_early=bt[2], oos_gain=gain.sum() / wte.sum(),
                                    oos_p=(bs > 0).mean(), n_aff=int((te[f"{pre}_n"] > 0).sum())))
S = pd.DataFrame(summary)
S.to_parquet(OUT / "summary.parquet")
pd.set_option("display.width", 200)
for group in GROUPS:
    print(f"\n=== {group}: coef per unit of quality (se), t; count coef; fit 2019-{a.split} coef; "
          f"{a.split + 1}-{a.s1} out-of-sample: mean sq-error gain and % of game resamples better")
    print(S[S.group == group].drop(columns="group").round(4).to_string(index=False))
