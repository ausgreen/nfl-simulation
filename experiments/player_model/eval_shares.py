"""Who gets the ball, scored on held-out plays: the mean log chance the model gave the actual target / carrier.

usage: uv run python experiments/player_model/eval_shares.py [grid]
Seasons 2016-2025 of history; parameters chosen on 2020-2024, reported on 2025. Situation multipliers are fit on the
seasons before the scored one (as tables.py fits on the 5 before)."""
import itertools, sys, time
import numpy as np, pandas as pd
from nflsim.data import Dataset
from nflsim.players import data as PD, tables as PT

ds = Dataset()
t0 = time.time()
plays = PD.plays(ds, range(2016, 2026))
f = PT.frame(ds, range(2016, 2026), plays)
print(f"{len(plays):,} plays, {len(f):,} active player-games ({time.time() - t0:.0f} s)", flush=True)
TGT = (plays.pass_attempt == 1) & (plays.sack != 1) & plays.receiver_player_id.notna()
RUN = (plays.rush_attempt == 1) & plays.rusher_player_id.notna()


def score(pre, seasons, kind, sit_m=None, profile=False):
    """Mean log chance of the actual player on the kind's plays in `seasons`, and the share of plays scored."""
    mask, who, share = (TGT, "receiver_player_id", "p_target") if kind == "target" else (RUN, "rusher_player_id", "p_carry")
    x = plays[mask & plays.season.isin(seasons)]
    x = x.assign(sit=PT.situation(x), oc=PT.outcome(x) if kind == "target" else 0, pid=np.arange(len(x)))
    cand = x[["pid", "game_id", "posteam", who, "sit", "oc"]].merge(
        pre, left_on=["game_id", "posteam"], right_on=["game_id", "team"])
    w = cand[share].to_numpy()
    if sit_m is not None:
        m = sit_m.stack()
        w = w * m.reindex(pd.MultiIndex.from_arrays([cand.sit.map(dict(enumerate(PT.SITUATIONS))), cand.pos])).fillna(1.0).to_numpy()
    if profile:
        prof = cand[[f"prof{i}" for i in range(len(PT.OUTCOMES))]].to_numpy()
        w = w * prof[np.arange(len(cand)), cand.oc.to_numpy()]
    cand = cand.assign(w=w)
    tot = cand.groupby("pid").w.transform("sum")
    hit = cand[cand[who] == cand.player_id]
    ll = np.log((hit.w / tot.loc[hit.index]).clip(lower=1e-6))
    return ll.mean(), len(hit) / len(x)


def run(prm, seasons, verbose=False):
    pri = PT.priors(f[f.season < min(seasons)])
    pre = PT.pregame(f, pri, prm)
    out = {}
    for kind in ("target", "carry"):
        base = PT.pregame(f, pri, PT.Params(**{**prm.__dict__, "k_target": 1e9, "k_carry": 1e9}))
        out[(kind, "position average")] = score(base, seasons, kind)
        out[(kind, "player share")] = score(pre, seasons, kind)
        # situation multipliers from the 5 seasons before each scored season
        lls, n = [], 0
        for s in seasons:
            tr = plays[plays.season.between(s - 5, s - 1)]
            mt, mc = PT.fit_situations(tr, pre[pre.season.between(s - 5, s - 1)])
            m = mt if kind == "target" else mc
            a = score(pre, [s], kind, m)
            b = score(pre, [s], kind, m, profile=True) if kind == "target" else None
            lls.append((a, b))
        out[(kind, "+ situation")] = (np.mean([a[0] for a, _ in lls]), np.mean([a[1] for a, _ in lls]))
        if kind == "target":
            out[(kind, "+ profile (given the outcome)")] = (np.mean([b[0] for _, b in lls]), np.mean([b[1] for _, b in lls]))
    return out, (mt, mc)


if len(sys.argv) > 1 and sys.argv[1] == "grid":
    rows = []
    for hl, off, kt, kc in itertools.product((2, 3, 4, 6), (0.4, 0.7), (2, 5, 10), (2, 5, 10)):
        prm = PT.Params(half_life=hl, offseason=off, k_target=kt, k_carry=kc)
        pri = PT.priors(f[f.season < 2020])
        pre = PT.pregame(f, pri, prm)
        rows.append(dict(half_life=hl, offseason=off, k_target=kt, k_carry=kc,
                         target=score(pre, range(2020, 2025), "target")[0], carry=score(pre, range(2020, 2025), "carry")[0]))
        print(rows[-1], flush=True)
    g = pd.DataFrame(rows)
    print(g.sort_values("target", ascending=False).head(5).to_string(index=False))
    print(g.sort_values("carry", ascending=False).head(5).to_string(index=False))
else:
    prm = PT.Params(**dict(a.split("=") for a in sys.argv[1:]) and {k: float(v) for k, v in (a.split("=") for a in sys.argv[1:])})
    out, (mt, mc) = run(prm, [2025])
    print(prm)
    for (kind, name), (ll, cov) in out.items():
        print(f"{kind:7s} {name:32s} mean log chance {ll:+.4f}  (chance of the actual player, geometric mean {np.exp(ll):.3f}; {cov:.1%} of plays scored)")
    print("\ntarget multipliers (2020-2024 fit):\n", mt.round(2).to_string())
    print("\ncarry multipliers:\n", mc.round(2).to_string())
