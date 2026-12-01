"""Does a depth-role prior (position x the player's air yards per target) beat the position's mix for the profile?"""
import sys, itertools
sys.argv = ["x", "noop=1"]
import numpy as np, pandas as pd
exec(open("experiments/player_model/eval_shares.py").read().split("if len(sys.argv) > 1")[0])
ADOT_EDGES = np.array([4, 7, 10, 13])
O = [f"o{i}" for i in range(len(PT.OUTCOMES))]


def with_adot(pre, k_adot, k_prof, hl_prof, train_max):
    s = PT._ewm(pre, ["air", "targets"], hl_prof, 0.5)
    pos_adot = pre[pre.season <= train_max].groupby("pos").apply(lambda x: x.air.sum() / max(x.targets.sum(), 1))
    adot = (s.air + k_adot * pre.pos.map(pos_adot).fillna(7)) / (s.targets + k_adot)
    b = pre.pos + ":" + pd.Series(np.searchsorted(ADOT_EDGES, adot.to_numpy()), index=pre.index).astype(str)
    tr = pre.season <= train_max
    mix = pre[tr].groupby(b[tr])[O].sum() + 1.0
    mix = mix.div(mix.sum(1), axis=0)
    posmix = (pre[tr].groupby("pos")[O].sum() + 1.0)
    posmix = posmix.div(posmix.sum(1), axis=0)
    m = mix.reindex(b).to_numpy()
    fall = posmix.reindex(pre.pos).to_numpy()
    m = np.where(np.isnan(m), fall, m)
    cnt = PT._ewm(pre, O, hl_prof, 0.5).to_numpy()
    prof = cnt + k_prof * m
    prof /= prof.sum(1, keepdims=True)
    out = pre.copy()
    for i, c in enumerate(O):
        out[f"prof{i}"] = prof[:, i]
    return out


pri = PT.priors(f[f.season < 2020])
pre0 = PT.pregame(f, pri, PT.Params(half_life_profile=1e6, k_profile=160))
base = score(pre0, range(2020, 2025), "target")[0]
print("position mix, k=160:", round(score(pre0, range(2020, 2025), "target", profile=True)[0] - base, 4))
rows = []
for ka, kp, hl in itertools.product((5, 20), (40, 160, 640), (32, 1e6)):
    pre = with_adot(pre0, ka, kp, hl, 2019)
    rows.append(dict(k_adot=ka, k_profile=kp, hl=hl, gain=score(pre, range(2020, 2025), "target", profile=True)[0] - base))
print(pd.DataFrame(rows).sort_values("gain", ascending=False).head(6).to_string(index=False))
