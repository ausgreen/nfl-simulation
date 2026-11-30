"""The target profile's parameters, scored on 2020-2024: mean log chance of the actual target given the outcome."""
import sys, itertools
sys.argv = ["x", "noop=1"]
import numpy as np, pandas as pd
exec(open("experiments/player_model/eval_shares.py").read().split("if len(sys.argv) > 1")[0])
rows = []
for hl, k in itertools.product((8, 16, 32, 1e6), (10, 20, 40, 80, 160)):
    prm = PT.Params(half_life_profile=hl, k_profile=k)
    pri = PT.priors(f[f.season < 2020])
    pre = PT.pregame(f, pri, prm)
    base = score(pre, range(2020, 2025), "target")[0]
    rows.append(dict(half_life_profile=hl, k_profile=k, gain=score(pre, range(2020, 2025), "target", profile=True)[0] - base))
print(pd.DataFrame(rows).sort_values("gain", ascending=False).head(6).to_string(index=False))
