"""Is the scrambles-on pass-result table calibrated? Its mean chances over real dropbacks vs what happened, in the
seasons it was fit on and in the next one. usage: uv run python experiments/player_model/scr_table.py [SEASON]"""
import sys
import numpy as np, pandas as pd
from nflsim.data import load
from nflsim.sim import data as D, pregame as PG, tables as T

S = int(sys.argv[1]) if len(sys.argv) > 1 else 2025
T.SCRAMBLES = True
ds = load(); starters = PG.starters_map(ds)
tb = T.fit(D.load(ds, range(S - PG.WINDOW, S)), starters)
for label, seasons in (("fit seasons", range(S - PG.WINDOW, S)), (str(S), [S])):
    s = T.prepare(D.load(ds, seasons))
    ps = s[s.call == "pass"]
    q = tb.pass_out.probs[tb.pass_out.cell(d=ps.d, t=ps.t, z=ps.z, c=ps.c, s=ps.s)]
    obs = pd.get_dummies(pd.Categorical(ps.pass_out, categories=T.pass_labels())).to_numpy(float)
    print(f"\n{label}: {len(ps)} dropbacks")
    print(pd.DataFrame({"table": q.mean(0), "real": obs.mean(0)}, index=T.pass_labels()).round(4).to_string())
