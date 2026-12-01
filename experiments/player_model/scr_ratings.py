"""Team rating columns for 2025's games, scrambles off vs on: mean and sd over team-games."""
import pandas as pd
from nflsim.data import load
from nflsim.sim import pregame as PG, tables as T, teams as TM
ds = load(); st = PG.starters_map(ds)
sch = pd.read_csv("data/nflverse/schedules.csv"); g = sch[(sch.season == 2025) & (sch.game_type == "REG")].rename(columns={"home_team": "home", "away_team": "away"})
out = {}
for on in (False, True):
    T.SCRAMBLES = on
    su = PG.season_setup(ds, 2025, st, cache=False, log=lambda *_: None)
    pr = TM.team_params(g[["game_id", "home", "away"]], su.ratings)
    out["on" if on else "off"] = {c: pr[[f"{c}0", f"{c}1"]].stack().agg(["mean", "std"]).round(4).tolist() for c in TM.METRICS}
print(pd.DataFrame(out).to_string())
