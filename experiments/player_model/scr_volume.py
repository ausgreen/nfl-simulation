"""Where do scrambles-on's extra completions come from? Per team-game: thrown passes, completions, sacks, scrambles,
designed runs, simulated (scrambles off / on, each with its own anchor, and on with the off anchor's settings) vs real.

usage: uv run python experiments/player_model/scr_volume.py [SEASON] [--games G] [--n N]
"""
import argparse
import numpy as np, pandas as pd
from nflsim.data import load
from nflsim.sim import engine as E, pregame as PG, tables as T
from nflsim.players import data as PD

ap = argparse.ArgumentParser(); ap.add_argument("season", type=int, nargs="?", default=2025)
ap.add_argument("--games", type=int, default=80); ap.add_argument("--n", type=int, default=400)
a = ap.parse_args(); S = a.season


class Count:
    """A stand-in player layer that only counts plays per simulated game and team."""
    def begin(self, n, seed, clock):
        self.m = len(clock); self.qb = np.zeros((len(clock) // n, 2), int); self.c = {k: np.zeros((self.m, 2)) for k in ("thrown", "comp", "int", "scr", "kneel", "run")}
    @staticmethod
    def situation(*_): return None
    def _inc(self, k, g, team, w=None):
        np.add.at(self.c[k], (g, team), 1.0 if w is None else w)
    def targets(self, g, row, team, sit, complete, gain, td, ck, picked):
        self._inc("thrown", g, team); self._inc("comp", g, team, complete.astype(float)); self._inc("int", g, team, picked.astype(float))
    def carries(self, g, row, team, sit, gain, td, ck, kneel=None):
        if kneel is None: self._inc("run", g, team)
        else:
            k = np.asarray(kneel, bool)
            if k.all() and self._scr: self._inc("scr", g, team)
            else: self._inc("kneel", g, team, k.astype(float)); self._inc("run", g, team, (~k).astype(float))
    def finish(self): pass


ds = load(); starters = PG.starters_map(ds)
wf = pd.read_parquet("data/live/analysis/model_improve/wf_base.parquet", columns=["game_id", "player_id", "mu"])
mu = {(g, p): m for g, p, m in wf.itertuples(index=False)}
sch = PG.implied(pd.read_csv("data/nflverse/schedules.csv")); sch = sch[sch.game_id.str.startswith(str(S))].set_index("game_id")
pb = pd.read_parquet(f"data/nflverse/pbp_sim/pbp_{S}.parquet", columns=["game_id", "home_team", "away_team", "season_type"])
gl = []
for gid, g in pb[pb.season_type == "REG"].groupby("game_id"):
    h, aw = g.home_team.iloc[0], g.away_team.iloc[0]
    s0, s1 = starters.get((gid, h)), starters.get((gid, aw))
    if (gid, s0) in mu and (gid, s1) in mu and gid in sch.index:
        gl.append(dict(game_id=gid, home=h, away=aw, mu0=mu[(gid, s0)], mu1=mu[(gid, s1)], imp0=sch.imp0[gid], imp1=sch.imp1[gid]))
gl = pd.DataFrame(gl).sample(min(a.games, len(gl)), random_state=0).reset_index(drop=True)


def run(su, an, scr):
    c = Count(); c._scr = scr
    au = {}
    y, pt = E.simulate(su.tb, PG.kickoff_frame(an), a.n, seed=3, points=True, players=c, audit=au)
    out = {k: v.mean() for k, v in c.c.items()}
    games = 2 * len(au["snaps"])
    out["sack"] = au["n"][T.CATS.index("sack")].sum() / games
    out["snaps"] = au["snaps"].mean() / 2; out["drives"] = au["changes"].mean() / 2
    out["secs/snap"] = au["used"].sum() / au["n"].sum()
    out["pass_yds"] = y.mean(); out["points"] = pt.mean()
    return out


res = {}
T.SCRAMBLES = False
su0 = PG.season_setup(ds, S, starters, cache=False, log=lambda *_: None)
an0 = PG.game_params(su0, gl, n=500)
res["off"] = run(su0, an0, False)
T.SCRAMBLES = True
su1 = PG.season_setup(ds, S, starters, cache=False, log=lambda *_: None)
an1 = PG.game_params(su1, gl, n=500)
res["on"] = run(su1, an1, True)
res["on, off's anchor"] = run(su1, an0, True)
T.SCRAMBLES = False

p = PD.plays(ds, [S]); p = p[p.game_id.isin(gl.game_id)]
tg = 2 * len(gl)
db = p.qb_dropback == 1
res["real"] = {"thrown": ((p.pass_attempt == 1) & (p.sack != 1)).sum() / tg, "comp": (p.complete_pass == 1).sum() / tg,
               "int": (p.interception == 1).sum() / tg, "scr": (db & (p.play_type == "run")).sum() / tg,
               "kneel": (p.play_type == "qb_kneel").sum() / tg, "run": (~db & (p.play_type == "run")).sum() / tg,
               "pass_yds": p.passing_yards.fillna(0).sum() / tg, "points": np.nan, "sack": (p.sack == 1).sum() / tg}
R = pd.DataFrame(res).T
R["comp_rate"] = R.comp / R.thrown
R["dropbacks"] = R.thrown + R.sack + np.where(R.index == "off", np.nan, R.scr - R.kneel.where(R.index == "real", 0.85))
R["thr/db"] = R.thrown / R.dropbacks; R["scr/db"] = 1 - R["thr/db"] - R.sack / R.dropbacks
print(R.round(2).to_string())
cols = [c for c in an0.columns if c.startswith(("mult", "delta"))]
print("\nanchor settings, mean over games (off / on):")
print(pd.DataFrame({"off": an0[cols].mean(), "on": an1[cols].mean()}).round(3).to_string())
