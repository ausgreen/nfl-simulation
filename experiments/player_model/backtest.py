"""Player backtest: every 2025 game simulated from kickoff with the player layer; each player's chance of each
receiving-yards, receptions and rushing-yards line vs what he did, and vs a baseline (his own last 8 games).

usage: uv run python experiments/player_model/backtest.py [SEASON] [--n N]
Writes data/live/analysis/player_model/bt_<SEASON>.parquet (one row per player-game: the simulated chances, the
baseline's, the outcome). Games are anchored as experiments/model_improve/backtest.py does
(data/live/analysis/model_improve/an_<SEASON>_cur.parquet); shares, situations and profiles use only earlier games.
"""
import argparse, time
from pathlib import Path
import numpy as np, pandas as pd
from nflsim.data import load
from nflsim.sim import engine as E, pregame as PG
from nflsim.players import data as PD, tables as PT
from nflsim.players.slate import Slate, STATS

LINES = {"rec_yds": (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 125, 150),
         "receptions": (1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
         "rush_yds": (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 125)}
OUT = Path("data/live/analysis/player_model")

ap = argparse.ArgumentParser(); ap.add_argument("season", type=int, nargs="?", default=2025); ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--label", default="", help="written as bt_<SEASON><label>.parquet")
ap.add_argument("--scrambles", action="store_true", help="sim.tables.SCRAMBLES on (refits the tables)")
ap.add_argument("--anchor", action="store_true", help="anchor the games now instead of reading an_<SEASON>_cur")
ap.add_argument("--lists", action="store_true", help="each team's players as the live app lists them before kickoff: "
                "active in its previous game (or in its last 3 and on the week's report with no status or Questionable), "
                "less the report's Out / Doubtful; not who actually played")
ap.add_argument("--stand-in", action="store_true", help="with --lists: players.live.stand_ins for the listed-out")
a = ap.parse_args()
if a.scrambles:
    from nflsim.sim import tables as T_
    T_.SCRAMBLES = True
S = a.season
t0 = time.time()
ds = load()
starters = PG.starters_map(ds)
su = PG.season_setup(ds, S, starters, cache=not a.scrambles, log=lambda *_: None)
if a.anchor or a.scrambles:  # as experiments/model_improve/anchor_save.py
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
    an = PG.game_params(su, pd.DataFrame(gl), n=500)
else:
    an = pd.read_parquet(f"data/live/analysis/model_improve/an_{S}_cur.parquet")
plays = PD.plays(ds, range(S - 6, S + 1))
f = PT.frame(ds, range(S - 6, S + 1), plays)
pri = PT.priors(f[f.season < S])
pre = PT.pregame(f, pri)
mt, mc = PT.fit_situations(plays[plays.season.between(S - 5, S - 1)], pre[pre.season.between(S - 5, S - 1)])
no_target = PT.fit_no_target(plays[plays.season.between(S - 5, S - 1)])
act = PD.player_games(plays[plays.season == S]).set_index(["game_id", "player_id"])
pbp_g = plays[plays.season == S][["game_id", "posteam"]].drop_duplicates()
home = pd.read_parquet(f"data/nflverse/pbp_sim/pbp_{S}.parquet", columns=["game_id", "home_team", "away_team"]).drop_duplicates("game_id").set_index("game_id")
an = an[an.game_id.isin(home.index)].reset_index(drop=True)
print(f"set-up {time.time() - t0:.0f} s, {len(an)} games; no receiver: {no_target[0]:.1%} of incompletions, {no_target[1]:.1%} of interceptions", flush=True)


def team_players(gid, team):
    d = pre[(pre.game_id == gid) & (pre.team == team)].copy()
    d = d[(d.pos != "OTH") | (d.p_target + d.p_carry > 0.002)]  # linemen: no shares worth simulating
    d["qb"] = d.player_id == starters.get((gid, team))
    return d.reset_index(drop=True)


if a.lists:
    from nflsim.nflverse import FRANCHISE
    from nflsim.players import live as PL
    inj = pd.read_csv("data/nflverse/injuries.csv", low_memory=False,
                      usecols=["season", "game_type", "week", "team", "gsis_id", "report_status"])
    inj = inj[(inj.game_type == "REG") & inj.season.between(S - 1, S)]
    inj["team"] = inj.team.replace(FRANCHISE)
    st = inj.report_status.fillna("")
    outs = inj[st.isin(["Out", "Doubtful"])].groupby(["season", "week", "team"]).gsis_id.agg(set).to_dict()
    backs = inj[st.isin(["", "Questionable"])].groupby(["season", "week", "team"]).gsis_id.agg(set).to_dict()
    pp = pre[pre.season.between(S - 1, S)]
    by_game = {k: g for k, g in pp.groupby(["game_id", "team"])}
    order = pp[["game_id", "team", "season", "week"]].drop_duplicates().sort_values(["season", "week"])
    prev = {}
    for t, g in order.groupby("team"):
        gl = list(g.game_id)
        for i, gid in enumerate(gl):
            prev[(gid, t)] = gl[max(0, i - 3):i]
    short = {}  # (game, team) -> its listed-out players who'd have played


def team_players_lists(gid, team):
    p3 = prev.get((gid, team)) or []
    if not p3:
        return actual_players(gid, team)
    s, w = int(gid[:4]), int(gid[5:7])
    latest = by_game[(p3[-1], team)]
    recent = pd.concat([by_game[(g, team)] for g in p3])
    ids = set(latest.player_id) | (set(recent.player_id) & backs.get((s, w, team), set()))
    now = by_game.get((gid, team), pre.iloc[:0]).set_index("player_id")
    last = recent.drop_duplicates("player_id", keep="last").set_index("player_id")
    d = pd.concat([now.loc[now.index.intersection(list(ids))], last.loc[list(ids - set(now.index))]]).reset_index()
    d = d.assign(game_id=gid, team=team)
    d = d[(d.pos != "OTH") | (d.p_target + d.p_carry > 0.002)]
    out = outs.get((s, w, team), set())
    gone = d[d.player_id.isin(out) & d.player_id.isin(set(latest.player_id))]
    short[(gid, team)] = len(gone[gone.pos.isin(["WR", "TE", "RB"])]) > 0
    d = d[~d.player_id.isin(out)]
    if a.stand_in:
        d = PL.stand_ins(d, gone, pri)
    d["qb"] = d.player_id == starters.get((gid, team))
    return d.reset_index(drop=True)


actual_players = team_players
if a.lists:
    team_players = team_players_lists  # noqa: F811
rows, qrows = [], []
CH = 12  # games per simulate call
for i in range(0, len(an), CH):
    part = an.iloc[i:i + CH]
    teams = [{0: team_players(g, home.home_team[g]), 1: team_players(g, home.away_team[g])} for g in part.game_id]
    ko = PG.kickoff_frame(part)  # each team receiving first: rows 0..k-1, then k..2k-1
    sl = Slate.build(teams + teams, mt, mc, no_target=no_target)
    yq, _ = E.simulate(su.tb, ko, a.n // 2, seed=11, points=True, players=sl)
    k = len(part)
    for j, gid in enumerate(part.game_id):
        res = np.concatenate([sl.result[j], sl.result[k + j]])  # (n, 2, P, stats)
        yy = np.concatenate([yq[j], yq[k + j]])
        for side, t in ((0, home.home_team[gid]), (1, home.away_team[gid])):
            q = starters.get((gid, t))
            if q is not None:
                qrows.append({"game_id": gid, "player_id": q, "mean_pass_yds": yy[:, side].mean(),
                              **{f"p_pass_{L}": float(np.mean(yy[:, side] >= L)) for L in PG.LINES}})
        for side in (0, 1):
            d = teams[j][side]
            for p, pid in enumerate(d.player_id):
                if str(pid).startswith("stand-in:"):
                    continue
                x = res[:, side, p]
                if x[:, STATS.index("targets")].mean() < 0.5 and x[:, STATS.index("carries")].mean() < 0.5:
                    continue
                r = {"game_id": gid, "week": int(gid[5:7]), "player_id": pid, "pos": d.pos[p], "team": d.team[p],
                     "short": bool(short.get((gid, d.team[p]), False)) if a.lists else False,
                     "mean_targets": x[:, 0].mean(), "mean_rec": x[:, 1].mean(), "mean_rec_yds": x[:, 2].mean(),
                     "mean_carries": x[:, 4].mean(), "mean_rush_yds": x[:, 5].mean()}
                for stat, ls in LINES.items():
                    v = x[:, STATS.index(stat)]
                    for L in ls:
                        r[f"p_{stat}_{L}"] = float(np.mean(v >= L))
                o = act.loc[(gid, pid)] if (gid, pid) in act.index else None
                for stat in ("targets", "receptions", "rec_yds", "carries", "rush_yds"):
                    r[f"act_{stat}"] = float(o[stat]) if o is not None else 0.0
                rows.append(r)
    print(f"{min(i + CH, len(an))}/{len(an)} games {time.time() - t0:.0f} s", flush=True)
R = pd.DataFrame(rows)

# baseline: the player's own last 8 games this season and last (games he had a target or carry), >= 3 of them
hist = PD.player_games(plays[plays.season.between(S - 1, S)]).sort_values(["player_id", "season", "week"])
for stat, ls in LINES.items():
    for L in ls:
        R[f"b_{stat}_{L}"] = np.nan
key = {(g, p): i for i, (g, p) in enumerate(zip(R.game_id, R.player_id))}
for pid, h in hist.groupby("player_id"):
    h = h.reset_index(drop=True)
    for i in range(len(h)):
        g = h.game_id[i]
        if h.season[i] != S or (g, pid) not in key or i < 3:
            continue
        past = h.iloc[max(0, i - 8):i]
        for stat, ls in LINES.items():
            v = past[stat].to_numpy()
            for L in ls:
                R.loc[key[(g, pid)], f"b_{stat}_{L}"] = (np.sum(v >= L) + 0.5) / (len(v) + 1)  # shrunk a little off 0/1
OUT.mkdir(parents=True, exist_ok=True)
R.to_parquet(OUT / f"bt_{S}{a.label}.parquet")
pas = pd.read_csv("data/nflverse/passing.csv"); pas = pas[(pas.season == S) & (pas.season_type == "REG")]
Q = pd.DataFrame(qrows).merge(pas[["game_id", "player_id", "passing_yards"]].rename(columns={"passing_yards": "act_pass_yds"}),
                              on=["game_id", "player_id"], how="left")
Q.to_parquet(OUT / f"qb_{S}{a.label}.parquet")
print(f"{len(R)} player-games, done {time.time() - t0:.0f} s")
