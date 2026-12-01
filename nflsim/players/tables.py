"""Who gets the ball: each player's share of his team's targets and carries before a game, how the situation shifts
it by position, and each receiver's profile of what his targets become. Fit from players.data (docs/player-model.md).

The simulator keeps deciding what a play is (the team tables: pass or run, complete or not, the gain); this decides
whom it went to. On a pass with outcome o (incomplete, or a completion for a gain in GAIN_EDGES' bin b), the target
is player j of the offense's active players with chance

    p_j * m[pos_j, situation] * profile_j(o)   (normalized over the active players)

where p_j is his pregame target share (`pregame`), m the position's multiplier in that situation (`fit_situations`)
and profile_j(o) his chance of that outcome on a target (`pregame`'s profile columns). A run's carrier: carry share
times the position's multiplier (the gain stays the team's: yards per carry barely repeats). The receivers' yards then
add up to the passer's, and the team tables and the QB calibration are untouched.

Pregame estimates use only earlier games: each player's targets over his team's targets in the games he was active
(snaps > 0, data/nflverse/snaps.csv), weighted by HALF_LIFE (games) with OFFSEASON extra decay between seasons, plus
K pseudo team-targets at his position's prior share. Profiles the same way with PROFILE_K pseudo-targets at the
position's outcome mix.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data import Dataset
from ..nflverse import FRANCHISE, nflverse_dir

GAIN_EDGES = (-99, 1, 5, 10, 15, 20, 30, 40)  # completion gain bins: <1, 1-4, 5-9, 10-14, 15-19, 20-29, 30-39, 40+
OUTCOMES = ["incomplete"] + [f"gain {a}+" if b is None else f"gain {a}..{b - 1}"
                             for a, b in zip(GAIN_EDGES, GAIN_EDGES[1:] + (None,))]
POS = ("WR", "TE", "RB", "QB")  # FBs count as RBs; anyone else (an OL tackle eligible) as "OTH"
SITUATIONS = ("goal to go", "red zone", "3rd/4th long", "3rd/4th short", "two-minute", "base")
# leaving a game, and the game-to-game spread of a player's role (experiments/player_model/exits.py: snap counts
# 2016-2025, regulars on 50%+ of the snaps): per game, the chance he leaves (or is used much less) from a uniformly
# random time on, and the sd of log(his share that game / his usual share). QBs have the engine's own exit hazard.
EXIT_PER_GAME = {"WR": 0.134, "TE": 0.115, "RB": 0.119}
ROLE_SD = {"WR": 0.179, "TE": 0.202, "RB": 0.205}


@dataclass
class Params:
    # chosen on 2020-2024 (experiments/player_model/eval_shares.py grid; the optimum is flat around these)
    half_life: float = 4.0  # games
    offseason: float = 0.5  # extra weight factor on last season's games
    k_target: float = 10.0  # pseudo team-targets at the position's prior share
    k_carry: float = 8.0
    half_life_profile: float = float("inf")  # a profile keeps all his targets (offseason decay aside)
    k_profile: float = 160.0  # pseudo targets at the position's outcome mix (eval_profile.py)


def position(ds: Dataset) -> pd.Series:
    """gsis_id -> WR / TE / RB / QB / OTH."""
    p = pd.read_csv(nflverse_dir(ds) / "players.csv", usecols=["gsis_id", "position", "position_group"])
    g = p.position_group.where(p.position_group.isin(POS), "OTH").where(p.position != "FB", "RB")
    return pd.Series(g.values, index=p.gsis_id)


def active(ds: Dataset, seasons) -> pd.DataFrame:
    """Every player with an offensive snap in a regular-season game: game_id, team, player_id (gsis), pos."""
    s = pd.read_csv(nflverse_dir(ds) / "snaps.csv", usecols=["game_id", "season", "game_type", "team", "pfr_player_id",
                                                             "offense_snaps"])
    s = s[(s.game_type == "REG") & s.season.isin(list(seasons)) & (s.offense_snaps > 0)]
    ids = pd.read_csv(nflverse_dir(ds) / "players.csv", usecols=["gsis_id", "pfr_id"]).dropna().drop_duplicates("pfr_id")
    s = s.merge(ids, left_on="pfr_player_id", right_on="pfr_id")
    pos = position(ds)
    out = pd.DataFrame({"game_id": s.game_id.values, "team": s.team.replace(FRANCHISE).values,
                        "player_id": s.gsis_id.values})
    out["pos"] = out.player_id.map(pos).fillna("OTH")
    return out.drop_duplicates(["game_id", "player_id"])


def carry_plays(plays: pd.DataFrame) -> pd.Series:
    """The runs that count toward carry shares: designed runs (kneels are the QB's in the engine), and scrambles too
    unless the simulator has them as a dropback outcome (sim.tables.SCRAMBLES), when the engine gives them to the QB."""
    from ..sim import tables as T

    m = (plays.rush_attempt == 1) & plays.rusher_player_id.notna() & (plays.play_type == "run")
    if T.SCRAMBLES:
        m &= plays.qb_dropback != 1
    return m


def situation(p: pd.DataFrame) -> np.ndarray:
    """Each play's situation (SITUATIONS), first match wins."""
    yl, down, togo = p.yardline_100.values, p.down.values, p.ydstogo.values
    late = (p.half_seconds_remaining.values <= 120)
    conds = [(togo >= yl) & (yl <= 10), yl <= 20, (down >= 3) & (togo >= 7), (down >= 3) & (togo <= 2), late]
    return np.select(conds, list(range(len(conds))), default=len(conds))


def outcome(p: pd.DataFrame) -> np.ndarray:
    """A target's outcome code into OUTCOMES: 0 incomplete (interceptions too), else 1 + the gain's bin."""
    gain = p.yards_gained.fillna(0).values
    b = np.searchsorted(np.array(GAIN_EDGES[1:]), gain, side="right")
    return np.where(p.complete_pass.values == 1, 1 + b, 0)


def _ewm(df: pd.DataFrame, cols: list[str], half_life: float, offseason: float) -> pd.DataFrame:
    """Per player, decayed sums of `cols` over his EARLIER games (rows sorted by player, season, week)."""
    a = 0.5 ** (1.0 / half_life)
    vals = df[cols].to_numpy(float)
    out = np.zeros_like(vals)
    pid, season = df.player_id.to_numpy(), df.season.to_numpy()
    acc = np.zeros(len(cols))
    for i in range(len(df)):
        if i == 0 or pid[i] != pid[i - 1]:
            acc[:] = 0.0
        elif season[i] != season[i - 1]:
            acc *= offseason
        out[i] = acc
        acc = acc * a + vals[i]
    return pd.DataFrame(out, columns=cols, index=df.index)


def frame(ds: Dataset, seasons, plays: pd.DataFrame) -> pd.DataFrame:
    """One row per active player and game: his targets, carries and target outcomes, his team's totals."""
    act = active(ds, seasons)
    g = plays[["game_id", "season", "week"]].drop_duplicates("game_id")
    act = act.merge(g, on="game_id")
    tgt = plays[(plays.pass_attempt == 1) & (plays.sack != 1) & plays.receiver_player_id.notna()]
    run = plays[carry_plays(plays)]
    oc = pd.get_dummies(pd.Categorical(outcome(tgt), categories=range(len(OUTCOMES)))).astype(float)
    oc.columns = [f"o{i}" for i in range(len(OUTCOMES))]
    oc.index = tgt.index
    per_t = pd.concat([tgt[["game_id", "receiver_player_id"]].rename(columns={"receiver_player_id": "player_id"}),
                       oc.assign(targets=1.0, air=tgt.air_yards.fillna(0).clip(-10, 60))], axis=1).groupby(
        ["game_id", "player_id"]).sum()
    per_c = run.groupby(["game_id", "rusher_player_id"]).size().rename("carries")
    per_c.index = per_c.index.set_names(["game_id", "player_id"])
    team_t = tgt.groupby(["game_id", "posteam"]).size().rename("team_targets")
    team_c = run.groupby(["game_id", "posteam"]).size().rename("team_carries")
    team_t.index = team_t.index.set_names(["game_id", "team"])
    team_c.index = team_c.index.set_names(["game_id", "team"])
    f = act.join(per_t, on=["game_id", "player_id"]).join(per_c, on=["game_id", "player_id"])
    f = f.join(team_t, on=["game_id", "team"]).join(team_c, on=["game_id", "team"])
    cols = ["targets", "carries", "air"] + list(oc.columns)
    f[cols] = f[cols].fillna(0.0)
    return f.dropna(subset=["team_targets"]).sort_values(["player_id", "season", "week"]).reset_index(drop=True)


def priors(f: pd.DataFrame) -> dict:
    """Per position: the average active player's target and carry share, and the outcome mix of its targets."""
    by = f.groupby("pos")
    games = f.groupby(["game_id", "team"]).ngroups
    out = {}
    for pos, x in by:
        n = len(x) / games  # active players of the position per team-game
        t = x.targets.sum() / max(x.team_targets.sum() / max(n, 1e-9), 1e-9) / max(n, 1e-9)
        c = x.carries.sum() / max(x.team_carries.sum() / max(n, 1e-9), 1e-9) / max(n, 1e-9)
        o = x[[f"o{i}" for i in range(len(OUTCOMES))]].sum().to_numpy() + 1.0
        out[pos] = {"target": t, "carry": c, "profile": o / o.sum()}
    return out


def pregame(f: pd.DataFrame, pri: dict, prm: Params = Params()) -> pd.DataFrame:
    """Each active player's pregame target share, carry share and target profile, from his earlier games only."""
    f = f.copy()
    f["w_t"] = f.team_targets  # opportunities of the games he was active in
    f["w_c"] = f.team_carries
    s = _ewm(f, ["targets", "w_t", "carries", "w_c"], prm.half_life, prm.offseason)
    pt = f.pos.map({k: v["target"] for k, v in pri.items()}).fillna(0.01)
    pc = f.pos.map({k: v["carry"] for k, v in pri.items()}).fillna(0.005)
    f["p_target"] = (s.targets + prm.k_target * pt) / (s.w_t + prm.k_target)
    f["p_carry"] = (s.carries + prm.k_carry * pc) / (s.w_c + prm.k_carry)
    ocols = [f"o{i}" for i in range(len(OUTCOMES))]
    prof = _ewm(f, ocols, prm.half_life_profile, prm.offseason).to_numpy()
    mix = np.stack(f.pos.map({k: v["profile"] for k, v in pri.items()}).apply(
        lambda v: v if isinstance(v, np.ndarray) else np.full(len(OUTCOMES), 1 / len(OUTCOMES))).to_numpy())
    prof = prof + prm.k_profile * mix
    prof /= prof.sum(1, keepdims=True)
    for i, c in enumerate(ocols):
        f[f"prof{i}"] = prof[:, i]
    return f


def fit_no_target(plays: pd.DataFrame) -> tuple[float, float]:
    """The chance an incompletion / an interception has no intended receiver (throwaways, batted balls): not a target
    in the box score. 2024-2025: 12.5-12.9% of incompletions, 1-3% of interceptions."""
    t = plays[(plays.pass_attempt == 1) & (plays.sack != 1) & (plays.play_type == "pass")]
    if "qb_scramble" in t:
        t = t[t.qb_scramble != 1]
    none = t.receiver_player_id.isna()
    inc = (t.complete_pass != 1) & (t.interception != 1)
    it = t.interception == 1
    return float(none[inc].mean()), float(none[it].mean()) if it.any() else 0.0


def fit_situations(plays: pd.DataFrame, pre: pd.DataFrame, k: float = 50.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(target, carry) multipliers per position x situation: actual over expected from the pregame shares alone, each
    with `k` pseudo-plays at 1 (a rare position-situation, e.g. a punter's fake, stays near 1)."""
    out = []
    for kind, mask, who, share in (("target", (plays.pass_attempt == 1) & (plays.sack != 1) & plays.receiver_player_id.notna(),
                                    "receiver_player_id", "p_target"),
                                   ("carry", carry_plays(plays),
                                    "rusher_player_id", "p_carry")):
        x = plays[mask]
        x = x.assign(sit=situation(x))
        # expected share of each position on each play: the active players' shares, normalized
        sh = pre[["game_id", "team", "player_id", "pos", share]]
        tot = sh.groupby(["game_id", "team"])[share].transform("sum")
        sh = sh.assign(q=sh[share] / tot)
        exp_pos = sh.groupby(["game_id", "team", "pos"]).q.sum().unstack(fill_value=0.0)
        e = exp_pos.reindex(pd.MultiIndex.from_arrays([x.game_id, x.posteam])).fillna(0.0)
        e.index = x.index
        a = pd.get_dummies(x[who].map(pre.drop_duplicates("player_id").set_index("player_id").pos).fillna("OTH"))
        a = a.reindex(columns=e.columns, fill_value=0).astype(float)
        m = (a.groupby(x.sit).sum() + k) / (e.groupby(x.sit).sum() + k)
        m.index = [SITUATIONS[i] for i in m.index]
        out.append(m)
    return out[0], out[1]
