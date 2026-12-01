"""Plays with their players, and each player's game: targets, catches, yards, carries, touchdowns.

`plays(ds, seasons)` joins data/nflverse/pbp_player (sim.data.PLAYER_COLS) to pbp_sim's situation: one row per regular-season
play that counts in the box score (pass or run plays; no penalties that wipe the play out, no two-point tries).
`player_games(plays)` sums them per player and game, the way nflverse's player stats count them:

    targets     passes thrown to the player (completions, incompletions and interceptions; not sacks)
    receptions  completed passes to him; rec_yds his receiving yards (a lateral after the catch is the lateral
                receiver's); air_yds the air yards of his targets, yac his yards after the catch
    carries     his runs, QB scrambles and kneels included; rush_yds his rushing yards
    rec_td / rush_td   touchdowns he scored on a catch / a run (td_player_id; a fumble recovery TD counts as neither)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import Dataset
from ..nflverse import FRANCHISE
from ..sim.data import player_pbp_dir, sim_pbp_dir


SITUATION = ["down", "ydstogo", "yardline_100", "qtr", "half_seconds_remaining", "game_seconds_remaining",
             "total_home_score", "total_away_score", "home_team"]  # from pbp_sim


def plays(ds: Dataset, seasons) -> pd.DataFrame:
    """The plays with their players (pbp_player) and their situation (SITUATION, from pbp_sim)."""
    p = pd.concat([pd.read_parquet(player_pbp_dir(ds) / f"pbp_{s}.parquet") for s in seasons], ignore_index=True)
    sit = pd.concat([pd.read_parquet(sim_pbp_dir(ds) / f"pbp_{s}.parquet", columns=["game_id", "play_id"] + SITUATION)
                     for s in seasons], ignore_index=True)
    p = p.merge(sit, on=["game_id", "play_id"], how="left")
    for c in ("posteam", "defteam", "td_team"):
        p[c] = p[c].replace(FRANCHISE)
    p = p[p.play_type.isin(["pass", "run", "qb_kneel", "qb_spike"]) & (p.two_point_attempt != 1)]
    return p.sort_values(["game_id", "play_id"]).reset_index(drop=True)


def player_games(p: pd.DataFrame) -> pd.DataFrame:
    keys = ["season", "week", "game_id", "posteam"]
    tgt = p[(p.pass_attempt == 1) & (p.sack != 1) & p.receiver_player_id.notna()]
    rec = tgt.assign(target=1, reception=tgt.complete_pass.fillna(0), rec_yds=tgt.receiving_yards.fillna(0),
                     air_yds=tgt.air_yards.fillna(0), yac=tgt.yards_after_catch.fillna(0),
                     rec_td=(tgt.pass_touchdown == 1) & (tgt.td_player_id == tgt.receiver_player_id))
    rec = rec.groupby(keys + ["receiver_player_id"]).agg(
        name=("receiver_player_name", "last"), targets=("target", "sum"), receptions=("reception", "sum"),
        rec_yds=("rec_yds", "sum"), air_yds=("air_yds", "sum"), yac=("yac", "sum"), rec_td=("rec_td", "sum"))
    rec.index = rec.index.set_names("player_id", level=-1)
    run = p[(p.rush_attempt == 1) & p.rusher_player_id.notna()]
    run = run.assign(carry=1, rush_yds=run.rushing_yards.fillna(0),
                     rush_td=(run.rush_touchdown == 1) & (run.td_player_id == run.rusher_player_id))
    run = run.groupby(keys + ["rusher_player_id"]).agg(
        rname=("rusher_player_name", "last"), carries=("carry", "sum"), rush_yds=("rush_yds", "sum"),
        rush_td=("rush_td", "sum"))
    run.index = run.index.set_names("player_id", level=-1)
    out = rec.join(run, how="outer").reset_index()
    out["name"] = out.name.fillna(out.pop("rname"))
    num = ["targets", "receptions", "rec_yds", "air_yds", "yac", "rec_td", "carries", "rush_yds", "rush_td"]
    out[num] = out[num].fillna(0)
    for c in ("targets", "receptions", "rec_td", "carries", "rush_td"):
        out[c] = out[c].astype(int)
    return out.rename(columns={"posteam": "team"})


def team_games(p: pd.DataFrame) -> pd.DataFrame:
    """Per team and game: passing yards (the passers' total) against the receivers' yards, for checking."""
    keys = ["season", "week", "game_id", "posteam"]
    lat = p.lateral_receiving_yards.fillna(0) if "lateral_receiving_yards" in p else 0
    g = p.assign(pass_yds=p.passing_yards.fillna(0), rec_yds=p.receiving_yards.fillna(0) + lat,
                 rec_no_lat=np.where(p.receiver_player_id.notna(), p.receiving_yards.fillna(0), 0))
    return g.groupby(keys)[["pass_yds", "rec_yds", "rec_no_lat"]].sum().reset_index().rename(columns={"posteam": "team"})
