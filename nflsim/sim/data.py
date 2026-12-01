"""Play-by-play for the game simulator: nflverse pbp with the situation columns the state machine needs.

data/nflverse/pbp_sim/pbp_<season>.parquet     regular-season plays, columns in COLS (when the season has them).
data/nflverse/pbp_player/pbp_<season>.parquet  the same plays' players: who threw, caught, ran and scored, air yards
                                               and yards after the catch (PLAYER_COLS; join on game_id, play_id).
Kept apart from data/nflverse/pbp/ (the compact files the stage-1 in-game model reads). The player columns have files
of their own so that adding them doesn't touch pbp_sim, whose file times key the simulator's set-up cache.
"""

from __future__ import annotations

import io
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from ..data import Dataset
from ..live.data import PBP_URL
from ..nflverse import FRANCHISE, nflverse_dir

COLS = ["game_id", "play_id", "season", "week", "season_type", "time_of_day", "posteam", "defteam", "home_team",
        "away_team", "qtr", "game_half", "game_seconds_remaining", "half_seconds_remaining", "down", "ydstogo",
        "yardline_100", "play_type", "pass_attempt", "rush_attempt", "qb_dropback", "sack", "complete_pass",
        "incomplete_pass", "interception", "fumble_lost", "yards_gained", "passing_yards", "passer_player_id",
        "touchdown", "td_team", "safety", "field_goal_result", "kick_distance", "extra_point_result",
        "two_point_attempt", "two_point_conv_result", "kickoff_attempt", "punt_attempt", "qb_kneel", "qb_spike",
        "penalty", "timeout", "posteam_timeouts_remaining", "defteam_timeouts_remaining", "total_home_score",
        "total_away_score", "drive", "out_of_bounds"]


PLAYER_COLS = ["game_id", "play_id", "season", "week", "season_type", "posteam", "defteam", "play_type",
               "pass_attempt", "rush_attempt", "qb_dropback", "qb_scramble", "sack", "complete_pass", "interception",
               "two_point_attempt", "penalty", "yards_gained", "passing_yards", "receiving_yards", "rushing_yards",
               "air_yards", "yards_after_catch", "pass_length", "pass_location", "run_location", "run_gap",
               "passer_player_id", "passer_player_name", "receiver_player_id", "receiver_player_name",
               "rusher_player_id", "rusher_player_name", "lateral_receiver_player_id", "lateral_receiving_yards",
               "lateral_rusher_player_id", "lateral_rushing_yards", "touchdown", "pass_touchdown", "rush_touchdown",
               "td_player_id", "td_player_name", "td_team", "fumble_lost", "fumbled_1_player_id"]


def sim_pbp_dir(ds: Dataset) -> Path:
    return nflverse_dir(ds) / "pbp_sim"


def player_pbp_dir(ds: Dataset) -> Path:
    return nflverse_dir(ds) / "pbp_player"


def fetch(ds: Dataset, seasons, log=print, sim: bool = True, players: bool = True) -> None:
    """Download each season's nflverse pbp once and write the simulator's columns (`sim`) and the players' (`players`)."""
    outs = [(sim_pbp_dir(ds), COLS, "pbp_sim")] * sim + [(player_pbp_dir(ds), PLAYER_COLS, "pbp_player")] * players
    for d, _, _ in outs:
        d.mkdir(parents=True, exist_ok=True)

    def one(season):
        req = urllib.request.Request(PBP_URL.format(season=season), headers={"User-Agent": "nflsim"})
        with urllib.request.urlopen(req, timeout=600) as r:
            raw = io.BytesIO(r.read())
        have = set(pq.read_schema(raw).names)
        done = []
        for d, cols, name in outs:
            p = pd.read_parquet(raw, columns=[c for c in cols if c in have])
            p = p[p.season_type == "REG"]
            p.to_parquet(d / f"pbp_{season}.parquet", index=False)
            done.append((name, len(p), sorted(set(cols) - have)))
        return season, done

    with ThreadPoolExecutor(4) as pool:
        for season, done in pool.map(one, seasons):
            for name, n, missing in done:
                log(f"{name} {season}: {n:,} plays" + (f" (missing {missing})" if missing else ""))


def load(ds: Dataset, seasons) -> pd.DataFrame:
    p = pd.concat([pd.read_parquet(sim_pbp_dir(ds) / f"pbp_{s}.parquet") for s in seasons], ignore_index=True)
    for c in ("posteam", "defteam", "home_team", "away_team", "td_team"):
        p[c] = p[c].replace(FRANCHISE)
    return p.sort_values(["game_id", "play_id"]).reset_index(drop=True)
