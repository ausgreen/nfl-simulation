"""League-wide training data from nflverse: every passer in every game, plus schedules.

The Game Log only tracks rostered QBs, so it cannot say what a defense allowed in
past seasons. These files cover every team, which the model needs.
"""

from __future__ import annotations

import io
import os
import urllib.request
from pathlib import Path

import pandas as pd

from .data import Dataset

STATS_URL = "https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_{season}.csv"
SCHEDULE_URL = "https://github.com/nflverse/nfldata/raw/refs/heads/master/data/games.csv"
# for the missing-DB adjustment (players.live.missing_db_points): snap counts with the defense columns, and contracts
SNAPS_URL = "https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_{season}.parquet"
CONTRACTS_URL = "https://github.com/nflverse/nflverse-data/releases/download/contracts/historical_contracts.parquet"
# weekly injury reports (the player-signal experiments; the live app reads ESPN's game-day list instead)
INJURIES_URL = "https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{season}.parquet"
INJURIES_COLUMNS = ["season", "game_type", "week", "team", "gsis_id", "position", "full_name", "report_status",
                    "practice_status", "report_primary_injury"]
FIRST_SEASON = 2010

PASSING_COLUMNS = ["season", "week", "season_type", "game_id", "player_id", "player_display_name", "position",
                   "team", "opponent_team", "attempts", "completions", "passing_yards", "sacks_suffered"]
SCHEDULE_COLUMNS = ["game_id", "season", "game_type", "week", "gameday", "gametime", "away_team", "home_team",
                    "away_score", "home_score", "location", "away_rest", "home_rest", "spread_line",
                    "total_line", "div_game", "roof", "surface", "temp", "wind", "away_qb_id", "home_qb_id",
                    "away_qb_name", "home_qb_name", "away_coach", "home_coach", "stadium_id", "stadium"]

# Relocated franchises, so a defense's prior seasons follow it to the new city.
FRANCHISE = {"OAK": "LV", "SD": "LAC", "STL": "LA"}


def _download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "nflsim"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def nflverse_dir(ds: Dataset) -> Path:
    return ds.data_dir / "nflverse"


def fetch(ds: Dataset, seasons=None, log=print) -> None:
    """Download passing rows for each season and the schedule; writes data/nflverse/*.csv."""
    out = nflverse_dir(ds)
    out.mkdir(parents=True, exist_ok=True)
    seasons = list(seasons or range(FIRST_SEASON, ds.current_season + 1))
    frames = []
    for season in seasons:
        raw = pd.read_csv(io.BytesIO(_download(STATS_URL.format(season=season))), low_memory=False)
        rows = raw[raw.attempts.fillna(0) >= 1][PASSING_COLUMNS]
        frames.append(rows)
        log(f"{season}: {len(rows)} passing rows")
    passing = pd.concat(frames, ignore_index=True)
    existing = out / "passing.csv"
    if existing.exists():  # keep seasons not refetched
        old = pd.read_csv(existing, dtype={"player_id": str})
        passing = pd.concat([old[~old.season.isin(seasons)], passing], ignore_index=True)
    passing.sort_values(["season", "week", "game_id", "team"]).to_csv(existing, index=False)
    n = fetch_schedules(ds)
    log(f"wrote {existing} ({len(passing)} rows) and schedules.csv ({n} games)")
    try:
        fetch_defense(ds, seasons, log)
    except Exception as e:  # the adjustment is skipped without them; the rest doesn't need them
        log(f"snap counts / contracts not refreshed: {e}")
    try:
        fetch_injuries(ds, seasons, log)
    except Exception as e:
        log(f"injuries not refreshed: {e}")


def _write(path: Path, data: bytes) -> None:
    """Written whole then renamed: worker processes may be reading it."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def fetch_defense(ds: Dataset, seasons, log=print) -> None:
    """Snap counts (with the defense columns) for the latest seasons fetched, and last season's if missing, into
    data/nflverse/snap_counts/; contracts into data/nflverse/quality/ (both gitignored); and those seasons' rows of
    snaps.csv (`update_snaps`)."""
    d = nflverse_dir(ds)
    (d / "snap_counts").mkdir(exist_ok=True)
    (d / "quality").mkdir(exist_ok=True)
    last = max(seasons)
    want = {last} | {s for s in (last - 1,) if not (d / "snap_counts" / f"snap_counts_{s}.parquet").exists()}
    for season in sorted(want):
        try:
            _write(d / "snap_counts" / f"snap_counts_{season}.parquet", _download(SNAPS_URL.format(season=season)))
        except urllib.error.HTTPError as e:  # a season not started yet
            log(f"snap counts {season}: {e}")
    _write(d / "quality" / "historical_contracts.parquet", _download(CONTRACTS_URL))
    n = update_snaps(ds, want)
    log(f"wrote snap counts ({', '.join(map(str, sorted(want)))}), contracts and snaps.csv ({n} rows)")


def fetch_injuries(ds: Dataset, seasons, log=print) -> None:
    """Rewrite injuries.csv's rows for `seasons` (each one nflverse has) from nflverse's weekly injury reports,
    keeping the other seasons."""
    path = nflverse_dir(ds) / "injuries.csv"
    new = []
    for season in sorted(seasons):
        try:
            new.append(pd.read_parquet(io.BytesIO(_download(INJURIES_URL.format(season=season))))[INJURIES_COLUMNS])
        except urllib.error.HTTPError as e:  # a season not started yet
            log(f"injuries {season}: {e}")
    if not new:
        return
    new = pd.concat(new, ignore_index=True)
    old = pd.read_csv(path, low_memory=False) if path.exists() else new.iloc[:0]
    inj = pd.concat([old[~old.season.isin(new.season.unique())], new], ignore_index=True)
    inj["week"] = inj.week.astype(int)
    inj = inj.sort_values("season", kind="stable")[INJURIES_COLUMNS]  # seasons in order, each in nflverse's order
    _write(path, inj.to_csv(index=False).encode())
    log(f"wrote injuries.csv ({len(inj)} rows; {', '.join(map(str, sorted(new.season.unique())))} refreshed)")


SNAPS_COLUMNS = ["game_id", "season", "game_type", "week", "team", "opponent", "player", "pfr_player_id", "position",
                 "offense_snaps", "offense_pct"]


def update_snaps(ds: Dataset, seasons) -> int:
    """Rewrite snaps.csv's rows (players with an offensive snap; the player layer's who-was-active) for `seasons` from
    the downloaded snap counts, keeping the other seasons. Returns its row count."""
    d = nflverse_dir(ds)
    path = d / "snaps.csv"
    new = [pd.read_parquet(f, columns=SNAPS_COLUMNS) for f in
           (d / "snap_counts" / f"snap_counts_{s}.parquet" for s in sorted(seasons)) if f.exists()]
    new = [x[x.offense_snaps.fillna(0) > 0] for x in new]
    if not new:
        return 0
    new = pd.concat(new, ignore_index=True)
    old = pd.read_csv(path, low_memory=False) if path.exists() else new.iloc[:0]
    snaps = pd.concat([old[~old.season.isin(new.season.unique())], new], ignore_index=True)
    snaps["offense_snaps"] = snaps.offense_snaps.astype(int)
    snaps = snaps.sort_values("season", kind="stable")[SNAPS_COLUMNS]  # seasons in order, each in nflverse's order
    _write(path, snaps.to_csv(index=False).encode())
    return len(snaps)


def fetch_schedules(ds: Dataset) -> int:
    """Refresh schedules.csv (kickoffs, listed starters, betting lines, roofs)."""
    sched = pd.read_csv(io.BytesIO(_download(SCHEDULE_URL)), low_memory=False)
    sched = sched[sched.season >= FIRST_SEASON][SCHEDULE_COLUMNS]
    sched.to_csv(nflverse_dir(ds) / "schedules.csv", index=False)
    return len(sched)


def load_passing(ds: Dataset) -> pd.DataFrame:
    return pd.read_csv(nflverse_dir(ds) / "passing.csv", dtype={"player_id": str})


def load_schedules(ds: Dataset) -> pd.DataFrame:
    return pd.read_csv(nflverse_dir(ds) / "schedules.csv", dtype={"away_qb_id": str, "home_qb_id": str})
