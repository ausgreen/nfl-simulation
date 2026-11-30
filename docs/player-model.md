# Player model

Goal: player-by-player outcomes from the same simulated snaps, so every player market (receiving yards, receptions,
rushing yards, touchdown scorers, passing touchdowns, completions) comes from one consistent simulation: the receivers'
yards add up to the QB's, the touchdowns to the team's points, and game script moves them all together. Branch
`player-model` (from master, 2026-11-29).

Kalshi's open NFL player series on 2026-11-29: receiving yards (`KXNFLRECYDS`, 590 markets), receptions
(`KXNFLREC`, 332), first touchdown (`KXNFLFIRSTTD`, 53), passing touchdowns (`KXNFLPASSTDS`, 30), completions
(`KXNFLPASSCOMP`, 24). Rushing yards and anytime touchdown weren't found under `KXNFLRUSHYDS` / `KXNFLANYTD`.

## Plan

1. Data: players on every play (done, below).
2. Tables: each player's share of targets and carries by situation (down, distance, field position, red zone,
   score), his depth profile (air yards per target, catch rate, yards after the catch) and a small, shrunk
   efficiency term; fit on 5 seasons, validated on a held-out one, as `sim/tables.py`.
3. Engine: an optional player layer in `sim/engine.py`. A pass picks a target and draws the catch and gain from his
   profile; a run picks a carrier, the gain staying the team's. Off, the simulator runs exactly as now. Player effects
   are relative to the team (team ratings and the QB calibration already say how good an offense is), so team totals
   and QB yards stay calibrated; the QB yards anchor (`calibrate`, `mult`) is re-checked.
4. Backtest: calibration of each player's yards and receptions over 2025, then against Kalshi's prices.
5. Live app: receiving yards on the game, Model vs Kalshi and paper-trading pages; then receptions and first TD.

## Step 1: data (2026-11-29)

`nflsim sim fetch` now writes `data/nflverse/pbp_player/pbp_<season>.parquet` (`sim.data.PLAYER_COLS`: passer,
receiver, rusher, touchdown scorer, air yards, yards after the catch, laterals) next to `pbp_sim`, from the same
download; separate files, so `pbp_sim`'s file times (the simulator's set-up cache key) don't change. Backfilled
2012-2026 (8.7 MB). `players/data.py`: `plays`, `player_games`, `team_games`.

Checked against nflverse's player stats (`player_week.csv`), regular seasons 2016-2026: targets match exactly in
99.99% of 43,460 player-games, receptions 99.99%, receiving yards 99.67% (totals within 0.07%: laterals), carries
99.97%. The receivers' yards equal the passers' in 99.5% of 5,626 team-games (the rest within 20 yards).

## What repeats (odd vs even weeks of a season, 2016-2025)

Correlation between a player's two halves of a season (WRs with 30+ targets in each, TEs 25+, RBs 15+ targets or 50+
carries):

| | WR | TE | RB |
|---|---|---|---|
| share of the team's targets | 0.75 | 0.78 | 0.72 |
| share of the team's carries | | | 0.94 |
| air yards per target | 0.70 | 0.54 | |
| catch rate | 0.41 | 0.25 | 0.03 |
| yards per catch | 0.41 | 0.28 | 0.17 |
| yards after the catch per catch | 0.41 | 0.41 | |
| yards per target | 0.17 | 0.19 | 0.13 |
| yards per carry | | | 0.27 |

Volume (shares) and depth (air yards per target) are stable; overall efficiency (yards per target, per carry) is
mostly noise over half a season. So: estimate shares carefully, give each receiver his depth profile (it sets the
spread of his outcomes, which Kalshi's 10+ to 150+ ladders price), and shrink efficiency hard toward the role's
average. Runs keep the team's gain table, with at most a small per-runner shift.
