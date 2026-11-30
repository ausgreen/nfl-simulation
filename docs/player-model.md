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

## Step 2: who gets the ball (2026-11-29)

`players/tables.py`. The team tables keep deciding what a play is; this decides whom it went to. On a pass with outcome
o (incomplete, or a completion in one of 8 gain bins), the target is drawn from the offense's active players with
chance proportional to *pregame target share × position-situation multiplier × his chance of outcome o on a target*.
A run's carrier: carry share × multiplier (the gain stays the team's). So the receivers' yards add up to the passer's
and the team tables and the QB calibration don't change.

- **Active players:** an offensive snap in the game (`snaps.csv`, 2013 on); live, the expected actives (inactives are
  known ~90 min before kickoff). The snap count itself isn't used: it isn't known before the game.
- **Pregame shares:** his targets over his team's targets in the games he played, decayed with a 4-game half-life
  (last season's games at half weight), plus 10 pseudo team-targets at his position's average share (carries: 8).
  Chosen on 2020-2024 (`experiments/player_model/eval_shares.py grid`; flat around these).
- **Situations:** goal to go, red zone, 3rd/4th and 7+, 3rd/4th and 2-, the last 2:00 of a half, else; one
  multiplier per position (WR/TE/RB/QB/other), fit on the 5 seasons before, with 50 pseudo-plays at 1 (fake punts
  by punters and safeties otherwise got 100x+).
- **Profiles:** his targets' outcome mix (incomplete, gain bins), all his targets kept, plus 160 pseudo-targets at
  his position's mix (`eval_profile.py`). A prior by position × his air yards per target did only a little better
  (0.0350 vs 0.0332 nats per target on 2020-2024, `eval_adot.py`): left out for now.

Held out on 2025 (mean log chance of the actual player; its geometric mean in brackets):

| | target | carrier |
|---|---|---|
| position averages only | -2.370 (0.094) | -1.541 (0.214) |
| + the player's own share | -2.104 (0.122) | -1.262 (0.283) |
| + situation | -2.101 (0.122) | -1.216 (0.297) |
| + profile, given the play's outcome | -2.062 (0.127) | |

The shares are calibrated: by decile of predicted share on 2025, targets 0.221 predicted / 0.222 actual at the top,
0.134 / 0.136, 0.086 / 0.083, 0.055 / 0.055; carries 0.398 / 0.402, 0.116 / 0.111. Situations matter for carries
(QBs ×3.3 on 3rd and long: scrambles; RBs ×0.56) and little for targets at the position level (RBs ×0.87 on 3rd and
long, TEs ×1.27 at the goal line); a player-level situational share (the 3rd-down back) is a possible later gain.

## Step 3: the engine's player layer (2026-11-29)

`engine.simulate(..., players=slate)` with a `players.slate.Slate` (each team's active players: target and carry
weights per situation, target profiles, the starting QB, and `now_<stat>` for a game under way). Filled in place, like
`trace`: `slate.result` (rows, n, 2, players, STATS: targets, receptions, rec_yds, rec_td, carries, rush_yds,
rush_td) and `slate.first_td` (the first offensive touchdown's team and player, -1 none).

- Assigned: every pass thrown (completion, incompletion, interception; not sacks) to a target, every run to a carrier,
  kneels (and scrambles, when `tables.SCRAMBLES` is on) to the QB. Penalties that wipe out the play and sacks go to
  nobody, as in the box score.
- Its own random stream (`seed + 7919`): with the layer on, every team outcome (QB yards, points, clock) is identical
  draw for draw, so nothing else changes and the QB calibration needs no re-check (the gains are still the team
  tables').
- The receivers' yards equal the starter's in ~91% of simulated games; in the rest a backup threw some too (usually
  more yards for the receivers, now and then fewer: a backup's only completion can lose yards).
- Cost: +28% simulator time (0.50 to 0.64 s for 2 x 4000 games; the stats are collected and added up once at the end:
  `np.add.at` per snap made it +96%).

`experiments/player_model/one_game.py <game_id>`: a past game from kickoff, each player's simulated numbers vs what he
did. 2025_11_KC_DEN: 33-36 targets and 20-25 carries a team; Kelce 5.2 targets (his 2025 share ~16-18%; he had 13
that day), Rice 65 receiving yards (10th-90th percentile 20-117; he had 38).
