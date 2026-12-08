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

## Step 4: backtest (2026-11-29)

`experiments/player_model/backtest.py SEASON` simulates every game of a season from kickoff with the player layer
(2,000 per game; games anchored as the season backtest does, from `an_<SEASON>_cur.parquet`; shares, situations and
profiles from earlier games only; ~1 min a season); `score.py SEASON` scores it. Baseline: the player's own last 8
games (this season and last, 3+ needed), the fraction that reached the line.

| | 2025 | 2024 |
|---|---|---|
| player-games | 6,228 | 6,254 |
| Brier vs baseline, receiving-yards lines 10-150 | 7-9% better at every line | 15% better on average |
| receptions lines 1-10 | 1-11% better | |
| rushing-yards lines 10-125 | 2-8% better | |

Calibration, all lines pooled (predicted -> actual), 2025:

| | 0.15 | 0.35 | 0.55 | 0.75 | 0.85 | 0.95 |
|---|---|---|---|---|---|---|
| receiving yards | 0.14 | 0.34 | 0.51 | 0.72 | 0.83 | 0.93 |
| receptions | 0.16 | 0.34 | 0.49 | 0.68 | 0.79 | 0.93 |
| rushing yards | 0.17 | 0.34 | 0.52 | 0.67 | 0.78 | 0.93 |

2024 is the same within 0.01-0.02.

What's left, by size:

1. **Overconfidence at the top: players who leave the game.** Of the 1,992 player-games given a 90%+ chance of a
   catch in 2025, 6.5% had none (model: 3.7%); half of those misses were players on under 40% of the snaps (hurt
   early, or a smaller role than usual), who are 10% of the confident ones. Without them: 3.7% vs 3.4%. The engine
   needs an exit hazard for skill players, as it has for QBs (general, not a rule for some situations).
2. **Team pass volume is high:** 32.5 simulated targets a team-game vs 30.5 real in 2025 (31.3 in 2024), receiving
   yards 233 vs 225 (236 vs 231). That's the team model (the call table is fit on the 5 seasons before, and passing
   fell), not the player layer: shares are calibrated given the volume.
3. **QB rushing yards are low:** 12.7 vs 14.4 a game (2024: 13.3 vs 16.1), carries a little high (3.7 vs 3.3). A QB's
   runs get the team's run gains, but scrambles gain more; `tables.SCRAMBLES` (scrambles as a dropback outcome with
   their own gains) is the general fix to re-test with the player layer on.

Not graded against Kalshi yet: the history log only has the passing-yards and score markets. Recording Kalshi's
receiving-yards and receptions prices (`KXNFLRECYDS`, `KXNFLREC`) has to start before that can happen.

## Players leaving the game (2026-11-29)

`tables.EXIT_PER_GAME`, `tables.ROLE_SD`, used by `Slate` (on by default; `Slate.build(..., exits=False)` turns them
off). From snap counts 2016-2025 (`experiments/player_model/exits.py`): for regulars (50%+ of the snaps in earlier
games), r = his share of the snaps in a game over his usual share, fit as a mixture: a full game (log r ~ Normal(0,
s)) or leaving at a uniform time (r = U × that). Per game:

| | leaves (or is used much less from some point on) | role spread s |
|---|---|---|
| WR | 13.4% | 0.18 |
| TE | 11.5% | 0.20 |
| RB | 11.9% | 0.21 |

In each simulated game every WR, TE and RB gets a role multiplier (lognormal, mean 1) on his target and carry
weights and, with that chance, a time he leaves (uniform over the game); after it his weight is 0, so the others get
his targets and carries and the team's volume doesn't change. From a game under way with c seconds left, the chance is
h c/3600 / (1 - h + h c/3600), over the time left; a player marked `out` (already left) gets no weight at all.

Backtest, before -> after (pooled lines; baseline in brackets):

| | 2025 Brier | 2025 log loss | 2024 Brier | 2024 log loss |
|---|---|---|---|---|
| receiving yards | 0.0808 -> 0.0808 (0.0905) | 0.2564 -> 0.2560 | 0.0823 -> 0.0824 (0.0913) | 0.2600 -> 0.2603 |
| receptions | 0.0806 -> 0.0804 (0.0882) | 0.2585 -> 0.2559 | 0.0846 -> 0.0844 (0.0910) | 0.2742 -> 0.2708 |
| rushing yards | 0.0412 -> 0.0409 (0.0465) | 0.1336 -> 0.1322 | 0.0429 -> 0.0425 (0.0483) | 0.1397 -> 0.1374 |

Calibration at the top, 2025 (predicted -> actual, before / after): receptions 0.75 -> 0.68 / 0.71, 0.85 -> 0.79 /
0.84; rushing 0.75 -> 0.67 / 0.71, 0.85 -> 0.78 / 0.84; receiving yards 0.75 -> 0.72 / 0.77, 0.85 -> 0.83 / 0.87
(now a little cautious at the top). The middle (0.45 -> 0.41 receiving yards) is still high: the team model's pass
volume (step 4, item 2).

## Pass volume: throwaways, not the team model (2026-11-29)

Step 4's 4-7% extra targets were mostly the player layer's: every simulated incompletion and interception got a
receiver, but 11-13% of real incompletions (throwaways, batted balls) and ~2% of interceptions have none, so they
aren't targets. Real teams threw 32.6 passes a game in 2024 and 31.9 in 2025; the simulator throws ~32.5, so the team
model's pass volume is right in 2024 and ~2% high in 2025. `tables.fit_no_target` (fit on the 5 seasons before:
11.0-11.4% of incompletions, 1.9-2.0% of interceptions) and `Slate(no_target=...)` drop those targets; yards don't
change.

Two more fixes found on the way:

- A player who leaves hands his weight to the rest of his position group (another RB, WR or TE; to the team only if
  none is left). Spread over the whole team, an RB's exit gave the QB his carries: QB carries went 3.7 -> 4.0 a game.
- Carry shares are fit on runs only: the engine gives kneels to the QB directly, and counting them in his share as
  well put QB carries 12% high.

Per team-game, simulated / actual:

| | targets | carries | QB carries | receiving yards |
|---|---|---|---|---|
| 2025, before | 32.5 / 30.3 | 27.1 / 26.8 | 3.68 / 3.29 | 232.9 / 223.2 |
| 2025, after | 31.3 / 30.3 | 27.1 / 26.8 | 3.42 / 3.32 | 233.0 / 223.3 |
| 2024, after | 31.3 / 31.1 | 27.3 / 26.9 | 3.56 / 3.50 | 236.6 / 231.5 |

The receiving yards left over come from the QB model: v3's expected passing yards for the starters ran high in both
seasons (2024: 229.7 vs 225.3 actual; 2025: 226.0 vs 218.5), and the simulator is anchored to them. That's v3's to fix
(or a sign of 2025's passing decline), not the player layer's. QB rushing yards are still low (2025: 11.5 vs 14.6 a
game with the carries right): his runs get the team's run gains, and scrambles gain more (`tables.SCRAMBLES`).

## Scrambles as a dropback outcome (`tables.SCRAMBLES`), with the player layer (2026-11-29)

`backtest.py SEASON --scrambles` (tables refit, games anchored again) vs `--anchor` (same anchoring, switch off);
`compare.py SEASON _base _scr`. With it on, carry shares leave scrambles out (`tables.carry_plays`): the engine gives
every scramble to the QB.

| | 2025 off / on (actual) | 2024 off / on (actual) |
|---|---|---|
| QB rushing yards a game | 11.9 / 15.7 (15.5) | 12.7 / 14.9 (17.3) |
| QB carries a game | 3.57 / 3.44 (3.46) | 3.70 / 3.41 (3.64) |
| QB rushing lines, Brier | 0.0687 -> 0.0678 (on better in 76% of game resamples) | 0.0754 -> 0.0745 (80%) |
| other players' rushing lines | 0.03081 -> 0.03086 (34%) | 0.03142 -> 0.03151 (17%) |
| receiving-yards lines | 0.06864 -> 0.06859 (89%) | 0.06991 -> 0.06990 (57%) |
| receptions lines | 0.07266 -> 0.07307 (0%) | 0.07581 -> 0.07599 (0%) |
| QB passing lines | 0.12195 -> 0.12155 | 0.12790 -> 0.12783 |

It fixes QB rushing, and QB passing lines don't get worse, but receptions get a little worse in every resample of
both seasons: completions rise by 0.3-0.4 a team-game (21.4 vs 20.5 actual in 2025, 21.5 vs 21.2 in 2024), on top of
a count that was already a little high. Left off for now; the next thing to find is why the switch adds completions.

### Why the switch adds completions (2026-11-29)

`experiments/player_model/scr_volume.py` (per team-game, every game of the season, each mode anchored afresh),
`scr_table.py` (the pass-result table's chances over real dropbacks), `scr_ratings.py` (team rating columns).

| per team-game | 2025 off / on / on with off's ratings (real) | 2024 off / on / on with off's ratings (real) |
|---|---|---|
| passes thrown | 32.74 / 33.09 / 32.84 (32.05) | 32.71 / 33.10 / 32.84 (32.74) |
| completions | 21.21 / 21.51 / 21.27 (20.62) | 21.29 / 21.65 / 21.39 (21.38) |
| scrambles | - / 1.77 / 1.76 (2.00) | - / 1.62 / 1.62 (1.95) |
| designed runs + scrambles | 26.26 / 26.03 / 26.22 (26.04) | 26.54 / 26.25 / 26.45 (26.25) |
| snaps | 62.47 / 62.56 / 62.53 (~61.3) | 62.73 / 62.79 / 62.77 (~62.2) |

The completion rate doesn't change (0.65 in every mode); the extra completions are extra throws, and total snaps
barely move. The table is calibrated where it was fit (2020-24 scrambles: 4.69% of dropbacks vs 4.67% real), but
scrambles have risen every year (4.0% of dropbacks in 2019, 5.5% in 2025) while dropbacks fell. Most of the gap is in
the team ratings: with the switch on, a scramble counts as a pass call, so the 2025 teams' mean pass rating moves
from -0.025 to -0.006 (their scrambles look like a lean to pass), while the engine still splits those dropbacks with
the league's scramble rate, so most of them become throws. A team's scrambling is rated nowhere. With the switch off,
the same plays raise the run rating instead (+0.022 vs -0.016).

The fix this points to: a team scramble rating (per-dropback residual, offense + defense, like sack and int) scaling
the scramble outcome in the engine, so a scrambling team's extra dropbacks come out as scrambles. Separately, both
modes throw too much in 2025 (+0.7 a team-game with the switch off) and run about a snap a game too many: the
league's decline in dropbacks and completion rate, which a 5-season table with equal weights lags behind.

### With a team scramble rating (2026-11-29)

`teams.METRICS["scr"]`: scrambles per dropback, offense + defense residuals like sack and int (400 pseudo-plays),
scaling the engine's scramble outcomes (`f_scr`); always 0 with the switch off, so nothing changes then.
`backtest.py SEASON --scrambles --label _scr2`.

| | 2025 base / scr / scr2 (actual) | 2024 base / scr / scr2 (actual) |
|---|---|---|
| receptions per team-game | 21.07 / 21.36 / 21.10 (20.45) | 21.14 / 21.51 / 21.25 (21.22) |
| receptions lines, Brier | 0.07266 / 0.07307 / 0.07279 | 0.07581 / 0.07599 / 0.07591 |
| QB rushing lines, Brier | 0.0687 / 0.0678 / 0.0653 | 0.0755 / 0.0746 / 0.0714 |
| QB rushing yards a game | 11.9 / 15.7 / 17.1 (15.5) | 12.7 / 14.9 / 16.4 (17.3) |
| QB passing lines, Brier | 0.12195 / 0.12155 / 0.12165 | 0.12790 / 0.12783 / 0.12820 |
| team receptions, corr with actual | 0.228 / 0.147 / 0.207 | 0.161 / 0.112 / 0.132 |

scr2 vs base: QB rushing lines better in 98% / 100% of game resamples, all rushing lines in 99% / 98%; receptions
still worse (better in 0% / 1%), though the level is back to base's. What's left is telling teams apart: with the
switch on, the simulated team receptions follow the real ones less (correlation above). Probably (not tested) the pass rating then
measures dropbacks (scrambles included) rather than throws, and a team's dropback lean predicts its throws worse than
its throw lean did.

`scr_volume.py 2025` with the rating: scrambles 2.01 a team-game (real 2.00; 1.77 without it), passes thrown 32.82
(off 32.74, on without the rating 33.09, real 32.05).

### Pass rating on throws only (`teams.PASS_RATING_THROWS`, 2026-11-29)

With the switch on, the pass residual leaves scrambles out: a throw vs a run, against the call table's pass share
times its non-scramble share (`backtest.py SEASON --scrambles --label _scr3`).

| | 2025 base / scr2 / scr3 | 2024 base / scr2 / scr3 |
|---|---|---|
| team receptions, corr with actual | 0.228 / 0.207 / 0.215 | 0.161 / 0.132 / 0.136 |
| receptions lines, Brier (scr3 vs base: better in) | 0.07262 / - / 0.07271 (2%) | 0.07583 / - / 0.07594 (1%) |
| receptions, scr3 vs scr2 | 0.07269 -> 0.07265 (83%) | 0.07589 -> 0.07589 (45%) |
| QB rushing lines, scr3 vs base | 0.06861 -> 0.06532 (98%) | 0.07546 -> 0.07133 (100%) |
| QB passing lines, base / scr3 | 0.12195 / 0.12183 | 0.12790 / 0.12814 |

It wins back a little of the team correlation, not most of it: receptions stay ~0.1% worse than with the switch off
in about every resample, against ~5% better QB rushing lines and ~1% better rushing lines overall. Kept on (it is
the cleaner definition); the rest of the gap is unexplained.

## Step 5: live (2026-12-01, branch `player-live`)

- `players/live.py`: `player_setup(ds, season)` fits what the backtest fits, plus each player's shares and profile
  after his latest game (a "next game" row through `tables.pregame`); ~2 s, cached in
  `data/live/player_setup_<season>.pkl` (keyed by its code and the pbp / snaps / players files).
  `game_players(ps, team, box, out, qb)`: the players active in any of the team's last 3 games and in its latest one
  (since 2026-12-03: a WR/TE/RB who missed it plays the next game only 29-38% of the time, 2017-26, and ESPN's out list
  leaves out injured reserve; Puka Nacua, on IR after week 9, kept 6 targets a game until then), less those ESPN's
  injury report lists as out (their shares: `stand_ins`, below), plus anyone in ESPN's box score (no history: his position's average share), with his
  numbers so far; `chances(slate, ...)`: mean, 10th / 50th / 90th percentile, P(>= line) on a 5-yard / 1-catch grid.
- `espn.add_summary` adds `skill` (receiving and rushing so far) and `inactive` (out); `espn.box` includes them, so a
  late box score re-simulates the game as it does for passing.
- `LiveModel.compute_state` runs the player layer in the same simulated games as the QB yards (its own random
  stream: nothing else changes); the state has `players` and `playerLines`; the summary card a trimmed copy
  (`card_players`: players with 1+ target or carry on average, at Kalshi's lines only; ~8 KB a game), which also
  goes into the history log, so the model's player chances can be graded against Kalshi's later.
- `kalshi.with_players`: kalshi.json (and the local `/api/kalshi`) carry each game's player markets as
  `quotes[event]["players"]`.
- Pages: the game page's **Players** tab (receiving yards / receptions / rushing yards: each player's projection and
  his Kalshi lines with the model's chance and the price; 10+ points above the price highlighted); Model vs Kalshi
  has a **Players** market filter (no likely-range band for players yet: the QB form range doesn't apply).

Not yet: watch-list and paper-trading support for player markets; players who leave the game live (only the
exit hazard; no `out` from the feed); a player traded since his last game shows on his old team until he plays.
Simulation time: ~1.4 s a game state (was ~1.1).

## Stand-ins for the listed-out (2026-12-07)

Before: a listed-out player's share went to the teammates still listed, in proportion to their shares. With Jadarian
Price (35% of SEA's carries) out, Zach Charbonnet got 93% of the backs' carries in the model (24 a game; 15-20 in
his real games), 30 points above Kalshi on every rushing line. In 135 games, 2012-26, where a team's #2 back (20-45%
of its carries) was out and its #1 played, the #1's share went from 56% to 67% (the proportional rule: 81%); backs
new to the rotation took a third of the #2's carries (`data/live/analysis/rb2out/study.py`).

`data/live/analysis/rb2out/replace.py`, every listed-out (Out / Doubtful) regular who'd played the team's previous
game, 2012-26: players with no targets (carries) in the team's last 3 games took 19% [15-22%] of his targets (21%
[18-25%] of his carries) beyond their 3% share in a game with no regular missing (WR 19%, TE 15%, RB 13% of
targets); the teammates at his position took 28% of his targets (10% of his carries) more than in proportion.
`live.stand_ins` does that: `STAND_IN` of his share to a stand-in at his position (simulated, never shown or
priced), `SAME_POS` more to his position's players (to the stand-in if there are none), the rest in proportion.
Only for players active in the team's latest game (otherwise whoever replaced him is already listed). In a game, a
player new to the box score takes the stand-in's share at his position.

`backtest.py --lists` lists players as the live app does before kickoff (active in the previous game, or in the
last 3 and on the report with no status / Questionable, less Out / Doubtful) instead of who actually played;
`--stand-in` adds the stand-ins. 2024 + 2025 (`rb2out/short_compare.py`): on the teams with a listed-out regular
(252 games) Brier better on receiving yards, receptions and rushing yards in 100% of game resamples (0.0745 ->
0.0738, 0.0814 -> 0.0802, 0.0356 -> 0.0350); other teams unchanged. Their backs' carries 7.84 -> 7.62 (actual 7.16;
other teams 7.49 vs 6.85, the lists' usual excess). The rates were measured on seasons that include the test ones.

## Missing receivers in the QB's expectation (2026-12-01)

v3's expected passing yards don't know who's catching. `experiments/player_signal/missing.py`: per team-game
2016-2026 (4,350), the share of the team's targets (carries) in its last 3 games held by players who didn't play
(QBs left out: a QB change is v3's), vs the QB's yards minus v3's expectation (`wf_base`) and the team's points minus
the line's implied points.

| missing share of recent targets | team-games | QB yards vs v3 (se) | points vs line |
|---|---|---|---|
| none | 761 | -1.9 (2.9) | +0.9 |
| 0-5% | 1,188 | +0.1 (2.1) | 0.0 |
| 5-10% | 790 | -3.6 (2.6) | -0.2 |
| 10-20% | 904 | -7.4 (2.4) | +0.5 |
| 20-30% | 455 | -8.6 (3.6) | +0.3 |
| 30%+ | 252 | -11.3 (4.3) | -0.1 |

The lines know (points don't move); v3 doesn't. Per whole share: -36.2 yards for targets (se 11), +14.0 for carries
(se 6.5; a missing back, a few more passes), 2016-25; the same fit on 2016-21 (-40.2, +11.6) cut v3's squared error on
2022-25 in 90% of game resamples (RMSE 73.59 -> 73.43: most of a QB's game is noise).

Through the simulator (`experiments/model_improve/backtest.py SEASON base@miss --wf wf_miss`, the 2016-21 fit, so
out of sample; 2024-25): pregame QB lines 0.12305 -> 0.12300 over all team-games (better in 59% of resamples), and
where it matters: QBs cut 3+ yards 0.12450 -> 0.12386 (71%, 315 team-games), 6+ yards 0.12206 -> 0.12094 (75%, 185);
the few raised 2+ yards (42) 0.11556 -> 0.11599 (37%, noise either way). Pregame spread 0.25129 -> 0.24935 (99%),
total 0.25091 -> 0.25150 (21%); in-game nothing moves.

Live: `players.live.missing_yards` from ESPN's injury report (players listed out who drew targets or carries in the
team's last 3 games); `LiveModel.game_params` adds it to v3's expected yards and anchors the game again when it
changes before kickoff; the game page says so under the QB ("−6 yds expected for missing players: ..."). Only "Out"
counts: doubtful players and the inactives named 90 minutes before kickoff aren't in the report as out (the backtest
knew who played), so live it catches part of the effect.

Tried next (`experiments/player_signal/returning.py`): players back from an absence (sat out the last 3 games, had a
share of the team's targets earlier in the season, play again) don't raise the QB's yards past v3's expectation:
+6.3 yards per whole share of earlier targets (se 36.5), -12.9 per share of carries (se 19.6), 2016-25. Nothing to
add; the missing-player terms stay as they were (-37.0, +14.7 in the same fit).

## Missing offensive linemen (2026-12-01, tried, not used)

`experiments/player_signal/oline.py`: per team-game, 2017-25 (3,878 with a settled line), the usual starting linemen
(60%+ of the snaps in 2+ of the last 3 games) who didn't play, vs how the game missed the simulator's team ratings
(offense + the opponent's defense, from earlier games). Per missing starter (se in brackets; the same sign in both
halves of the seasons for sacks, scrambles, completions and pass lean):

| per dropback / throw / play | change | league rate |
|---|---|---|
| sacks | +0.26 pts (0.10) | 6.5% |
| scrambles | -0.24 pts (0.09) | |
| interceptions | +0.08 pts (0.05); tackles +0.17 (0.09) | |
| completions | -0.43 pts (0.21) | |
| pass lean | -0.50 pts (0.18) | |
| yards per run | -0.03 (0.03) | |
| QB yards vs v3 | -1.0 (1.8) | |
| points vs implied | -0.36 (0.22); tackles -0.73 (0.34) | |

Real but small: one missing starter is about 0.1 more sacks a game. It doesn't reach the QB's yards (v3 and the
line already price whatever there is), and since every game is anchored to v3's yards and the implied points, a
sack-rate shift would come back out as a slightly higher completion gain. Best case too: "didn't play" is known only
afterwards; live, the out list catches only some of them. Not added to the model.

## Missing defenders (2026-12-01, tried, not used)

`experiments/player_signal/defense.py` (needs nflverse's `snap_counts` release, with the defense columns, in
`data/nflverse/snap_counts/`): per team-game, 2017-25 (3,306), the usual starters (60%+ of the defense's snaps in 2+
of the last 3 games) in the secondary (CB, S) and the front (DL, LB) who didn't play, or were listed Out (all of
those didn't play, but they're only 35-38% of the ones who didn't). Against the opposing offense, per missing
starter:

| | secondary, didn't play | front, didn't play | secondary, listed Out |
|---|---|---|---|
| sacks per dropback | -0.17 pts (0.11) | **-0.36 pts (0.13)**, both halves | -0.31 (0.18) |
| completions per throw | +0.30 (0.23) | +0.17 (0.27) | +0.53 (0.38) |
| QB yards vs v3 | **+0.0 (1.9)** | +0.5 (2.2) | +0.2 (3.2) |
| points vs implied | +0.27 (0.24) | +0.25 (0.28) | +0.46 (0.40) |

The directions are the expected ones, but only the front's effect on sacks clears noise (about 0.13 fewer sacks a
game), and nothing reaches the opposing QB's yards: v3 (which has the opponent's recent pass defense) and the lines
already have whatever there is. Not added, for the same reasons as the linemen.

## Missing good defensive backs: quality-weighted (2026-12-02)

`experiments/player_signal/dback_quality.py` (needs `data/nflverse/quality/`: nflverse's `contracts` and
`pfr_advstats` weekly defense releases, gitignored): the same usual starting DBs as `defense.py`, 2019-25 (3,061
team-games), but each missing one weighted by quality, with the count of missing starters as a control (so the
quality term is what a good one adds over an average one):

- pay: the APY of his contract that season as a % of the cap (raw, see the note below);
- coverage: (league - his) yards/target allowed, from earlier games this season and last (shrunk to the league
  with 80 targets), times his targets per game: yards saved per game (-16 to +14 among the missing);
- a 4%+-of-cap DB out (283 games didn't play, 113 listed Out).

| | didn't play | listed Out |
|---|---|---|
| opposing points vs implied, per % of cap | **+0.27 (0.10)**, both halves +0.27 | +0.36 (0.17) |
| per yard/game of coverage saved | +0.13 (0.09) | **+0.36 (0.15)** |
| a 4%+ DB out | +1.3 (0.6) | +1.1 (1.0) |
| opposing QB yards vs v3, per yard/game of coverage | +0.8 (0.7) | +2.1 (1.2), both halves + |
| per % of cap | +0.3 (0.8) | +0.9 (1.4) |
| completions per throw, a 4%+ DB out | +0.7 pts (0.6) | +1.0 pts (1.0) |

Unlike the snap-only counts, quality shows: the opponent scores more than the closing line implied when a well-paid
or good-in-coverage DB sits (a 4%+-of-cap DB: about +1.3 points), so the lines seem to underprice it a little. The QB's
yards lean the expected way (a DB saving 5 yards/game, listed Out: about +10) but within noise. Several cells were
tested; t of 2-2.7 needs the out-of-sample and backtest checks before any of it goes in.

**Note: pay needs a normalization curve.** Raw APY ranks players by when and how they were signed as much as by
how good they are: rookie deals (fixed by draft slot, a good 2nd-year starter is paid ~0.5%), veterans on minimum
deals, and old big contracts for declining players. Normalize by seniority (contract type: drafted / rookie
extension / veteran, years since signing, age) and against stats (coverage, snaps), e.g. pay relative to what
players of the same contract stage are paid, before trusting it as a quality measure.

## Quality-weighted absences, every group, out of sample and backtested (2026-12-02)

`experiments/player_signal/quality.py` repeats `dback_quality.py` for the secondary (DB), linebackers (LB), the
defensive line (DL) and the offensive line (OL), 2019-25, with:

- a normalized pay measure (a veteran deal's APY as a % of the cap in the year it was signed; on a rookie deal, the
  median next deal of players drafted in the same round and group, from deals signed before that season);
- pass-rush pressures per game (DL, LB) beside coverage (DB, LB); no per-player stats exist for the OL;
- an out-of-sample check: fit 2019-22, apply count + quality terms to 2023-25, % of game resamples where the squared
  error beats no adjustment (`data/live/analysis/quality/summary.parquet` has every cell).

What the quality measures are worth (players with 8+ games, 2019-25, rank correlations): pay is stable year to year
(raw 0.72, normalized 0.81), pressures too (0.87), and they agree (DL 0.42 raw / 0.48 normalized; LB 0.31 / 0.35).
Coverage yards per target is noise: 0.13 year to year, ~0.03 with pay. Normalizing pay helps a little against
pressures; it didn't improve any outcome fit.

Results, by group (outcome: the opposing offense's for defenders, the line's own offense for the OL):

- DB: points vs implied rise with the quality of who's out: per % of cap raw +0.24 (0.10), 80% better out of sample
  (didn't play); listed Out, coverage-weighted +0.36 (0.15), 98% better. QB yards: nothing out of sample.
- LB: missing LBs good in coverage go with *fewer* opposing QB yards (t -3.0, -2.3) and fail out of sample (30%,
  2%): noise. Pay and pressures: nothing.
- DL: nothing (pressure-weighted points -1.2 (1.0), sacks nothing; 2-5% better or worse out of sample, small n).
- OL: nothing; the pay-weighted adjustment is worse out of sample on points (0-1%).

Backtest (2024-25, `experiments/model_improve/backtest.py --pts`, on top of the missing receivers `base@miss`): each
team's implied points shifted by the listed-Out DB terms fit on 2019-22 (218 team-games 2023-25, -1.3 to +3.4 points),
re-anchored. Since the shift adds +0.25 points on average and the model's totals already run 1.3 low, a placebo arm
puts the same shifts on random team-games:

| Brier, better in % of resamples | pay-weighted vs base | coverage vs base | placebo vs base | pay vs placebo |
|---|---|---|---|---|
| spread, pregame | 55% | 43% | 20% | 79% |
| spread, in-game | 82% | 93% | 27% | 92% |
| total, pregame | 79% | 73% | 53% | 73% |
| total, in-game | 98% | 55% | 43% | 97% |
| win, in-game | 57% | 98% | 68% | 39% |
| QB lines, pregame | 97% | 83% | 97% | 50% |

The QB-line gain is in the placebo too (a points shift, not the DBs). The spread and total gains aren't: pay-weighted
beats the placebo in 92% (spread, in-game) and 97% (total, in-game). Brier changes are 0.0002-0.001: small, only ~8%
of team-games have a DB starter listed Out. Adopted (2026-12-02): pay-weighted listed-Out DBs as a points shift before anchoring, refit on 2019-25
(-0.04 per DB, +0.256 per % of cap; raw pay, coverage is unstable): `players.live.missing_db_points`, applied in
`LiveModel.game_params` to the opponent's implied points, shown on the game page under the QB who faces them.
It needs `data/nflverse/snap_counts/` and `quality/historical_contracts.parquet`, which `nflverse.fetch` now refreshes
(the worker's daily refresh too); without them there's no shift.

Added after (same script): a tackling stat for LB and DL (tackles not missed per game vs a league-average tackler,
missed rate shrunk with 30 attempts) and yards per run beyond the ratings as an outcome. In sample, the run game
leans the expected way: a missing DL's pay +0.04 yds/carry per % of cap (t 2.1, didn't play), tackling-weighted
LB +0.48 (1.9) and DL listed Out +2.2 (2.2, 55 games); none holds out of sample (48%, 22%/1%, 70%), and none moves
points or QB yards. Listed-Out front starters are rare (2023-25: 120 LB, 55 DL team-games), and edge rushers are
often listed as OLB in the snap counts, which mixes them into the LBs.
