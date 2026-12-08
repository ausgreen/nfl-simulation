# Future work

Findings that are real but not built into the models yet, with what was measured and why they wait. For now
improvements stay general (better tables, ratings, calibration) rather than situation-specific rules, which add
inputs and code paths for small gains. Each section has a **Finding**, what was **Tried**, **Why it waits** and the
**Next step**. Backtest numbers and methods for the 2026-11-14 entries are in `docs/model-improvements.md`.

## In-game pass lean (game plans persist)

Tested 2026-10-28, prompted by DAL @ PHI (week 8): Dallas, usually two-thirds pass, ran 179 yards, and Prescott
threw nothing that mattered on the last two drives, finishing 13 yards short of 225.

**Finding.** A team's run/pass mix in a game carries forward. Measured against the league in the same down, distance,
score and clock (2016-25, 5,278 team-games), a team's first-half lean predicts its second-half lean (correlation 0.31;
0.20 after removing the team's season tendency, slope 0.22). Teams stick with a game plan; a run-heavy first half
does not lead to more passing later.

| First half (vs normal) | 1st-half pass rate | 2nd-half pass rate |
|---|---|---|
| Most run-heavy 20% | -12.8 pts | -2.9 pts |
| Middle | +0.3 | +0.2 |
| Most pass-heavy 20% | +12.2 | +2.5 |

**Tried.** The simulator's pass lean (`pass{k}`) is fixed before kickoff; only QB form updates in-game. The update
shifted each team's lean by `S / (W + 13)` (logit), where S sums its pass/run calls so far minus their pregame
expectation (tables + ratings) and W sums the expected variance. Fit on 2021-24 calls, it predicted 2025 calls well
(most run-heavy fifth of second-half situations: -5.3 points predicted, -5.6 actual).

**Backtest** (2025, 272 games, 1,903 states from halftime to 2:00 left, 4,000 simulations each, same seeds with and
without the update; "better in" = share of game resamples):

| | Brier without -> with | Better in |
|---|---|---|
| QB lines, halftime-Q3 | 0.0898 -> 0.0890 | 95% |
| QB lines, Q4 | 0.0562 -> 0.0562 | 52% |
| Win chance, all | 0.0811 -> 0.0813 | 14% |

**Why it waits.** The gain is small and limited to halftime through the 3rd quarter; nothing in the 4th, where the
Dallas line was decided, and win chances got slightly worse (more running reads as less efficient offense in the
simulator, while real teams often run more because it works). Late-game passing is driven by score and clock, which
the simulator already has, and by coaches' habits. Worth revisiting if the simulator gets a general in-game update of
team parameters (not one rule for pass rate), or if a later backtest shows a Q4 effect.

**Where it is.** Branch `in-game-pass-lean` (worktree `../nfl-simulation-pass-lean`): `teams.pass_calls`,
`teams.pass_shift`, `PASS_K`, the hook in `pregame.replay`, a test, and the scripts and log in
`experiments/pass_lean/`. Not wired into the live app.

**Next step.** Re-run the backtest on the current simulator: the 2026-11-14 changes (4th-quarter clock phases, the
logistic play-call model) change the calls this update adjusts, so the 2025 numbers above are from older code.
Play-by-play now runs through week 10, so DAL @ PHI can be replayed too.

## League trends the 5-season tables miss (pace)

Measured 2026-10-28 while looking for why 4th-quarter win chances are overconfident.

**Finding.** Real snaps have come slower every season (no-timeout, normal clock): runs 36.7 s in 2020, 37.0 in 2024,
37.8 in 2025; completions 35.7, 37.1, 37.6. Plays per game fell with them: 128.1 (2020), 123.7 (2024), 121.8 (2025).
The tables weight 2020-24 equally, so from kickoff with neutral teams the 2025 simulator runs 126.6 snaps a game
(runs ~1 s and completions ~1 s faster than real), and about 7% more completions and 13% more punts than real.
It still scores right (46.0 points, real 46.0), and its tables match real completions within 0.1 yd in every zone.
Because the extra snaps make extra passing yards (233 at multiplier 1.0, real starters 218.5), the anchoring shrinks
every completion (multiplier ~0.92-0.94), which is part of why completion and sack rates come out a little off.

**Tried.**
- Weighting the training seasons 1,1,2,3,4 (oldest first): snaps 126.0 -> 125.6 only; it halved the late-season
  anchoring drift in 2025 (weeks 15-18 delta -0.09 -> -0.02, multiplier 1.07 -> 1.03).
- Rating the league's drift on its own, so offense and defense ratings don't both carry it: no effect (summed pace
  ratings within 0.05 s either way), reverted. Team pace ratings already absorb part of the slowdown during a season
  (+0.2 s early, +0.6 s late in 2025).
- Recency-weighted tables (2026-11-14; half-life 2 seasons, `tables.SEASON_HALF_LIFE`), backtested on 2023-24: QB
  lines and totals a little better, win chances before the 4th quarter a little worse, held-out play-call log loss
  worse. Left off; the switch stays in the code.

**Not a simulator problem.** The 2025 late-season drift (weeks 15-18: delta -0.1, multiplier 1.07) is the QB targets
(v3's, or a flat 218.5 in the test) running above what the ratings imply: real starters averaged 203 yards in weeks
15-18 of 2025 against v3's 219, but v3 was close late in 2023 (221 vs 224) and 2024 (221 vs 224), so that is one
season's December, not a bias to fix.

**Update 2026-11-14.** 2026 partly reversed 2025: runs 37.4 s and completions 36.2 s per snap, 123.2 snaps a game,
4th-down go rate 18.3% (2025: 21.6%; 2016: 12.1%). A carried-forward 2025 residual would have overshot 2026. Also
seen: since the 2025 kickoff rule the clock after a score runs to the next snap in 9.9 s (2020-24: 6.4-7.7 s), ~20 s
a game the tables (2021-25) only partly have.

**Update 2026-11-15** (current code, every game anchored as in the backtest, `data/live/analysis/model_improve/pace.py`).
The multiplier note above is out of date: anchored, the QB multiplier now averages 0.94-1.02 by season (2025: 1.00),
so extra snaps no longer shrink completions. Snaps per game, simulated vs real: 2023 125.9 vs 125.6, 2024 125.4 vs
123.7, 2025 124.9 vs 121.8, 2026 125.0 vs 123.2. In 2026 runs and completions take the right time per snap. What is
left is the clock after a score (7.5 s vs 9.6 since the 2025 kickoff rule, ~18 s a game), the jump in accepted
no-play penalties (2026: 10.5 a game, tables 8.9, ~16 s), and runs 0.3 s fast (~17 s). Recency weighting (half-life
2) moves snaps by 0.1-0.2.

**Tried 2026-11-15.** The clock after a score learned only from seasons under the kickoff rule (`tables.KICKOFF_RULE =
2025`): 2026's after-score clock 7.5 s -> 9.4 (real 9.6), snaps 125.0 -> 124.5. 2026 backtest (137 games, weeks 1-9;
the only test season it changes): pregame totals better (0.25135 -> 0.24908, better in 92% of resamples), in-game
spreads worse (0.12450 -> 0.12525, better in 3%), win and QB lines unchanged. Left off (`None`); the switch stays.

**Why it waits.** A pace trend term (each season's league residual, unshrunk, carried into the next) is the general
fix, but 2026's reversal shows a carried residual can overshoot, and it needs a backtest showing it helps scores or
QB lines, not only snap counts. The remaining gap in 2026 is ~1.3 snaps a game, mostly penalties the tables can't
foresee. A more accurate clock that makes in-game spreads worse suggests something else is offsetting the clock
error; the punts below are the likeliest candidate.

**Next step.** Recheck `KICKOFF_RULE` on the full 2026 season. Rerun the snap and clock comparison once 2026 is
complete; if the trend resumes, backtest the trend term on 2024-26.

## Drive efficiency: too many punts in every season

Measured 2026-11-15.

**Finding.** Simulated games punt more than real ones in every season, including 2023, when the snap count matched:
8.9 vs 8.1 punts a game (2023), 8.4 vs 7.4, 8.2 vs 7.0, 8.1 vs 7.5 (2026), with 0.4-1.2 more changes of possession.
Each real 2023-25 drive replayed from its real start (team ratings and v3 multipliers, no line anchor; `drives.py`)
ends in a punt 37.7% of the time vs 35.4% real, and scores 1.78 points vs 1.94 (TD 20.3% vs 22.1%, FG 14.7% vs 15.8%,
17,458 drives). In the live model the anchor's efficiency shift lifts points back to the lines, so the level is
right but it comes from fewer, longer drives in real games and more, shorter ones in the simulator. Teams down 9-16
late are the same gap at its largest (below).

**Where it comes from** (2026-11-15; drives replayed with parts of the team columns removed, `drives.py` with
`NEUTRAL=1`, `DROP=...` or `AN=1`; points per drive, real 1.94):

| Replay | Points / drive | Punts |
|---|---|---|
| Tables only (no team columns, multiplier 1) | 1.90 | 35.8% (real 35.4%) |
| Team columns, multiplier from v3 (no anchor) | 1.79 | 37.6% |
| ... without the ratings / without the coach columns | 1.80 / 1.78 | |
| ... with multiplier 1 | 1.87 | 36.2% |
| Anchored as in the live model | 1.81 | 37.3% |

- The tables alone are about right on average, but not season by season: 2023 +0.08 a drive, 2024 -0.10, 2025 -0.08
  (se 0.04). Real drives got 0.24 points better from 2023 (1.79) to 2025 (2.03); the 5-season tables rose 0.07.
  Recency-weighted tables follow it *less* (half-life 2: 2024 -0.12, 2025 -0.10; half-life 1: -0.15, -0.11), so it
  is a season's level, not a trend the recent seasons predict. Team ratings and the line anchor are what can see it.
- Anchored, every season is below real (-0.08, -0.13, -0.16). The anchor's efficiency shift averages ~0 (delta
  -0.02..+0.01), and the multiplier is 0.94 in 2023 and ~1.0 since. Its target is the lines' implied points, which sit
  ~1 point a game below real scoring (2025: simulated 44.9, real 46.0), and the simulator spreads those points over
  more possessions than real games (2025: 20.3 changes of possession vs 19.0), so each drive gets less.
- Teams down 9-16 late are the same pattern at its largest (tables only: 1.80 vs 2.26 real; anchored 1.66).

**Tried.** Recency weighting (above). `teams.ANCHOR_LINE_BIAS` (aim at implied points plus the training seasons'
average miss) was tried 2026-11-14: pregame spreads worse; off.

**Why it waits.** No single defect: the per-drive level is the season's (which the tables can't know), and the anchor
keeps game totals at the lines. Moving points from extra possessions into fewer, better drives needs the snap and
possession count right first (pace section), then a re-anchor.

**Next step.** Count possessions per game by season, simulated vs real, with and without `KICKOFF_RULE`, and see
whether matching them moves the anchored per-drive points toward real.

## Late deficits: teams down 9-16 still score too little

Measured 2026-11-14 (second pass in `docs/model-improvements.md`).

**Already built.** The calls and the clock were the first cause: the 4th quarter's 15:00-5:00 was one clock phase,
though real trailing teams pass and hurry more and more within it. The phase is now split at 10:00 and 7:30, calls
on downs 1-3 come from a logistic regression (score x clock x down x distance, timeouts), and the clock is keyed by
score. For teams down 9-16 in the last 8:00: pass rate 72% -> 75% (real 77%), 16.9 s -> 15.2 s between snaps (real
15.5). 4th-quarter favorites' excess losses over 2023-26: +22 -> +4 of ~186 expected.

**Finding.** Those teams' drives still score less than real ones: replayed from their real starts (2023-25, team
ratings and v3 multipliers, no line anchor), 1.65 points a drive vs 2.26 (TD 22% vs 28%, 334 drives; all drives:
1.78 vs 1.94). Checked 2026-11-15, the 4th downs are *not* the cause (`fourth2.py`, `conv.py`, `early.py` in
`data/live/analysis/model_improve/`):
- **4th-down calls are right.** Held out 2023-26, down 9-16 in the last 8:00: go 66.1% predicted vs 66.0% real, punt
  9.3% vs 7.0% (371 plays). The drive-level "punts 7% vs 3%" comes from reaching 4th down more often, not the call.
- **Conversion is right.** Every real 3rd/4th down where the team went for it, simulated from its exact state: 40.5%
  first down or TD vs 39.7% real (all 3rd/4th downs: 44.6% vs 41.6%). Splitting by the *real* call is misleading:
  real 3rd-and-long "runs" are mostly scrambles that found room (3rd and 7-10: 34% real vs 18% simulated for runs).
- **The gap is gains with team effects on.** On downs 1-2, yards per completion 10.86 real vs 10.21 simulated (runs
  5.33 vs 4.46); with no team columns the tables give 10.71 and 4.61. These offenses are mostly underdogs, and their
  ratings and multipliers shrink gains that real trailing offenses still get against soft late defenses. Leaders
  are the mirror image: their runs gain 3.95 real vs 4.25 simulated.

**Tried.**
- The play-call model's joint-terms regression applied to 4th-down calls: worse held-out log loss (0.567 vs 0.555).
- 2026-11-15: six richer 4th-down models (clock x score with every clock phase; plus timeouts, field position or
  distance by clock) and recency weighting: none beat the current one on held-out log loss (0.5600 current, 0.5596
  with half-life 2, 0.5611-0.5667 the rest), and none moved the late punt rate much (9.3% -> 8.1-9.6%).
- 2026-11-15: scrambles as a dropback outcome with their own gains (`tables.SCRAMBLES`). Drive points moved < 0.01
  everywhere; off, the switch stays.
- 2026-11-15: game-script cells by every clock phase and less shrinkage (`SCRIPT_K` 300 -> 100 or 30): gains for
  this group moved < 0.1 yd. Reverted.

**Why it waits.** It is part of the general drive-efficiency gap (section above), largest here.

**Next step.** The drive-efficiency work; then whether team ratings should matter less against soft late defenses.

## Big leads: the leader's starter keeps passing too much

**Test case, 2026-11-15, LA at ARI (event 401873061).**
- **The state:** LA led 34-6 with 13:47 left in the 4th, and ARI had the ball. Stafford had 249 yards, and LA's previous drive was 7 straight runs.
- **The model:** 250+ at 85%, 275+ at 37%. It expected 3.3 more Stafford dropbacks, with a 2.8% chance of none.
- **Kalshi:** 250+ at 27-33¢; 275+ had a 4¢ bid and a 20¢ ask.
- **Result:** fill in after the game (final yards; did he drop back again?).

**Base rate.** 2016-26 regular season (`pbp_sim`): the leader up 24-32, on defense, at 13:00-14:30 in the 4th. In those 90 games:
- The starter (the team's most frequent passer) never dropped back again in 26%.
- He averaged 2.4 more dropbacks.
- He gained at least 1 more passing yard in 68%.

The model's 2.8% chance of no dropbacks is far below the real 26%. That points to two gaps, and maybe both:
- **Run share:** in big late leads, simulated play calls are not run-heavy enough.
- **Pulled starters:** the starter-pull hazard (`coaches.py` `pull`) fires too rarely.

Only 3 games match if the previous drive was all runs, too few to read.

**Why it waits.** It moves player lines in blowouts, and it is the mirror image of the late-deficit gap above. Check it with that work, not as a gated rule.

**Next step.** Compare simulated with real for leaders up 17+ in the 4th, by clock phase:
- run share;
- dropbacks per drive;
- the share of games where the starter never drops back again.

Then see which of the call model and the pull hazard explains the gap.

## Score correlation between the teams

Measured 2026-11-14.

**Finding.** Simulated team scores are negatively correlated (-0.12, neutral teams, 2024 tables); real ones
positively (+0.08 in games with a spread of 3 or less, 2019-23). Per team the variance is right (sd 9.5 vs 9.4-9.7).
The margin is therefore too spread out pregame: win chances imply a margin spread of ~14 points around the spread,
real outcomes ~11. Real catch-up is stronger: the Q4 margin pulls back toward zero against the Q1-3 margin with slope
-0.064 real, -0.047 simulated.

**Tried.** Nothing built. Pseudo-count and smoothing changes to the tables don't touch it.

**Why it waits.** A shared efficiency shock for both teams would only add variance. The fix has to come from game
dynamics, which is a larger project: trailing teams' catch-up efficiency (partly addressed by the late-deficit work
above), and leaders easing off.

**Next step.** Re-measure the correlation on the current code; then the late-deficit fixes, which are the first lever.

## QB passing yards (v3) needs new information

Measured 2026-11-14.

**Finding.** Against Kalshi's last pregame prices (2026 weeks 9-10, ~500 quotes), Kalshi's Brier was 0.158 and v3's
0.163. v3's implied median averaged 2 yards *above* Kalshi's, with large misses either way on single QBs. QBs on a
new team and QBs with 1-5 starts came in 9-20 yards *under* v3, so v3 is too high on them, not too low.

**Tried.** Eight variants on 2019-23 (team passing, play-by-play volume and efficiency, ridge strength, recency
weighting, gradient boosting, a spread model); none cleared noise (CRPS differences ~0.02%).

**Why it waits.** With form, opponent, weather and lines, v3 is at its floor. What the market has is news.

**Next step.** New inputs: injuries and receivers available, or a season of Kalshi closing prices as a feature.

## Player quality from pay needs a normalization curve

Raw contract APY (% of cap) as a player-quality measure (`experiments/player_signal/dback_quality.py`) mixes how good
a player is with when and how he signed: rookie deals are set by draft slot, veterans on minimum deals, old big
contracts for declining players. Fit a curve by seniority (contract type, years since signing, age) and against
stats (coverage, pressures, snaps) and use pay relative to it. See docs/player-model.md, "Missing good defensive backs".

## Kneels: right count, flat −1 yard (checked 2026-12-03)

QB rushing-yards lines count kneels (official rushing yards; sacks don't count). The engine scores every kneel as −1 yard
(`engine.py`, `gain[ik] = -1`) and gives it to the starting QB. Checked against 2025's 272 regular-season games, pregame
sims (`data/live/analysis/kneels/check.py`):

- **Second-half kneels per team-game are right:** 0.59 simulated vs 0.64 real. Team-games with 0/1/2/3 kneels:
  369/75/56/44 simulated vs 361/73/57/52 real.
- **First-half kneels are too many:** 0.26 simulated vs 0.16 real.
- **Yards per kneel:** real ones (2021-25, 2,088) are −1 86% of the time, 0 5%, −2 7%, −3 or worse 2%; mean −1.08. A team's
  second-half kneels total −4 or worse 10% of the time for real, ~never in the sim.

Small for any line above ~5 yards: a QB near a low line loses at most a yard or two more than the sim allows. If it
matters, draw kneel yards from the real distribution instead of −1.

## Game totals in the 1st quarter: calibrated (checked 2026-12-03)

Paper rule 3 (NO on game totals in Q1 when Kalshi's NO is 3¢+ above the model) won 13 of 17 games, Nov 22-30, +25% on
$50.55. That pointed to model totals too high early in games. They aren't: over the 86 games in the hosted worker's
history (Oct 25-Dec 3; `data/live/analysis/totals/grade.py`), the model's Q1 mean final total is 1.0 point *below* the
final (90% CI −3.2..+1.2) and its PIT is 0.52 (0.47..0.57); Q2-Q4 the same. In rule 3's 17 games the model was ~1 point
high and the games finished 1.6 under the line; in the other 69 it was 1.5 low. So rule 3 isn't a model bias to fix:
Kalshi was ahead of the model in those games, or it's luck (at ~62¢ a bet, 13+ wins of 17 is a 1-in-8 chance).

**Against Kalshi, the model loses** (`data/live/analysis/totals/vs_kalshi.py`; quotes from the history's kalshi records
via `filter_prices.py`, run on the server): every game-total line with a tight quote (spread <= 10¢, mid 5-95¢) at
every model state, 86 games, scored against the final, averaged per game. Brier, model vs Kalshi: Q1 .1777 vs .1728
(Kalshi better in 98% of game resamples), Q2 .1781 vs .1725 (98%), Q3 .1719 vs .1686 (86%), Q4 .1759 vs .1684 (100%).
Where they differ by 3¢+ in Q1: when Kalshi's over is below the model's (rule 3's spot), the over hit 18% (model 42%,
Kalshi 37%); when above, 62% (model 53%, Kalshi 59%). A Q1 blend of the two (logit weights, games resampled) gives the
model −0.75 (−1.57..+0.23) and Kalshi 1.76 (0.87..2.56): the model adds nothing to Kalshi's total, and Kalshi's own
prices look a little timid. Rule 3 is "Kalshi knows better" in disguise; the model's totals after kickoff are what to
improve (how it updates on what happened, not its level: the level is right).

## Todo: scrambles as the QB's own trait

A QB's rushing yards are mostly scrambles, and the engine draws them from team ratings (`teams.METRICS["scr"]`: the
offense's and the opposing defense's scrambles per dropback, 400 pseudo-dropbacks of shrinkage) at league-average gains.
The QB himself doesn't enter. 2026-12-06, GB @ NO: GB's offense −0.26 and NO's defense +0.27 cancelled, so Jordan Love
scrambled at the league's 4.9% of dropbacks; the model had 10+ rushing yards at 60% and 20+ at 33% (Kalshi 25¢ / 10¢).
Love in 2026: 3 scrambles in 426 dropbacks (0.7%), 2.7 rushing yards a game, 10+ in 2 of 11 games, 20+ in none (2025:
5.0%, 13.3 a game).

Do: the starting QB's own scrambles per dropback over recent seasons, shrunk to the league, in place of (or ahead of) the
offense's rating; keep a smaller defense effect; maybe his own yards per scramble. Backtest (season backtest, QB
rushing-yards lines, and passing yards: scrambles take dropbacks from throws) before turning it on.

## Todo: Questionable players: who plays, how much, and the Kalshi angle

First numbers (2026-12-06; WR/TE/RB with 50%+ of the snaps in one of the team's last 3 games, 2017-25, 1,608 listed
Questionable): 74% played. By the week's last practice: full 93%, limited 77%, did not practice 47%; played the team's
latest game 75%, missed it 67%. When they play, their snap share is about their usual (median 96% of it; 15% play under
60% of it; did-not-practice 86% on average). Missed the latest game and on the report with no game status: 90% play;
not on the report at all (injured reserve): 22% (`players.live.returning`, 2026-12-06).

Questions:
- **Chance he plays**, from what's known before the game: practice line through the week (Wed/Thu/Fri), injury type,
  games missed, position, the team's other options, the inactive list ~90 min before kickoff (ESPN's summary has it).
- **How much he plays**: snaps and target / carry share when he's active, vs his usual; early exits (aggravations).
- **The model today**: a Questionable player counts at full share (or, after missing the latest game, only if
  `returning` names him). Better: weight his share by the chance he plays and the share he keeps, and move the rest to
  the backups, the same way for every player (no special rule for one status).
- **Kalshi**: a player market settles at "the fair market price before game start" if he's active but never in a live
  play; the rules don't say what happens if he's inactive (check: settled at the pregame price, voided, or No). If the
  pregame price is what you get back, buying a Questionable player's YES before the inactive list costs little when he
  sits, and the backups' markets are where a late scratch moves prices (their share jumps). Measure with the props
  history: how Questionable players' and their backups' prices move from Friday to the inactive list to kickoff, and
  whether the model's split (above) beats Kalshi's.

## QB passing-yards lines: calibrated, no edge on Kalshi (checked 2026-12-06)

177 QB-games, Oct 25-Dec 6, history state cards vs final yards (`data/live/analysis/qbcal/calib.py`): calibrated before
the game and through Q3 (lines at 75-85%: 80% predicted, 79-80% real), overconfident in Q4 (80% -> 69%; 95%+ -> 95%
in-game vs 97.5% predicted). Against Kalshi's quotes (`bt.py`, quotes via `filter_qb.py` on the server; bets on the
model's gap >= 5c, filled 5 s later plus fees, one per market and side, CI over QB-games): no reliable profit. YES
+2% (−6..+10%), NO −5% (−12..+2%); the model's ~80% lines won 72% at a 70¢ price, break-even. Brier vs Kalshi's mid:
even pregame-Q3 (Kalshi better in 36-80% of resamples), Kalshi clearly better in Q4 (100%). Pregame NO +9%
(−8..+25%, 55 QB-games) is paper rule 2's spot; it's −10% live so far.
