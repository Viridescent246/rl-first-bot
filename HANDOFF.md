I'm Raul, a software engineering student (C#/.NET mostly) training a Rocket League bot with reinforcement learning as a just-for-fun side project. Please continue from where the last session ended. Project folder: C:\Users\Raul\rl-bot. Read this file, then train.py, rewards.py, drills.py, reward_logging.py and pad_vision_obs.py before changing anything.

(Rewritten 2026-12-10 at ~421M steps by the config chat, as a clean picture. Older versions are in git history.)

GOAL
A 1v1 bot with an "accurate powershots" play style that also wins the race to the ball (meets high balls in the air instead of waiting for them to land). Realistic expectation: steady improvement over many hours of training, not a pro bot. Strong community 1v1 bots train for billions of steps; we are at ~0.42 billion, so long flat stretches are normal.
Direction (decided by Raul): RL training (rewards + drills) plus, later, hard-coded mechanics (e.g. a speedflip kickoff) once RLBot is set up. NOT imitation learning from replays (judged too big); don't re-pitch it unless he asks.

HARDWARE / ENVIRONMENT
- Windows laptop: Ryzen 9 8945HX (16 cores), RTX 5060 Laptop GPU (8 GB), 32 GB RAM. PowerShell 5.1.
- In China: GitHub is blocked in the terminal unless the VPN is on (git push needs it); pip uses the Tsinghua mirror; wandb is off.
- venv in rl-bot (.\venv\Scripts\Activate.ps1), Python 3.11, PyTorch 2.11 cu128, rlgym 2.0.1, rlgym-ppo 1.3.13, rocketsim 2.2.1, rlviser-py 0.6.13, numpy<2. RLViser exe is rl-bot\rlviser.exe (not in git).
- Git: branch main, remote origin = github.com/Viridescent246/rl-first-bot (push with the VPN on). Never commit collision_meshes (dumped from his game install); .gitignore covers it, plus venv, data, logs, exes.

HOW TO RUN TRAINING (always from HIS OWN PowerShell window, started from the Start menu)
    cd C:\Users\Raul\rl-bot
    cmd /c "venv\Scripts\python.exe -u train.py 2>&1" | Tee-Object -FilePath training_log.txt -Append
- Keys: p pause, c save, q save and quit. To apply a config change: q, wait for "saved", rerun. Never launch or stop training from Claude.
- Shutting the laptop down / crashing right after a save can leave zero-filled .pt files (304032930 did: moved to data/checkpoints/broken). Symptom: "PytorchStreamReader failed reading zip archive". Fix: move the newest folder out of bot-v3; the run then hangs on its 24 workers, so Ctrl+C / close that window first.
- N_PROC = 24 (32 caused WinError 1455). ~7,000 steps/s. training_log.txt is UTF-16; summarize_log.py reads it directly.

TRAINING SETUP (bot-v3, checkpoints in data/checkpoints/bot-v3 every 1M, keeps the newest 100, ~174 MB each)
- Policy and critic (2048, 2048, 1024, 1024). LookupTableAction (90 actions; jump rows can't steer), 8-tick repeat (15 decisions/s).
- ts_per_iteration 100k, exp_buffer 300k, batch 100k, minibatch 25k, epochs 2, ent_coef 0.005 (0.01 until ~318M), lr 3e-4, gamma 0.99, standardize_returns True, 1v1 self-play.
- Observation: DefaultObs (92) + pad vision (20) = 112 (4 nearest available pads). Checkpoints before ~258M have 92 inputs; evaluate.py slices for them.
- STAGE switch in train.py (make_rewards). Rewards are NOT saved in checkpoints, and neither is ent_coef.
- milestones.py (hooked into learner.save): the first checkpoint after every 100M is copied to data/checkpoints/milestones/bot-v3 forever. Have: 300032502, 400143744. (v3's 100M/200M were deleted before this existed.)

STAGE 16 (live 601.6-644.9M, FAILED; see verdict below) = stage 15 rewards exactly (incl. Chip 60); drills: kickoff 40 / chase-back 10 / front-on 10 / shot 5 / strike 10 / clean bounce 10 / messy bounce 5 / CHIP DEFENSE 10 (CHIP_DEFENSE_SHARE, MESSY_BOUNCE_SHARE_S16). STAGE = 15 restores stage 15.
- Why: stage 15 taught chipping but not defending chips (chip_test.py conceded 85.8 -> 91.2%; jump-to-block 44.8 -> 38.2%). A chip every ~2 car-min in self-play is too few reps, so the defender gets them directly (drills.ChipDefenseDrillMutator; its attacker is chasing its own chip). Messy bounce gave no gain in ~66M steps, so it donates the share (Raul agreed; save drills kept because saves are sliding 3.58 -> ~3.45).
- Judge at ~15M (~617M): chip_test.py newest vs 601566528 (~1500 chips each, parallel): conceded 91% down, jump-to-block 38% up, defender first 2% up, saves 1.8% up. Also chip_rate.py (chips must stay >= ~6% of chances), evaluate.py newest vs 601566528 (60 games). Guardrails: saves >= 2.8, powershots >= 0.55, on target >= 26, taken in the air >= 32, goals/min not down, clip < 0.12.
- Tests: test_rewards.py 16 (6 drivers) runs clean, reward levels like stage 15. Start shares over 4000 resets: chip defense 10.2%, messy 4.6%.
  Do the rewards favour blocking? Defender's discounted reward over the 8 s chip drill @601.6M (2042 eps): touched it first +32.6 (n 48, conceded 37.5%) vs attacker first -38.8 (n 1510, conceded 89%) vs nobody -47.5 (n 484, 99.8%). Mostly ZS / Goal, plus Save +9, Shot / Power touch on the clear. A ~70-80 swing: the incentive is there, the bot only needs the reps (it gets there first just 2.4% of the time).
- STAGE 16 VERDICT at 644.9M (43M steps; Raul stopped training): FAILED -> roll back (to 601566528, or 617568302 if a confirm eval holds).
  Evals vs 601566528: 617568302 60.8% (49-73, +76) | 630569698 32.5% (22-43, -127, B stronger) | 644871298 42.5% + 41.7% over 2x60 games = 42.1% (~33-51). 644871298 vs 617568302: 40.0% (29-51).
  The late bots play SLOWER and deeper: car speed at hit 1496-1527 vs 1600+, powershots/game 1.2-1.8 vs 2.6-3.6, saves 10-12 vs 8-9, boost at hit 16 vs 12-13, collected 350-360 vs 315-330, big pads 2.4-2.55 vs 2.0-2.2.
  The LOG said "best ever" (goals 2.08, powershots 0.74, on target 30.3) while real strength fell: self-play stats measure the bot against ITSELF. Looks like self-play cycling (it beats its current self, not older styles), maybe pushed by the chip-defense drill teaching it to hang back.
  chip_test.py: conceded 601.6M 91.2% | 617M 93.7% | 644.9M 90.6%; jump-to-block 38.2 / 44.4 / 24.5%; saves 1.8 / 2.1 / 1.6%. Chip defense NOT learned (defender first touch ~1.8% throughout).
  chip_rate.py @644.9M: chips 6.06% of chances (601.6M 6.83%), score 15.6%. Messy @644.9M (618 eps): first 59.1%, on target 41.6%, powershot 2.2% (flat).
  Lesson: judge every stage with evaluate.py vs the stage start AND a mid checkpoint; a 3-point eval (start / middle / end) catches a peak-then-fall.
  Note: 32 test processes at once ran Windows out of paging file (evaluate.py crashed, WinError 1455). Keep it to ~26.
- Gamma (Raul asked): stays 0.99 (half weight at ~4.6 s). Try 0.993 as its OWN step after stage 16 is judged.

STAGE 15 (live 553.06-601.6M) = stage 14 (rewards and drills, messy 15 / shot 5) + Chip 60. STAGE = 14 restores stage 14.
- Why (Raul, playing the bot himself via RLBot): chipping the ball over the bot is a free goal every time. His plan: teach the bot to CHIP, so in self-play the other side faces chips and learns to defend them.
  chip_test.py @553.1M (ball lobbed over the defender, 197 chips): conceded 88%, defender first touch 1%, never jumps to block (it turns around ~1.2 s later and chases).
  chip_rate.py @553.1M (kickoff starts, 24 x 20 min = 480 game min): 6.7 chances per car-min (hit with the opponent in front of the ball within 2500 uu), chips 3.7% of them (0.25 per car-min); chips score 16.3% / opponent touches first 43% vs other hits 7.1% / 72%. Low chips (300-450 over the opponent) score best (22%).
  Shot pays power x aim even straight into the defender, so a softer chip earns less right away while winning more goals.
- ChipReward (rewards.py): to the single toucher, opponent in front of the ball within 2500 uu, ball heading toward the opponent's goal: clearance(height when the path passes over the opponent's spot: 0 at 250, full 330-700, 0 at 1200) x impulse factor. Range 0..1.
  Tests: test_rewards 15 (6 drivers): Chip 0-2.9/min, no farming. chip_noise.py @553.1M (stage 14 env with drills, 12 x 30 min): 0.50 paid chips per car-min, avg 0.674 of the weight; weight 30/60/90/120 -> per chip 20/40/61/81, variance share 0.47/1.11/1.90/2.83%. Chose 60 (~40 per chip; Early touch worked at ~33). h2h jumper/liner vs chaser at 14 and 15: no style flipped, Chip 0.3-0.5% of variance.
  The defending side already gets paid for stopping a chip: a chip opens a "high ball", so meeting it first pays Early touch (+ Air touch higher up, + Save).
- New printout line "chips: chances X per car-minute | chips Y per car-minute (Z% of chances)" (same test as ChipReward); summarize_log.py columns chips/min, chip %. Logger check @553.1M (10 min): 8.05 chances, 0.60 chips per car-min (7.5%) in the drill mix.
- Judge at ~15M (~568M): chip_rate.py kickoff starts (chips 3.7% -> >= 6% of chances, 0.25 -> >= 0.4 per car-min; chip goal rate stays >= ~12%), chip_test.py (conceded 88% should start falling as self-play faces chips; may lag), evaluate.py newest vs 553060930 (60 games). Guardrails: powershots >= 0.55, on target >= 26, saves >= 2.8, taken in the air >= 32, goals/min not down, clip < 0.12. If chips are flat at 60 -> 90 (1.9%).
- STAGE 15 VERDICT at 601.6M (~48.5M steps; Raul stopped training): KEEP, chip OFFENSE goal met, chip DEFENSE not learned.
  evaluate.py 601566528 vs 553060930, 60 games: 69.2% (58-81%), Elo +140, goals 4.65 vs 3.27, powershots/game 2.60 vs 2.18, on target 28.9 vs 27.2, saves 9.9 both, car speed 1586 vs 1527, boost collected 327 vs 308, wasted 16 vs 13%, big 2.08 vs 1.97, small 11.95 vs 11.18, empty 66 vs 67%. Biggest win so far.
  chip_rate.py kickoff games (240 min): chips 3.7 -> 6.8% of chances, 0.25 -> 0.44 per car-min; chips still score 15.1% (no-chip 7.1%). Log: chips 0.50 -> ~0.65/min by 568M, then PLATEAU 568-601M.
  chip_test.py (~1500 chips each): conceded 85.8 -> 91.2%, jump-to-block attempts 44.8 -> 38.2%, saves 3.0 -> 1.8%. Jumping to block helps (conceded 80% vs 98% without) but the bot does it LESS. Self-play alone isn't teaching chip defense (a chip every ~2 car-min = few reps).
  Logs 592-608M vs 544-552M: goals 1.74 -> ~1.9, on target 29.3, powershots 0.62-0.68, lifted 23 -> 31% and air shot% 6.3 -> 8.3-8.4 (bests; chips are lifted shots), air hits 13 -> 16.5%, saves 3.58 -> 3.43-3.52 (slow slide), taken in the air ~33-34, boost collected 296 -> 318 / wasted 15.7 -> 17.8% (rising) / big 2.21 / small 10.2 / empty 63% / on arrival 17.2, clip 0.110.
  Messy drill @601.6M (545 eps): first 60%, on target 41%, powershot 3.1% vs @535.4M 64 / 48 / 2.8: stage 14's messy skill did NOT improve in ~66M steps.
- Stage 14 was NOT judged at ~565M (Raul moved to chips at 553M). Its messy-bounce skill can still be tested on its own with bounce_drill_test.py messy (baseline @535.4M: first 64%, on target 48%, powershot 2.8%).

STAGE 14 (live 535.4-553.06M) = stage 13 with MESSY bounces: 535.4-553.1M kickoff 40 / chase-back 10 / front-on 10 / shot 10 / strike 10 / clean bounce 10 / messy bounce 10; from the ~553.1M relaunch messy 15 and shot drill 5 (Raul: more messy reps; MESSY_BOUNCE_SHARE / SHOT_DRILL_SHARE in train.py). Rewards = stage 11 exactly. STAGE = 13 restores stage 13.
- Messy bounce (drills.BounceDrillMutator(messy=True), Raul: different angles, NOT more contested): ball heading ANY direction at 200-1100 uu/s (same height / vertical speed), shooter 25-110 deg off the goal->ball line (never lined up), 500-1800 uu/s; defender placement and space (>= 1500 uu) same as the clean drill.
- Drill tests (analysis/bounce_drill_test.py, 7 parallel x 20 min per setup, ~1000 eps each), shooter first / on target / powershot / on target AND in the air / shooter's team scores in 10 s:
  messy @535.4M: 64% / 48% / 2.8% / 16.3% / 16.6% (defender first 36%: the ball often runs toward it)
  clean @535.4M: 95% / 77% / 13.6% / 34.7% / 39.9%   (clean @504.7M was 91 / 72 / 6.7 / 38.7 / 43: stage 13 taught the CLEAN finish)
  rolling shot drill @535.4M: 95% / 76% / 12.5% / 3.5% / 22.3%
  messy @504.7M: 59% / 49% / 1.0% / 14.1% / 18.9%  (stage 13 barely moved messy bounces = matches the real-play check)
  => messy looks like real-game bounces (real bouncing on target ~31%) and has lots of room to learn.
- test_rewards.py 14 (all 6 drivers, parallel): runs clean, reward levels like stages 11/13. Start shares over 4000 resets match the plan.
- Judge at ~15M (~550M): bounce_drill_test messy @newest vs 535.4M (on target up from 48%, powershot up from 2.8%, shooter first up from 64%), setup_check.py real play (bouncing on target up from ~31%), evaluate.py newest vs 535358882 (60 games). Guardrails: saves >= 2.8 (3.4 now), powershots >= 0.55, on target >= 26, taken in the air >= 32, clip < 0.12.

- CHECK at 553.06M (~17.6M steps; Raul stopped training): no clear effect yet, nothing hurt. KEEP and run longer.
  Logs (536-556M vs 525-535M): saves 3.44 -> 3.56-3.65 (best), powershots 0.60-0.65 (ok), on target 28.2-29.4, goals 1.83 -> ~1.75, boost collected 290 -> 298 / wasted 15.1 -> 15.7-16.8% / big 1.94 -> 2.04 (best) / small 9.8 / empty 64.6% (best) / on arrival ~16.1; taken in the air 34.8 -> ~33.5 (guardrail 32), lifted / air shot% down (less drill inflation: half the clean bounces became messy).
  evaluate.py 553060930 vs 535358882, 60 games: 50.0% (38-62%), goals 3.70 vs 3.43, powershots/game 2.40 vs 1.80, on target 28.8 vs 27.1. A wash.
  Messy drill (4 x 20 min, ~550 eps): first 57.8 -> 61.3, on target 48.4 -> 43.5, powershot 1.6 -> 3.5, scores 15.6 -> 19.8. Within noise: the SAME 535.4M checkpoint gave first 64 vs 58 in two runs. Real-play bouncing on target 31.7 -> 31.3 (flat).
  Why keep: messy reps so far are ~1/3 of the clean reps stage 13 needed (10% share vs 20%, 17.6M vs ~31M steps) before its clean-finish gain showed (powershot 6.7 -> 13.6%).
  NEXT JUDGING at ~565M (~30M steps into stage 14) with BIGGER samples (use the 32 cores, training stopped): messy drill 14 x 20 min per bot (~2000 eps), setup_check 8 x 60 min per bot, evaluate 60 games. If messy on target / powershot and real bouncing are still flat at 30M: the drill alone isn't teaching it; rethink (e.g. messy 15% / clean 5%, or a finish reward for off-the-ground hits).

STAGE 13 (live 504.66-535.4M, after the stage 12 rollback) = stage 11 rewards exactly + bounce drill 20% of episode starts.
- Episode starts: kickoff 40% / chase-back defense 10% / front-on defense 10% / shot drill 10% / strike drill 10% / bounce drill 20% (BOUNCE_DRILL_SHARE in train.py; defense = (0.40 - share) / 2 each). STAGE = 11 restores the old mix (defense 20/20, no bounce drill).
- Why: see SETUP CHECK below (the bot can't finish bouncing balls in games, but finishes the drill's good bounces well). This is rung 1 of Raul's "pop it up, then powershot the bounce" plan; rung 2 (Setup shot reward) only once bouncing finishes are strong in REAL play.
- Early check at ~5M steps (~510M): saves >= 3.0 (now ~3.4), else BOUNCE_DRILL_SHARE 0.10 (defense 15/15).
- Judge at ~15M (~520M): the logs' air shot% / lifted / launch get inflated by drill episodes, so judge with analysis/setup_check.py on REAL play (bouncing-ball on target and powershot up from 31% / 1.1%; 4 x 60 min in parallel, merge the .npy files) plus evaluate.py newest vs 504655282 (60 games). Guardrails: saves >= 2.8, powershots >= 0.52, on target >= 26, taken in the air >= 32, clip < 0.12.

- STAGE 13 VERDICT at 535.4M (~31M steps; Raul stopped training): KEEP. evaluate.py 535358882 vs 504655282, 60 games: 65.0% (54-76%), Elo +108, goals 3.97 vs 3.22, powershots/game 2.57 vs 1.93, saves 8.87 vs 10.47: first clear win since stage 10.
  Logs (524.7-532.5M vs 496-504.7M): all guardrails pass; saves 3.43, powershots 0.61, on target 28.0, goals 1.85, boost collected 290 / wasted 15.3% / big 1.93 / small 9.83 / empty 65.4% / on arrival 15.8; air numbers drill-inflated.
  But real-play bounce finishing did NOT clearly improve (setup_check, both at STAGE 11 mix): bouncing on target 29.4 -> 31.7% (noise), powershot 1.4 -> 0.9%. The clean drill bounces are easy for the bot already; real bounces are messy (sideways, coming back at the car, contested).
  The 505-524M stage 13 stats were NOT logged: the config chat gave a launch command without the Tee-Object pipe. Always give the HOW TO RUN TRAINING command above.

PREVIOUS: STAGE 11 (live 452.5-504.66M and again as the base of stage 13; Shot lift 120 -> 180 from the ~469M relaunch) = stage 10 + Shot lift 180
- Rewards: Shot 100, Power touch 25 (flip bonus 0.5), Ball to goal ZS 6, Aligned approach 3, Speed to ball 0.5, In air 0.15, Goal 20, Save 60, Boost pickup 40, Pad guidance 15, Air touch 60, Early touch 45, Shot lift 180.
- Episode starts: kickoff 40% / chase-back defense drill 20% / front-on defense drill 20% / shot drill 10% / fast strike drill 10%.
- Shot lift (stage 11, stepping stone): per touch = lift (0 at launch <= 3 deg, 1 at >= 15 deg) x power (ball speed /4000) x impulse (/1500), only if the ball's path crosses the goal line between the posts and not over the crossbar. Real lifted shots pay ~0.15 of the weight (~18 at 120); ~1.4 paid touches per car-min; ~1.9% of return variance. Scripted drivers (idle/random/chaser/liner/jumper/hopper) earn 0.7-4.6/min: no farming. h2h jumper/liner vs chaser: Shot lift 2.1-2.6% of variance, no style flipped from losing to winning.
- Why (Raul saw rolling shots; analysis/shot_height.py, 435.5M, 120 min): median launch 3 deg, 22% of shots > 10 deg; 96.5% of on-target shots bounce before the goal line and score 18%; the 27 that reached the line in the air scored 59% (small sample, likely closer range too). Raul judged "only pay high crossings" too rare (~0.1 per car-min): this is rung 1. Rung 2 later: pay by crossing height.
- New printout line "shot height": launch angle (mean, deg), lifted (> 10 deg) % of shots, on-target arriving in the air %. summarize_log.py columns: launch deg, lifted %, air shot%. Baseline at 435.5M (10-120 min rollouts): mean launch ~6.5 deg, lifted ~21-22%, on-target in the air ~3.5-7%.
- How to judge (~15M steps after the stage 11 relaunch):
  lifted % >= ~26% and launch deg up; on-target arriving in the air up.
  Guardrails: on target >= ~23% (lifted shots sailing over = bad aim), powershots >= ~0.42, saves >= ~2.5, taken in the air >= ~34% (keep stage 10's gain), clip < 0.12.
  Then evaluate.py newest vs the stage 10 end checkpoint, 60 games.
  Flat -> weight 120 -> 180, or full lift at 10 deg instead of 15. On target drops > 2 points -> weight 60.
- Check at ~469M (Shot lift 120, 16.5M steps): lifted 21.4 -> 24.6% (goal 26), launch 5.9 -> 6.9 deg, on-target in the air 4.7 -> 5.3%; on target 25.6 -> 27.2% (best), powershots back to ~0.52-0.61, saves 3.27, taken in the air 35.3%, clip 0.102 -> 0.108. Working but slow, nothing hurt -> raised to 180 (Raul).
  lift_noise.py at 468.6M: 1.76 paid shots per car-min; per lifted shot / variance share: 60 -> 10 / 1.1%, 120 -> 19 / 2.4%, 180 -> 29 / 3.9%, 240 -> 39 / 5.5% (too loud).
  Judge 180 at ~15M after its relaunch (~484M): lifted >= ~27%, air shot% >= ~6.5; guardrails as above. Back to 120 if on target drops > 2 points or clip > 0.12.
- Check at ~488M (180 live since 472.65M): lifted 24.2 -> 25.8% (goal 27 missed), launch 6.8 -> 7.3, air shot% 5.4 -> 6.6 (goal met); on target 27.5 (best), goals/min 1.86 (best), powershots ~0.52, saves 3.22, taken in the air 36.0 -> 34.0 (guardrail edge; possibly lifted shots creating hard-to-reach high balls, unproven), clip 0.108. Boost at bests (empty 66.5%, 15.9 on arrival, big pads 1.80).
  evaluate.py 490653768 vs 452549396 (stage 10 end), 60 games: 48.3% (37-60%), Elo -12. Goals 3.60 vs 3.68, powershots 1.85 vs 2.12, on target 25.2 vs 24.6, mid-flip 76.9 vs 80.1, big pads 1.80 vs 1.55. A wash: the lift habit isn't winning games yet. Kept.
- Why lift is slow (analysis/shot_height.py at 490.7M / 504.7M): lift comes from WHERE the ball is at the hit. Rolling balls (57% of shots): median launch 2.6 deg, 6% > 10 deg; bouncing (110-190 uu): 9.4 deg, 47%; low air (190-300): 19 deg, 72%. Self-setups are rare (9.6% of shots) and popping it up for yourself (1.6%) doesn't finish yet. On-target shots arriving in the air still score ~58% vs 18% bouncing first.
  "Hit from below" (push angle = direction of the hit's velocity change) lifts the ball but halves accuracy (push 0-10 deg: 43.5% on target; 10-25: 25%; > 25: 22%) without more air-arriving shots: NOT worth its own reward (Shot lift already pays the aimed version).
  Flips vs speed (504.7M, 240 min): flip minus no-flip ball speed: < 1000 uu/s +236, 1000-1400 +384, 1400-1600 +309, 1600-1800 +145, 1800-2000 +66, 2000+ -125. At >= 1600 the bot flips 88% of the time, yet no-flip shots arrive in the air ~2x as often (4.8/8.7/8.6% vs 2.1/3.7/4.8%) and at 2000+ are more accurate (68 vs 54%). Rolling balls: flip > 10 deg 4.8% vs no flip 13%.

STAGE 12 (TRIED 504.66-522.16M, FAILED, rolled back to STAGE = 11; code kept) = stage 11 with a speed-aware flip bonus in Power touch: PowerTouchReward(flip_fade=(FLIP_FADE_START 1600, FLIP_FADE_END 2000)): 0.5 at car speed <= 1600 (speed the step before the touch), fading linearly to 0 at >= 2000 (stage 5 removed it everywhere and lost flips + powershots; slow-car flips DO add power). STAGE = 11 restores stage 11 exactly.
- New printout line "fast hits (car >= 1600 uu/s): X% of hits | fast flips Y% of them"; summarize_log.py columns fast hit%, fast flip%. Logger check at 504.7M (10 min): fast hits 44.9%, fast flips 86.6%.
- Tests: test_rewards.py 12 (all 6 drivers): no scripted driver flips (mid-flip 0%), so the fade can't change their pay; it only ever REMOVES reward, so nothing new to farm. h2h jumper/liner vs chaser at 11 and 12: same picture (differences are match randomness; Power touch 2.0-3.2% of variance either way).
  analysis/flip_fade_noise.py at 504.7M (60 min, both versions scored on the same touches): taken away per paid hit by car speed: < 1600 0, 1600-1800 2.3, 1800-2000 7.5, 2000+ 9.2 (~11 per fast flip). Power touch per car-min 311 -> 266 (-14%). Return std 118.2 -> 115.8, Power touch variance share 11.5% -> 9.6% (quieter, not louder).
- Goals (~15M after relaunch): fast flips <= 75%, lifted >= 28%, air shot% >= 7.5, on target >= 26. Roll back (STAGE = 11) if powershots -10%, ball speed -50, mid-flip < 70, saves < 2.5, taken in the air < 32; clip > 0.12 -> lr 2e-4. Then evaluate.py newest vs the stage 11 end checkpoint, 60 games.
- VERDICT at ~520M (15.6M steps; logs 496-504 vs 516-522): powershots 0.58 -> ~0.41 (-30%, roll-back rule TRIPPED); fast flips 84 -> ~80 (goal 75 missed); lifted ~24 -> ~23.4 and air shot% 6.3 -> ~5.6 (goals missed, slightly worse); on target ~28.7, saves ~3.4, taken in the air ~34, ball speed -20 (ok). Boost unchanged (collected ~279, wasted ~15%, big 1.84 / small 9.4-9.8, empty ~66%, on arrival ~16).
  evaluate.py 520657182 vs 504655282, 60 games: 51.7% (40-64%), a wash; goals 3.58 vs 3.83, powershots/game 1.40 vs 2.58, on target 25.4 vs 28.3%, saves 9.8 vs 8.9, mid-flip 77.9 vs 81.9.
  Lesson: the AVERAGE flip gain at 1800+ is small, but the powershot TAIL (>= 3000 uu/s) needs fast flips; pricing fast flips cost the top-end power without making no-flip shots rise. Lift has to come from ball height at the hit (setups / bouncing balls), not from taking flips away.
  Rolled back (Raul approved): the 18 stage 12 checkpoints 505655418..522157366 were MOVED to data/checkpoints/stage12-archive (not deleted); training resumes from 504655282 with STAGE = 11. Step counts 505-522M in training_log.txt after this point are the second (stage 11) pass.

SETUP CHECK (step 0 of "pop it up, then powershot the bounce"; analysis/setup_check.py at 504.7M, 240 min, 4501 shots)
- FINISH is the weak part: off rolling balls (63% of shots) ball speed 2244, powershot 5.3%, on target 52%, goal/on-target 17.6%, in the air 2.4%.
  Off bouncing balls (110-190, 24%): 2043, powershot 0.6%, on target 30%, goal/on-target 21.7%, in the air 15.7%. Low air (190-300, 8%): 1889, 0.3%, 17.5%, 33%, 20.6%.
  So bounces DO give height and score better when on target, but the bot can't strike them hard or accurately yet.
- SETUPS: 1.1 self-setup pairs per car-min (same car, 0.33-2.5 s apart), 58% with space (opponent >= 1500 uu). Touches with space 4.6/car-min, 13.8% become a self-setup. Setup finishes are accurate (63% on target) but soft (powershot 0.5%) and rarely in the air (2.3%); a lifted first touch (1.8% of shots) doesn't help yet.
- Candidate Setup shot reward (finish of a self-setup, ball > 110, on target; power x impulse): pays only 0.07 per car-min (34 in 480 car-min), ~52 per paid finish at 120, 0.34% of variance. Too rare to teach anything now (the Air touch trap).
- => Next rung is the FINISH, not the setup: a bounce drill (ball bouncing in front of the car, toward their goal, with space) so the bot practises powershots off bouncing balls; existing Shot / Power touch / Shot lift already pay a good finish. Then revisit the Setup shot reward when bouncing finishes are strong.
- Bounce drill built (drills.BounceDrillMutator; live in STAGE 13 at 20%). analysis/bounce_drill_test.py at 504.7M, 60 game min each, drill-only starts cut at 10 s:
  bounce drill (538 eps): shooter first 91% | first hit off the ground 85% | on target 72% | powershot 6.7% | launch 9.4 deg | on target AND in the air 38.7% | shooter's team scores within 10 s 43%.
  shot drill (rolling, 486 eps): 97% | 14% | 77% | 8.7% | 4.0 deg | 10.0% | 32%.
  => Given a good bounce (ball heading at goal, shooter behind, space), the bot already finishes it and scores MORE than off a rolling ball.
  Real play with a good approach only (car >= 1400, line-up < 20 deg; setup_check x4 parallel, 240 min): rolling on target 64% / powershot 7.5%, bouncing 45% / 1.6%, low air 24% / 0%.
  Bouncing hits in games come with slower, less lined-up approaches (car 1561 vs 1663, lined up 66% vs 79%) and messier balls, but even good approaches finish worse than in the drill.
  The drill's value: reps of the GOOD bounce situation, so the value function learns "bouncing ball in front of me with space = goal coming" (needed before a setup is worth anything to it).

STAGE 10 VERDICT (~436M; Early touch 45, live 416.5-436M)
- Logs (428-436M vs 408-416M): taken in the air 29.6 -> ~36.3%, air hits 8.4 -> ~11.0%, ball height at hit 126 -> ~134; powershots 0.546 -> ~0.47 (-14%), on target ~24.8, saves ~2.95, clip ~0.10. All criteria passed.
- evaluate.py 435547454 vs 416545516 (stage 9 end), 60 games: 57.5% (range 46-69%), Elo +53; goals 3.97 vs 3.07; powershots/game 1.40 vs 1.82. Kept: the air habit costs ground powershots but wins more goals.

WHY STAGE 9/10 LOOK LIKE THIS (evidence; scripts in analysis/)
- 388.7M baseline (analysis/air_baseline.py): 9.1 high balls per game minute, only 26.6% taken before landing; 7.8% of hits above ground reach. A car on the ground reaches ball height <= ~184 uu. 93% of ALL hits already have the car airborne (flips), so "car in the air" alone is meaningless.
- Air touch alone (stage 9, 389-411M): harmless but weak (taken 29 -> 30%): it paid only ~6-7 per touch (most early touches are low and soft). Its noise is tiny (0.07-0.17% of return variance at weights 40-80). Rejected variant "time until landing": 79% of its pay went to ground-reach touches.
- High-ball drill tested on the 404M bot (analysis/drill_test.py): it took the drill's ball in the air only 15%, no extra air-touch signal. Chances weren't the bottleneck; pay per early touch was.
- Miss cost (analysis/whiff_cost.py, 411M bot, next 10 s): success 175.6, miss 98.7, no try 114.7; conceded within 5 s 0 / 2.7 / 2.5%; success rate when trying 22.7%. Break-even success rate: stage 9 ~29% (waiting WAS the better deal), Early 30 ~21%, Early 45 ~18%. Raul chose 45. Don't reward attempts (brainless jumping) and don't remove the miss cost (it teaches when to go).
- Scripted tests at stage 10 (test_rewards.py 10 ...): idle/random/hopper 0 Early touch, liner 1.0, chaser 18.8, jumper 23.1 per min. Head-to-head crude jumper vs chaser (analysis/h2h_drv.py): goals 20-32, reward total -82: badly timed jumping still doesn't pay; outcomes decide. Early touch ~2.5% of return variance.
- Raul asked about removing the flip bonus (aerials can't flip): no. Air hits at 190-300 uu are 83% mid-flip (jump + flip), the rewards add up, and stage 5 showed removing it costs flips and powershots.

STAGE 8 STORY (289-389M): the noise lesson
- Probe at 289M: critic valued boost highly, but the policy barely steered to pads. Stage 8 = Pad guidance 15 + Ball to goal ZS 20 -> 12.
- ent_coef 0.01 -> 0.005 (~318M, judged alone): entropy 3.9 -> 3.6, small gains everywhere, pad steering unchanged.
- ZS 12 -> 6 (~334M): best single change of v3: powershots 0.33 -> ~0.48, on target ~24%, car speed at hit up, saves up.
- evaluate.py 342.5M vs 289.1M: 77.5% (range 68-87%), powershots/game 3.17 vs 0.22. Then a plateau: 388.7M vs 342.5M = 52.5% (range 41-64%).
- ZS 3 REJECTED: Power touch pays hard hits in any direction; only ZS (+ Goal) punishes hitting toward your own goal. Smashing it toward your own half nets ZS 12 = -42, ZS 6 = -8, ZS 3 = +9 (rewarded!). Lowering ZS below ~5 first needs Power touch to ignore hits toward your own goal.
- Pads: 7 boost attempts barely moved pads until ~390M+ (now ~1.85 big/min, best). Raul likes the boost grabbing: keep Pad guidance (in real play it's only ~2% of return variance; scripted tests overstated it).
- Return-variance shares in real play (404M, stage 9): Shot ~31%, ZS ~27%, Aligned approach ~16%, Power touch ~13%, Save ~3%, Boost pickup ~3%, Pad guidance ~2%.

EARLIER HISTORY (don't repeat blindly)
- Stage 0 (tutorial rewards) learned nothing; stage 1 touch warm-up fixed it. Stage 3 (~44-130M) Shot/Power touch/ZS. Stage 4 (~130-160M) + Save, Aligned approach.
- Stage 5 (~170-188M): Power touch paying only arrival speed (flip_bonus 0): fewer flips/powershots. Reverted.
- Stage 6 (~188-236M): Boost pickup 20 -> 40, boost route drill: no change. Stage 7 (~236-289M): defense drills, Save 60, Boost pickup 80: no clear real-match gain.
- Pad vision added ~258M (graft.py, zero weights; the graft caused a 2M dip).
- evaluate.py before 2026-12-10 used deterministic actions (inflated win rates); sampled is the default now.

LESSONS LEARNED
- Cutting NOISE has been the best lever (ZS 20 -> 12 -> 6). Before adding a reward, measure what share of return variance it adds in REAL bot play (analysis/air_noise.py pattern), not only in scripted play.
- A habit only forms if doing it pays MORE than not doing it at the bot's CURRENT skill. Measure the expected value (success vs miss vs no try, analysis/whiff_cost.py) and pay the first, easiest version of the habit (stepping stone).
- Drills only help if the bot actually tries in them; check with a drill-only rollout of the current checkpoint before adding one.
- Per-step contact rewards get farmed; touch rewards must scale with impulse and fire once per event. Test farm drivers (hopper etc.) and own-goal directions before training.
- Scripted mirror tests hide zero-sum costs: use head-to-head scripts. Logs can look flat while real play changes, and vice versa: confirm with evaluate.py (60 games, sampled; look at the 95% range).
- Change one thing (or one diagnosis) at a time; judge over 10-20M steps; test new rewards with test_rewards.py first.

FILES
- train.py: STAGE, make_rewards(stage), weights at the top (PAD_GUIDANCE_WEIGHT, BOOST_PICKUP_WEIGHT_S8, AIR_TOUCH_WEIGHT, EARLY_TOUCH_WEIGHT, SHOT_LIFT_WEIGHT), build_env (episode-start mix), learner settings, graft + milestones hooks.
- rewards.py: all rewards + helpers. Newest: SaveReward, BoostPickupReward, PadGuidanceReward, AirTouchReward, EarlyTouchReward, ShotLiftReward (+ goal_line_crossing, launch_angle_deg).
- drills.py: RandomMutator, BallChaseDrill, ShotDrill (+fast), BoostRouteDrill (unused), CounterAttackDrill, HighBallDrill (unused, see above).
- reward_logging.py: reward breakdown + hit/save/boost + "air play" + "shot height" stats in the printout. summarize_log.py: trend table (--bucket N, --all), incl. air and shot-height columns.
- test_rewards.py: scripted drivers per stage (idle, random, chaser, liner, padchaser, grabber, jumper, hopper, duel...). The steer sign is now found by physics (the old touch-count test was random and sometimes broke a run).
- evaluate.py (60 games ~11 min), watch_match.py (RLViser), probe_bot.py (what a checkpoint believes), milestones.py, graft.py, pad_vision_obs.py.
- analysis/: the measurement scripts behind the stage 8-10 decisions (see analysis/README.md).
- Useful checkpoints: milestones 300032502, 400143744; bot-v3/342537444 (beat 289M 77.5%, auto-deleted at ~442M), 388742540 (end of stage 8, deleted at ~488M); bot-v2/181023198; yardstick/bot-v3-64704650. 289131302 is gone.

AIR BOTTLENECK (Raul, ~553M, playing the bot himself via RLBot: chipping the ball over it is a free goal every time). Raul's priority after stage 14.
- drills.ChipDefenseDrillMutator (NOT in training yet): defender 2500-4500 uu out from its goal facing upfield, ball lobbed back over its head toward the goal mouth (1000-1700 uu/s, rising 400-800 uu/s), attacker following. analysis/chip_test.py measures it.
- Light baseline @553.1M (2 x 6 min, 197 chips): conceded within 8 s 88%; first touch defender 1% / attacker 64% / nobody 35%; defender touched it at all 9%, in the air 1.5%, saves 1.5%. Traces: the defender watches the ball go over, then ~1.2 s later flips to turn around and chases (too late). It never jumps to block.
- Plan: finish stage 14 to ~565M and judge it, then a full chip baseline (many parallel copies), then STAGE 15 = stage 14 + chip-defense drill (share TBD). Rewards already pay a block/save (Save 60, Air touch 60, Early touch 45): the bot needs the reps.

IDEAS QUEUED (one at a time, after stage 11 is judged)
- Shot height rung 2: pay by how high on-target shots cross the goal line (upper third best), once lift is a habit.
- ShotReward measures aim in 3D toward the goal centre, so a rising shot from far looks slightly "off target" (~-4% at 12 deg). Aim in 2D if lift stalls.
- If air play keeps rising: try the high-ball drill for more reps.
- Power touch: stop paying hard hits toward your own goal (closes the hole; would allow ZS below 6).
- Flip for speed: mid-flip slipped 82 -> ~78% around 370-390M; add a stat first (flips while far from the ball), then guidance.
- clip ~0.10 and rising: lr 3e-4 -> 2e-4 if it passes 0.12.
- Gamma 0.99 -> 0.993 (half weight 4.6 s -> 6.6 s): values setups / chips / positioning more; changes every reward's weighting and adds noise, so its own step with an eval vs the previous checkpoint.
- Later: play the bot in the real game via RLBot (needs "Launch without Anti-Cheat"); hard-coded speedflip kickoff.
- Train against OTHER opponents (Raul asked, ~553M). Best fit: a pool of PAST checkpoints as the opponent in ~20% of games (stops strategy cycling and forgetting; the standard self-play fix). rlgym-ppo has no built-in support: one car's actions would come from a frozen past policy run inside each env worker (CPU inference of the 2048-2048-1024-1024 net per step, or GPU in 24 workers = memory risk, cf. WinError 1455), so expect a big steps/s drop; a sizeable code change to build and test on its own.
  Scripted drivers as opponents: too weak (the bot learns to exploit them). Public community bots (e.g. Nexto) in RocketSim: possible but heavy (their obs/action format, GitHub needs the VPN, untrusted code to review), and one fixed opponent gets exploited too. Not before the bounce work is judged.

OTHER CHATS (shared notes folder: C:\Users\Raul\AppData\Local\Claude-Data\claude_pzs8sxrjxfjjc\side-session-notes\local_aaca6fd0-b5dd-4ed3-9298-e644647f65dc)
- Log analysis chat (reads training_log trends, writes log-analysis-*.md there), random questions chat, "talking to the bot" chat (probe_bot / evaluate / watch_match; read-only on config). The config chat makes the changes.

HOW I LIKE TO BE HELPED
- Explain what each terminal/Git command does and why.
- I'm a visual learner and an RL beginner: one small idea at a time, plain words, diagrams/tables, a quiz after each topic.
- Be honest and tell me when my expectations are unrealistic.
- Where something might fail (especially from China), say so and give a fallback.
- At the end of a study day, remind me to commit and push; schedule a review of concepts about a week later.
