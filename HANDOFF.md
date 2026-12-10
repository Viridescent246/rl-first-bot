I'm Raul, a software engineering student (C#/.NET mostly) training a Rocket League bot with reinforcement learning as a just-for-fun side project. Please continue from where the last session ended. Project folder: C:\Users\Raul\rl-bot. Read this file, then train.py, rewards.py, drills.py, reward_logging.py and pad_vision_obs.py before changing anything.

(Updated 2026-12-10, at ~301M steps. The previous version of this file is in git history.)

GOAL
A 1v1 bot with an "accurate powershots" play style. Realistic expectation: steady improvement over many hours of training, not a pro bot. Strong community 1v1 bots train for billions of steps; we are at ~0.3 billion, so long flat stretches are normal.

HARDWARE / ENVIRONMENT
- Windows laptop: Ryzen 9 8945HX (16 cores), RTX 5060 Laptop GPU (8 GB), 32 GB RAM. PowerShell 5.1.
- In China: GitHub is blocked in the terminal (browser + VPN works; git push needs the VPN on); pip uses the Tsinghua mirror; wandb is off.
- venv in rl-bot (.\venv\Scripts\Activate.ps1), Python 3.11, PyTorch 2.11 cu128, rlgym 2.0.1, rlgym-ppo 1.3.13, rocketsim 2.2.1, rlviser-py 0.6.13, numpy<2. RLViser exe is rl-bot\rlviser.exe (not in git).
- Never commit collision_meshes (dumped from my own game install). .gitignore covers it, plus venv, data, logs, exes.

HOW TO RUN TRAINING (always from MY OWN PowerShell window, started from the Start menu)
    cd C:\Users\Raul\rl-bot
    cmd /c "venv\Scripts\python.exe -u train.py 2>&1" | Tee-Object -FilePath training_log.txt -Append
- Keys: p pause, c save, q save and quit. To apply a config change: q, wait for "saved", rerun.
- Do NOT launch training from Claude (Start-Process): it then belongs to the Claude app and died when the app restarted.
- N_PROC = 24 (32 caused WinError 1455 "paging file too small"; collection doesn't speed up past ~15 anyway, CPU-bound). ~7,000 steps/s.
- training_log.txt is UTF-16 (Tee-Object). summarize_log.py reads it directly.

TRAINING SETUP (bot-v3, checkpoints in data/checkpoints/bot-v3, every 1M, keeps 100 (~174 MB each))
- Policy and critic (2048, 2048, 1024, 1024). LookupTableAction (90 actions), 8-tick repeat (15 decisions/s).
- ts_per_iteration 100k, exp_buffer 300k, batch 100k, minibatch 25k, epochs 2, ent_coef 0.005 (0.01 until ~315M), lr 3e-4 (policy+critic), gamma 0.99 (default), standardize_returns True, 1v1 self-play.
- Observation: DefaultObs (92) + pad vision (20) = 112 (pad_vision_obs.py: 4 nearest available pads, car frame: forward, right, distance, big, present). Checkpoints before ~258M have 92 inputs; graft.py widened the 258M checkpoint with zero weights (originals in data/checkpoints/pre-graft). evaluate.py slices obs for old bots automatically.
- STAGE switch in train.py (make_rewards). Rewards are NOT saved in checkpoints, so the network carries over between stages.

CURRENT: STAGE 10 from ~411M (see STAGE 10 below; stage 9 ran ~389-411M). STAGE 8 history (started at ~299M):
- Rewards: Shot 100, Power touch 25 (flip bonus 0.5), Ball to goal ZS 12, Aligned approach 3, Speed to ball 0.5, In air 0.15, Goal 20, Save 60, Boost pickup 40, Pad guidance 15. (ZS 6 from the relaunch at ~334M, see below.)
- Episode starts: kickoff 40% / chase-back defense drill 20% / front-on defense drill 20% / shot drill 10% / fast strike drill 10%.
- Why stage 8 exists: probe_bot.py on the 289M bot showed the CRITIC values a full tank highly (+17% of the value spread, ~10x a 2000 uu push upfield) but the POLICY doesn't steer onto pads (pad left vs right changes steer by 0.02 on a -1..+1 scale). Diagnosis: credit assignment. The pickup reward arrives after the fact, buried in Ball to goal's per-step swings (it was 61% of reward). Fix: Pad guidance (per-step reward for closing in on the nearest pad when low on boost; locked target; can't be farmed) + Ball to goal ZS 20 -> 12 (less noise).
- How to judge stage 8:
  1. ~5M steps in: probe_bot.py steering difference should rise from 0.02 (the direct test).
  2. ~10-15M: big/small pads per minute up (were ~1.4 / ~8.2), boost at hit up (~12.7), empty tank % down (~73%).
  3. Guardrail: saves (~1.6/min) and goals conceded. If saves drop >10%, Ball to goal ZS back to 16.
  4. ~15M: evaluate.py newest vs 289131302 (60 games, sampled actions).
- Stage 8 result at ~315M: ball skills best of v3 (powershots ~0.31, on target ~22%, saves ~1.9/min, line-up 25 deg). Boost habits unchanged (big pads 1.46/min, empty tank 73%). Probe of 315034264: critic boost value +22%, pad steering difference only 0.036, policy very random (entropy 3.88 of 4.50, top move 8%, steer L/S/R 36/34/29%). Pad order bug ruled out. (304032930 was corrupted by a crash right after saving; moved to data/checkpoints/broken.)
- ~315M: ent_coef 0.01 -> 0.005 (stage 8 rewards unchanged). Judge at ~330M: entropy drifting down, pad steering > 0.036, pads/min up; guardrail powershots ~0.31 and saves ~1.9 must not drop >10% (else back to 0.01). If pads still don't move, stop chasing boost and go to flip-for-speed.
- ent_coef 0.005 judged ALONE 317.8-333.5M (the ZS edit came after that relaunch): entropy 3.905 -> 3.62 (still sliding), clip 0.058 -> ~0.09, hits 22.9 -> 25.0, saves 1.94 -> 2.08, powershots 0.297 -> ~0.32, flips 75.7 -> ~78, on target 22.2 -> ~21.3, big pads 1.43 -> 1.55 (highest yet), empty tank 73.2 -> 72.3. Probe 333536452: top move 8% -> 12%, ball influence 0.36 -> 0.47, pad steering 0.036 -> 0.039 (no change). Verdict: keep 0.005 (sharper, small gains everywhere); randomness wasn't the pad blocker.
- ~334M: Ball to goal ZS 12 -> 6 (next single change). Evidence: scripted head-to-head (padchaser vs chaser, signed per-car rewards, gamma 0.99 returns): ZS was ~64% of return variance at 12; at 6 it is ~43%, return std ~94 -> ~65, pad rewards' share ~13% -> ~25%. Padchaser still out-earns chaser by ~+280/min (incentive OK). Judge at ~350M: pads, empty tank, probe steering > 0.04. Guardrail: saves ~2.0/min, goals conceded; if worse >10%, ZS back to 12. Watch clip (~0.09): if > ~0.15, lower lr.
- ZS 6 result at ~350M (17M steps, relaunch 333.5M): best single change of v3. 330-333 -> 342-351: powershots 0.33 -> ~0.44, on target 21.1 -> ~23.3, car speed at hit 1,532 -> ~1,567, ball speed 1,986 -> ~2,025, line-up 26.0 -> ~23.5 deg, saves 2.06 -> ~2.36 (+15%). Boost habits still flat (big pads 1.54 -> ~1.58, small 8.65 -> ~9.3, empty tank 72.6 -> ~71.7) and wasted boost 11.8% -> ~14.8%. Pattern: every ZS cut (20 -> 12 -> 6) gave big ball-skill gains; 7 boost attempts barely moved pads. Next: confirm with evaluate.py (newest vs 289131302), then consider ZS 6 -> 3 as the next noise cut.
- evaluate.py 342.5M vs 289131302 (60 games, sampled): 77.5% (42W 9D 9L, 95% range 68-87%, ~+215 Elo). Goals/game 4.8 vs 2.7, powershots/game 3.17 vs 0.22, on target 24.1% vs 14.9%, car speed at hit 1,596 vs 1,477, line-up 22 vs 25 deg; even on both sides. Pads 1.57 vs 1.41 big/min, empty tank 75% vs 76% (boost habits still flat). Stage 8 + ent_coef 0.005 + ZS 6 = biggest real gain of v3.
- ZS 3 checked and REJECTED for now: Power touch pays hard hits in ANY direction (up to ~30 for fast + flip), and only ZS (plus Goal -20) punishes hitting toward your own goal. RocketSim test (400 hard 3000 uu/s hits toward own half, 4 s, gamma 0.99): raw ZS sum ~-5.7, own goal 19%. Net for such a hit: ZS 12 = -42, ZS 6 = -8, ZS 3 = +9 (rewarded!). ZS below ~5 needs Power touch to ignore hits toward your own goal first. Next noise cut instead: remove Pad guidance.
- ~389M plateau (since ~368M). evaluate.py 388742540 vs 342537444 (60 games, sampled): 52.5% (26W 11D 23L, range 41-64%) = no clear real-play gain. Newer bot: powershots/game 2.05 vs 1.32, big pads 1.66 vs 1.41, empty tank 73 vs 76%, but mid-flip 74.6 vs 81.6% and car speed at hit 1,485 vs 1,515 (same slip as in the logs). Plan: 1) remove Pad guidance, 2) Power touch ignores hits toward own goal, 3) flip-for-speed; watch clip (~0.095, lr 2e-4 if > 0.12).

STAGE 9 (ACTIVE from the next relaunch after ~389M; STAGE = 8 restores stage 8) = stage 8 + Air touch 60
- Raul: keep boost grabbing (Pad guidance stays). Problem he saw: the bot waits on the ground for high balls.
- Baseline 388.7M (scratchpad air_baseline.py, training env, sampled, 60 game min; same definitions as the new printout line
  "air play: ..."): air hits 7.8% of hits (car airborne + ball > 190 uu), ball height at hit 124 uu, high balls 9.1/game-min,
  taken in the air before landing 26.6%. 93% of all hits already have the car airborne (flips), so "car in the air" alone means nothing.
  A car on the ground reaches ball height <= ~184 uu (99th pct 180).
- AirTouchReward (rewards.py): per touch = height (0 at <=190, 1 at >=500) x impulse (/1500) x direction (1 upfield, 0.5 sideways,
  0 toward own goal) x car airborne; only each car's FIRST air touch per "ball up" (ball must come back below 190 first).
- Evidence: in real bot play it adds 0.07-0.17% of return variance at weights 40-80 (noise is not the limit). Rejected variant
  "time until landing": 79% of its pay went to ground-reach touches. Scripted (test_rewards 9): chaser earns 0, hopper (jumps
  constantly) earns 0 and collapses (0.7 hits/min), jumper earns it (10-15% air hits). Head-to-head jumper vs chaser 3x40 min:
  goals 61-69 (even), jumper +5..+22 Shot, Air touch 0.2-0.3% of variance. Weight 60: a top air strike ~ one average hit's
  Shot + Power touch (~66), so it pulls without outweighing outcomes.
- Judge at ~15M steps after the switch: air taken % 26.6 -> >= 32, air hits % and ball height at hit up. Guardrails: powershots
  >= ~0.43, saves >= ~2.35, on target >= ~22%, clip < 0.12. Then evaluate.py vs 388742540 (60 games).
  Air stats flat -> Air touch 60 -> 100. Air up but eval <= 50% (over-committing) -> 30 or back to stage 8.
- Also: test_rewards.py steer sign is now found by physics (the old touch-count test was random and sometimes broke a run);
  new drivers jumper/hopper; summarize_log.py has air columns.

STAGE 9 RESULT at ~404M (15M steps, relaunches 388.7M and 390.1M): harmless but weak. Taken in the air ~28.8 -> ~30%,
  air hits 7.75 -> peak 10.6 -> ~8%, ball height at hit ~126-131, Air touch ~0.2-0.3% of reward. Powershots ~0.5, saves ~2.7-2.9
  (best), pads ~1.70. 400M milestone kept (400143744).
- Why: going early paid only ~6-7 per Air touch (most early touches are low and soft) against return swings of ~100.
- High-ball drill (drills.py HighBallDrillMutator) built and TESTED, not used: 404M bot took the drill's ball in the air only 15%,
  paid air touches per car-min 1.02 vs 0.94 normal. Chances aren't the bottleneck (~9 high balls/min); pay per early touch is.
- STAGE 10 (ACTIVE from the relaunch after ~411M; STAGE = 9 restores stage 9) = stage 9 + Early touch 45 (designed at 30) (rewards.py EarlyTouchReward): the FIRST touch on a
  high ball (went above 250 uu untouched) before it lands (> 110 uu), any height, pays direction x (0.3 + 0.7 x impulse).
  Same definition as the "taken in the air" stat. On the 404M bot: pays 1.07 touches per car-min, avg 0.74 (x45 = ~33 per touch,
  ~5x Air touch), adds ~2.3-2.7% of return variance (1.3% at 30). Scripted: idle/random/hopper 0, liner 0.9, chaser 12.5, jumper 14.6 per min.
  Head-to-head crude jumper vs chaser: goals 20-26 and 15-30, and the stage 10 totals still favour the chaser (-43, -123), so the
  reward doesn't make badly-timed jumping profitable; outcomes still decide.
- Miss cost (scratchpad whiff_cost.py, 411M bot, 120 game min, stage 10 rewards, next 10 s): success 175.6, miss 98.7, no try 114.7;
  goal conceded within 5 s 0% / 2.7% / 2.5%; success rate when trying 22.7%. Break-even success rate: stage 9 ~29% (so waiting was
  the better deal), Early 30 ~21%, Early 45 ~18%. Raul chose 45. Re-test at 45: liner 1.0, chaser 18.8, jumper 23.1, hopper 0 per min;
  crude jumper vs chaser goals 20-32, totals -82 (bad jumping still doesn't pay). Don't reward attempts (brainless) or remove the miss
  cost (it teaches when to go).
- Judge stage 10 at ~15M: taken in the air 30 -> >= 36%, air hits % up. Guardrails: powershots >= ~0.45, saves >= ~2.5,
  on target >= ~23%, clip < 0.12; then evaluate.py vs 388742540 or the 400M milestone. Flat -> try the drill (more reps for a bot that now tries), or Early 45 -> 60;
  saves/goals conceded worse (over-committing) -> back to stage 9.

HISTORY (what was tried; don't repeat blindly)
- Stage 0 (tutorial rewards) learned nothing; stage 1 touch warm-up fixed it (hits 0.7 -> ~20/min).
- Stage 3 (~44-130M): Shot/Power touch/ZS. Stage 4 (~130-160M): + Save 40, Aligned approach.
- Stage 5 (~170-188M): Power touch paying only arrival speed: no speed gain, fewer flips/powershots. Reverted.
- Stage 6 (~188-236M): + Boost pickup 20 -> 40, + boost route drill 30%: boost habits didn't move.
- Stage 7 (~236-299M): + defense drills, Save 60, Boost pickup 40 -> 80 (~280M): no clear real-match gain (251M vs 235.9M = 50.8%).
- Pad vision added ~258M: the bot started looking (weights grew 0 -> ~0.5) but didn't act on it.
- evaluate.py results BEFORE 2026-12-10 used deterministic actions: every kickoff spawn replayed identically, so win rates were inflated (e.g. "78%" became 50.8% with sampling) and the blue/orange gap was an artifact. Sampled is now the default.

LESSONS LEARNED
- Goal rewards on a random bot = noise; start with touch/approach rewards.
- Per-step contact rewards get farmed (dribbling); touch rewards must scale with hit impulse.
- Always-on rewards can outweigh rare ones; the training printout shows reward SIZES (absolute values), not net.
- A bigger reward can't teach a skill whose feedback is delayed and noisy; give per-step guidance and/or cut noise. Diagnose with probe_bot.py before changing rewards.
- Scripted mirror tests (both cars same driver) hide zero-sum costs; use head-to-head scripts to check whether a behaviour actually wins.
- Change one thing at a time (or one diagnosis at a time); judge over 10-20M steps; test new rewards with test_rewards.py first.

FILES
- train.py: STAGE, make_rewards(stage) -> [(name, fn, weight)], build_env (episode-start mix), learner settings, graft call.
- rewards.py: all rewards + helpers (shot_info, hit_setup, save_value, goal_threat). Newest: SaveReward, BoostPickupReward (sqrt), PadGuidanceReward.
- drills.py: RandomMutator, BallChaseDrill (stage 1), ShotDrill (+fast strike), BoostRouteDrill (unused), CounterAttackDrill (chase-back / front_on).
- reward_logging.py: reward breakdown + hit/save/boost-economy stats in the training printout.
- pad_vision_obs.py, graft.py: pad vision and zero-weight grafting.
- summarize_log.py: log trend table (--bucket N, --all). test_rewards.py: scripted drivers per stage (idle, random, chaser, slowchase, liner, grabber, padchaser, circle, duel...).
- milestones.py: keeps the first checkpoint after every 100M steps in data/checkpoints/milestones/bot-v3 forever (hooked into learner.save in train.py). 300032502 copied; 100M/200M of v3 were already deleted.
- evaluate.py: head-to-head matches (--a --b --games 60; ~11 min). watch_match.py: watch two checkpoints in RLViser. probe_bot.py: what a checkpoint believes (critic boost value, pad-vision influence, pad steering test).
- Useful checkpoints: bot-v3/289131302 (last before stage 8), 251027088, 235925382, 159517026 (stage 4 end); bot-v2/181023198 (common opponent); yardstick/bot-v3-64704650.

IDEAS QUEUED (after stage 8 is judged)
- Flip for speed: the bot drives where a front flip would be faster. Add a stat first (flips away from the ball), then try raising Speed to ball (0.5) or per-step guidance like pad guidance.
- If everything stays flat: lower ent_coef (0.01 -> 0.005; entropy has sat at ~3.8 for 150M steps) or Ball to goal ZS further.
- Later: play the bot in the real game via RLBot (needs "Launch without Anti-Cheat").

OTHER CHATS
- Log analysis chat, random questions chat, "talking to the bot" chat (probes/evaluations; read-only on config). The config chat makes the changes.

HOW I LIKE TO BE HELPED
- Explain what each terminal/Git command does and why.
- I'm a visual learner and an RL beginner: one small idea at a time, plain words, diagrams/tables, a quiz after each topic.
- Be honest and tell me when my expectations are unrealistic.
- Where something might fail (especially from China), say so and give a fallback.
- At the end of a study day, remind me to commit and push; schedule a review of concepts about a week later.
