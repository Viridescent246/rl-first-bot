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

CURRENT: STAGE 11 (live since the 452.5M relaunch; Shot lift 120 -> 180 from the ~469M relaunch) = stage 10 + Shot lift 180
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

NEXT PLANNED (Raul approved the plan, not yet built): STAGE 12 = stage 11 with a speed-aware flip bonus in Power touch: 0.5 at car speed <= 1600, fading linearly to 0 at >= 2000 (stage 5 removed it everywhere and lost flips + powershots; slow-car flips DO add power). Plus a printout stat "fast flips %" (mid-flip share of hits with car speed >= 1600; ~88% now). Test first: test_rewards.py 12, noise in real play, h2h. Goals (~15M): fast flips <= 75%, lifted >= 28%, air shot% >= 7.5, on target >= 26. Roll back if powershots -10%, ball speed -50, mid-flip < 70, saves < 2.5, taken in the air < 32.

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

IDEAS QUEUED (one at a time, after stage 11 is judged)
- Shot height rung 2: pay by how high on-target shots cross the goal line (upper third best), once lift is a habit.
- ShotReward measures aim in 3D toward the goal centre, so a rising shot from far looks slightly "off target" (~-4% at 12 deg). Aim in 2D if lift stalls.
- If air play keeps rising: try the high-ball drill for more reps.
- Power touch: stop paying hard hits toward your own goal (closes the hole; would allow ZS below 6).
- Flip for speed: mid-flip slipped 82 -> ~78% around 370-390M; add a stat first (flips while far from the ball), then guidance.
- clip ~0.10 and rising: lr 3e-4 -> 2e-4 if it passes 0.12.
- Later: play the bot in the real game via RLBot (needs "Launch without Anti-Cheat"); hard-coded speedflip kickoff.

OTHER CHATS (shared notes folder: C:\Users\Raul\AppData\Local\Claude-Data\claude_pzs8sxrjxfjjc\side-session-notes\local_aaca6fd0-b5dd-4ed3-9298-e644647f65dc)
- Log analysis chat (reads training_log trends, writes log-analysis-*.md there), random questions chat, "talking to the bot" chat (probe_bot / evaluate / watch_match; read-only on config). The config chat makes the changes.

HOW I LIKE TO BE HELPED
- Explain what each terminal/Git command does and why.
- I'm a visual learner and an RL beginner: one small idea at a time, plain words, diagrams/tables, a quiz after each topic.
- Be honest and tell me when my expectations are unrealistic.
- Where something might fail (especially from China), say so and give a fallback.
- At the end of a study day, remind me to commit and push; schedule a review of concepts about a week later.
