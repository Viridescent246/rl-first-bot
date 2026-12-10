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

CURRENT: STAGE 8 (started at ~299M)
- Rewards: Shot 100, Power touch 25 (flip bonus 0.5), Ball to goal ZS 12, Aligned approach 3, Speed to ball 0.5, In air 0.15, Goal 20, Save 60, Boost pickup 40, Pad guidance 15. (ZS 6 from ~320M, see below.)
- Episode starts: kickoff 40% / chase-back defense drill 20% / front-on defense drill 20% / shot drill 10% / fast strike drill 10%.
- Why stage 8 exists: probe_bot.py on the 289M bot showed the CRITIC values a full tank highly (+17% of the value spread, ~10x a 2000 uu push upfield) but the POLICY doesn't steer onto pads (pad left vs right changes steer by 0.02 on a -1..+1 scale). Diagnosis: credit assignment. The pickup reward arrives after the fact, buried in Ball to goal's per-step swings (it was 61% of reward). Fix: Pad guidance (per-step reward for closing in on the nearest pad when low on boost; locked target; can't be farmed) + Ball to goal ZS 20 -> 12 (less noise).
- How to judge stage 8:
  1. ~5M steps in: probe_bot.py steering difference should rise from 0.02 (the direct test).
  2. ~10-15M: big/small pads per minute up (were ~1.4 / ~8.2), boost at hit up (~12.7), empty tank % down (~73%).
  3. Guardrail: saves (~1.6/min) and goals conceded. If saves drop >10%, Ball to goal ZS back to 16.
  4. ~15M: evaluate.py newest vs 289131302 (60 games, sampled actions).
- Stage 8 result at ~315M: ball skills best of v3 (powershots ~0.31, on target ~22%, saves ~1.9/min, line-up 25 deg). Boost habits unchanged (big pads 1.46/min, empty tank 73%). Probe of 315034264: critic boost value +22%, pad steering difference only 0.036, policy very random (entropy 3.88 of 4.50, top move 8%, steer L/S/R 36/34/29%). Pad order bug ruled out. (304032930 was corrupted by a crash right after saving; moved to data/checkpoints/broken.)
- ~315M: ent_coef 0.01 -> 0.005 (stage 8 rewards unchanged). Judge at ~330M: entropy drifting down, pad steering > 0.036, pads/min up; guardrail powershots ~0.31 and saves ~1.9 must not drop >10% (else back to 0.01). If pads still don't move, stop chasing boost and go to flip-for-speed.
- ~320M (Raul's call, after only ~2.6M steps of ent_coef 0.005, entropy 3.91 -> 3.78): Ball to goal ZS 12 -> 6 too. Treated as ONE diagnosis (fine skills drowned by noise + randomness), so judge both together at ~335M. Evidence: scripted head-to-head (padchaser vs chaser, signed per-car rewards, gamma 0.99 returns): ZS was ~64% of return variance at 12; at 6 it is ~43%, return std ~94 -> ~65, pad rewards' share ~13% -> ~25%. Padchaser still out-earns chaser by ~+280/min (incentive OK). Guardrail: saves ~1.9/min, goals conceded; if worse >10%, ZS back to 12 first.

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
