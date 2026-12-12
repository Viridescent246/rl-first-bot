"""Train a 1v1 Rocket League bot with RLGym v2 + RLGym-PPO.

Run from C:\\Users\\Raul\\rl-bot with the venv active:
    python train.py

While it runs, press these keys in the PowerShell window:
    p = pause (any key resumes)
    c = save a checkpoint now
    q = save a checkpoint and quit
Running it again later resumes from the newest checkpoint in data/checkpoints.
"""
import numpy as np

WATCH = False  # True = show one of the games live in RLViser (needs rlviser.exe in this folder)
# Which reward set to train with (see make_rewards below). Changing it keeps the network:
# quit with q, edit this number, start again, and it resumes from the newest checkpoint.
#   0 = official RLGym tutorial starter rewards (fresh bot).
#   1 = warm-up: find and touch the ball (fresh bot). Move on at ~10+ hits per game minute.
#   3 = powershots (the v2 stage-3 rewards).
#   4 = powershot steps + defence: stage 3 plus Aligned approach and Save (from ~124M).
#   5 = stage 4 with Power touch paying only for arrival speed (~170-188M; didn't help).
#   6 = stage 4 + Boost pickup (~188-236M; + boost route drill from ~219M, didn't help).
#   7 = stage 6 + Save 60 + defense drills, no boost drill (~236-289M; Boost pickup 80 from ~280M).
#   8 = stage 7 + Pad guidance, Ball to goal ZS 20 -> 12 (from ~289M; ZS 6 from ~334M).
#   9 = stage 8 + Air touch: meet the ball in the air instead of waiting for it to land (from ~389M).
#  10 = stage 9 + Early touch: stepping stone, first to a high ball before it lands (from ~416.5M).
#  11 = stage 10 + Shot lift: stepping stone toward high shots that are hard to save (from ~436M).
#  12 = stage 11 with Power touch's flip bonus fading out between car speed 1600 and 2000
#       (504.7-522.2M; FAILED: powershots -30%, fast flips only 84 -> 80%, lift flat; eval a wash).
#  13 = stage 11 rewards + bounce drill 20% (defense drills 20/20 -> 10/10): finish bouncing balls (504.7-535.4M).
#  14 = stage 13 with half the bounce drill MESSY (bounces from different angles) (from ~535.4M).
#  15 = stage 14 + Chip: stepping stone, chip the ball over the opponent (553.1-601.6M).
#  16 = stage 15 rewards; drills: chip-defense 10%, messy bounce 15 -> 5% (from ~601.6M).
STAGE = 16
# Games simulated in parallel. 15 measured ~35% faster than 12 on this laptop.
# 32 left only ~1 GB of memory free (each process loads PyTorch's GPU libraries) and once
# failed with "paging file is too small"; trying 28. Compare "Overall Steps per Second".
N_PROC = 24


# Stage 8 boost weights (~289M). Pad guidance: a full approach onto a pad with an empty tank pays
# up to this much in total (see PadGuidanceReward). Boost pickup 80 -> 40: guidance now does the
# steering, and in scripted tests pickup 80 + guidance tilted net reward 2x toward pad-grabbing.
# Head-to-head, a pad-grabbing script out-scored a plain chaser (10-6), so pads ARE worth it.
PAD_GUIDANCE_WEIGHT = 15.0
BOOST_PICKUP_WEIGHT_S8 = 40.0
# Stage 9: the most one air touch can pay (a hard strike at >= 500 uu height, heading upfield).
AIR_TOUCH_WEIGHT = 60.0
# Stage 10: the most one "first to a high ball before it lands" touch can pay (a real strike, upfield).
# 30 -> 45 before launch (Raul): measured at 411M, a miss costs ~16 vs not trying and a success gains ~+61;
# break-even success rate is ~29% in stage 9, ~21% at 30, ~18% at 45 (the bot succeeds ~23% when it tries).
EARLY_TOUCH_WEIGHT = 45.0
# Stage 11: the most one lifted shot can pay (a 4000 uu/s strike rising >= 15 deg into the goal mouth).
# Real lifted shots pay ~0.15 of that (median launch 6 deg, power ~0.5), so at 120 a paid shot earns ~18
# (Air touch failed at ~6-7 per touch, Early touch works at ~33), adding ~1.9% of return variance
# (analysis/lift_noise.py at 435.5M: 0.41% at 30, 1.39% at 90). Scripted drivers can't farm it.
# ~469M: 120 -> 180 (Raul). 120 worked but slowly (452.5-469M: lifted 21.4 -> 24.6%, launch 5.9 -> 6.9 deg,
# on-target in the air 4.7 -> 5.3%) with every guardrail improving (on target 27%, powershots ~0.55).
# At the 468.6M bot: ~29 per lifted shot, 3.9% of return variance (120: 2.4%, 240: 5.5% = too loud).
# If on target drops > 2 points or clip passes 0.12, go back to 120.
SHOT_LIFT_WEIGHT = 180.0
# Stage 12: car speeds (uu/s) where Power touch's flip bonus starts fading and where it reaches 0.
FLIP_FADE_START = 1600.0
FLIP_FADE_END = 2000.0
# Stage 13: share of episodes starting in the bounce drill (Raul: 20%, taken from the two defense drills).
BOUNCE_DRILL_SHARE = 0.20
# Stage 14: how much of the bounce drill uses the MESSY variant (bounces from different angles, ~535M).
# ~553M: 0.10 -> 0.15 (Raul), taken from the rolling shot drill (SHOT_DRILL_SHARE 0.10 -> 0.05): the bot's
# rolling finish is already its best skill and real games give plenty of rolling shots. Clean bounce stays 10%.
MESSY_BOUNCE_SHARE = 0.15
SHOT_DRILL_SHARE = 0.05
# Stage 15: the most one chip over the opponent can pay (a real strike clearing the opponent at 330-700 uu).
CHIP_WEIGHT = 60.0
# Stage 16: chip-defense drill share, taken from the messy bounce drill (15% -> MESSY_BOUNCE_SHARE_S16).
CHIP_DEFENSE_SHARE = 0.10
MESSY_BOUNCE_SHARE_S16 = 0.05


def make_rewards(stage):
    """Returns [(name, reward function, weight), ...] for a training stage.

    The name is printed in the reward breakdown, so names and rewards can't get out of order.
    """
    from rlgym.rocket_league.reward_functions import GoalReward
    from rewards import (AirTouchReward, AlignedApproachReward, EarlyTouchReward, BallToGoalReward, InAirReward, NewTouchReward,
                         BoostPickupReward, ChipReward, PadGuidanceReward, PowerTouchReward, SaveReward, ShotLiftReward,
                         ShotReward, SpeedTowardBallReward, StrongTouchReward,
                         ZeroSumBallToGoalReward)
    if stage == 0:
        # The official RLGym v2 "Training an Agent" tutorial rewards (rlgym.org), which it
        # adapts from Zealan's guide; the starting point it gives for a new bot. Weights are
        # exactly as written there (only their ratios matter: standardize_returns rescales).
        # BallToGoalReward = the tutorial's VelocityBallToGoalReward (same formula).
        return [
            ("In air", InAirReward(), 0.002),
            ("Speed to ball", SpeedTowardBallReward(), 0.01),
            ("Ball to goal", BallToGoalReward(), 0.1),
            ("Goal", GoalReward(), 10.0),
        ]
    if stage == 1:
        # A fresh bot touches the ball ~once a minute, so the impulse-scaled hit rewards pay
        # ~nothing and ball-to-goal/goals are noise (lesson 1). Pay for reaching the ball instead.
        # Weights checked with test_rewards.py: a scripted chaser earns ~3x a random bot,
        # and an idle car earns ~nothing. Face ball was tried at 0.3 and removed: an idle car
        # facing the ball at kickoff earned more from it than the chaser earned from touches.
        return [
            ("New touch", NewTouchReward(), 50.0),         # any touch, once per ~0.5 s
            ("Speed to ball", SpeedTowardBallReward(), 1.5),  # up to 1.5/step driving at the ball
            ("Strong touch", StrongTouchReward(), 5.0),    # harder touches pay a bit more
            # 0.15 -> 0.05 here: random button-mashing is in the air ~85% of the time, so at
            # 0.15 jumping paid a fresh bot as much as driving at the ball.
            ("In air", InAirReward(), 0.05),               # keep jumping, barely
        ]
    if stage == 3:
        return [
            # Raised 20 -> 60: ball-to-goal pays ~150 for moving the ball 3000 uu however slowly,
            # so at 20 a powershot only earned ~20% more than a slow push. At 60 it's ~70% more.
            # v3 at ~44M steps: 60 -> 100, so hard aimed shots stand out more against
            # ball-to-goal. Before the change (43-44M): ball speed 1,529, on target 8.5%.
            ("Shot", ShotReward(), 100.0),              # hard + accurate (up to 200 on target)
            # 20 -> 40: at 20 a fast flip-in hit earned only a quarter of a good shot.
            # If "on target %" drops by more than ~3 points, lower this back toward 20-30.
            ("Power touch", PowerTouchReward(), 40.0),  # arrive fast + flip in (up to 60/touch)
            ("Ball to goal ZS", ZeroSumBallToGoalReward(), 20.0),  # ball the right way (+/-)
            ("Strong touch", StrongTouchReward(), 5.0),  # Shot covers good hits now
            # Speed-to-ball 2 -> 1 and face-ball removed: they paid ~15/s for hovering near the ball.
            ("Speed to ball", SpeedTowardBallReward(), 1.0),
            ("In air", InAirReward(), 0.15),
            ("Goal", GoalReward(), 20.0),               # +20 scoring, -20 conceding
        ]
    if stage == 4:
        # Stage 3 revised from the powershot STEP stats at ~97M (line-up 34-37 deg, car speed
        # ~1,600, mid-flip ~78%): flipping is learned, lining up is the weak step.
        # ~124M: real matches showed the bot winning by spam-hitting (more hits, worse aim), so
        # Save was added too: in self-play, better saves stop weak pushes from scoring, which
        # leaves hard, accurate shots as what still pays.
        return [
            ("Shot", ShotReward(), 100.0),              # unchanged: the result we want
            ("Power touch", PowerTouchReward(), 25.0),  # 40 -> 25: flip-in already ~78% of hits
            ("Ball to goal ZS", ZeroSumBallToGoalReward(), 20.0),  # unchanged
            # NEW: approach from behind the ball (step 1). Pays 0 standing still, so no parking.
            ("Aligned approach", AlignedApproachReward(), 3.0),
            ("Speed to ball", SpeedTowardBallReward(), 0.5),  # 1 -> 0.5: aligned approach takes over
            ("In air", InAirReward(), 0.15),
            ("Goal", GoalReward(), 20.0),
            # NEW: stop a ball heading into your goal (0..1 by shot speed). If the bot starts
            # hanging back in goal waiting for saves, lower this toward 20.
            ("Save", SaveReward(), 40.0),
            # Strong touch removed: ~1% of the reward, and Shot/Power touch cover hard hits.
        ]
    if stage == 5:
        # Stage 4 + one change, from real matches at ~160M: car speed at hit flat (~1,530 training,
        # ~1,615 real games) = the weakest powershot step; mid-flip already ~80%+ of hits.
        # Power touch: 25 with flip bonus -> 40 with NO flip bonus, so it pays purely for arriving
        # fast. If mid-flip falls below ~60%, give it back a flip bonus of 0.25.
        return [
            ("Shot", ShotReward(), 100.0),
            ("Power touch", PowerTouchReward(flip_bonus=0.0), 40.0),  # arrive fast (was 25 + flip)
            ("Ball to goal ZS", ZeroSumBallToGoalReward(), 20.0),
            ("Aligned approach", AlignedApproachReward(), 3.0),
            ("Speed to ball", SpeedTowardBallReward(), 0.5),
            ("In air", InAirReward(), 0.15),
            ("Goal", GoalReward(), 20.0),
            ("Save", SaveReward(), 40.0),
        ]
    if stage == 6:
        # ~188M: stage 5 (Power touch paying only arrival speed) did NOT raise arrival speed
        # (~1,505 uu/s) and cost flips (80% -> 70%) and powershots (-16%). The new boost stat
        # showed why: the bot reaches the ball with ~10/100 boost, nothing left to accelerate.
        # So: stage 4's rewards (Power touch back to 25 + flip bonus) + ONE new reward.
        return [
            ("Shot", ShotReward(), 100.0),
            ("Power touch", PowerTouchReward(), 25.0),  # back to stage 4 (flip bonus 0.5)
            ("Ball to goal ZS", ZeroSumBallToGoalReward(), 20.0),
            ("Aligned approach", AlignedApproachReward(), 3.0),
            ("Speed to ball", SpeedTowardBallReward(), 0.5),
            ("In air", InAirReward(), 0.15),
            ("Goal", GoalReward(), 20.0),
            ("Save", SaveReward(), 40.0),
            # NEW: refuel when low (big pad from empty = 40, small pad from empty = 14).
            # ~206M: 20 -> 40. At 20 nothing moved in ~20M steps (boost at hit ~10, empty tank
            # 77% of the time, ~1.3 big pads/min at 201.9M). If the bot starts ignoring the ball
            # to collect pads (hits/min and saves drop), lower toward 25.
            ("Boost pickup", BoostPickupReward(), 40.0),
        ]
    if stage == 7:
        # ~236M: real matches showed the bot wins by placement + control (235.9M beat 159.5M 91%,
        # on target 22%, 0 powershots). Play into it: defense drills (see build_env) so the
        # defence learns to stop controlled attacks and the attack has to find new ways.
        # Same as stage 6 except Save 40 -> 60 (saves were < 1% of all reward).
        return [
            ("Shot", ShotReward(), 100.0),
            ("Power touch", PowerTouchReward(), 25.0),
            ("Ball to goal ZS", ZeroSumBallToGoalReward(), 20.0),
            ("Aligned approach", AlignedApproachReward(), 3.0),
            ("Speed to ball", SpeedTowardBallReward(), 0.5),
            ("In air", InAirReward(), 0.15),
            ("Goal", GoalReward(), 20.0),
            ("Save", SaveReward(), 60.0),
            # ~280M: 40 -> 80. Before pad vision (~258M) louder didn't help: the bot couldn't see
            # pads. With pad vision its pad weights grew 0 -> ~0.5 (it looks) but pads/min barely
            # moved (big ~1.4, empty tank ~73%, boost at hit ~12.7), and Boost pickup was only 4%
            # of reward. If hits/min (~23) or saves (~1.6) drop >10%, go back to 60.
            ("Boost pickup", BoostPickupReward(), 80.0),
        ]
    if stage == 8:
        # ~289M "full rethink". A probe (probe_bot.py) showed the bot's critic already values a
        # full tank highly, but its steering ignores pads right next to it: the pickup reward
        # comes too late and is buried in Ball to goal's per-step swings. So:
        #   + Pad guidance: pays every step for closing in on a nearby pad when low on boost.
        #   - Ball to goal ZS 20 -> 12: it was ~61% of all reward and swings +/- every step,
        #     drowning the feedback for every fine skill (pads, flips, hard hits).
        # Watch saves and goals conceded: ZS also rewards keeping the ball away from your goal.
        # ~334M: ZS 12 -> 6 (after ent_coef 0.01 -> 0.005 ran alone 318-334M; one diagnosis:
        # fine skills are drowned by noise + randomness). 20 -> 12 gave the best ball skills of
        # v3 (powershots ~0.31, on target ~22%, saves ~1.9) but pads didn't move. A scripted
        # head-to-head showed ZS is still ~64% of the swings in future reward, while one steering
        # decision toward a pad is worth ~1-2 against swings of ~94.
        # If saves (~1.9/min) drop >10% or goals conceded rise, go back to 12.
        return [
            ("Shot", ShotReward(), 100.0),
            ("Power touch", PowerTouchReward(), 25.0),
            ("Ball to goal ZS", ZeroSumBallToGoalReward(), 6.0),
            ("Aligned approach", AlignedApproachReward(), 3.0),
            ("Speed to ball", SpeedTowardBallReward(), 0.5),
            ("In air", InAirReward(), 0.15),
            ("Goal", GoalReward(), 20.0),
            ("Save", SaveReward(), 60.0),
            ("Boost pickup", BoostPickupReward(), BOOST_PICKUP_WEIGHT_S8),
            ("Pad guidance", PadGuidanceReward(), PAD_GUIDANCE_WEIGHT),
        ]
    if stage == 9:
        # ~389M: the bot waits on the ground for high balls (73% landed before anyone touched them,
        # only 3.9% of hits above ground reach), handing the opponent the first touch.
        # Air touch pays only for a real touch in the air (no "brainless" jumping), only the first
        # one per car each time the ball goes up, and never for knocking it toward your own goal.
        # Everything else is exactly stage 8, so stage 8 can be restored by setting STAGE = 8.
        return make_rewards(8) + [("Air touch", AirTouchReward(), AIR_TOUCH_WEIGHT)]
    if stage == 10:
        # ~404M: stage 9 for 15M steps barely moved the habit (high balls taken before landing
        # ~27% -> ~30%, air hits back to ~8%). Going early paid only ~6-7 per touch (most early
        # touches are low and soft) against return swings of ~100. A high-ball drill was tested
        # and didn't help (the bot took the drill's ball in the air only 15% of the time).
        # Early touch is the stepping stone: it pays the habit itself (first to a high ball, before
        # it lands, at any height), ~33 per touch (weight 45) on touches the bot ALREADY makes
        # (~1 per car-min), adding ~2.3% of return variance. Air touch still pays extra for meeting it higher.
        return make_rewards(9) + [("Early touch", EarlyTouchReward(), EARLY_TOUCH_WEIGHT)]
    if stage == 11:
        # ~436M: stage 10 kept (eval 435.5M vs 416.5M: 57.5%, goals 3.97 vs 3.07). Raul saw the shots
        # are all rolling: median launch ~3 deg, 96.5% of on-target shots bounce before the line and
        # score 18%, the few that arrive in the air scored ~59% (analysis/shot_height.py).
        # Shot lift is the first rung: pay lift on shots into the goal mouth (see ShotLiftReward).
        return make_rewards(10) + [("Shot lift", ShotLiftReward(), SHOT_LIFT_WEIGHT)]
    if stage == 12:
        # ~505M: stage 11 lifted shots only slowly (lifted 21 -> 26%). At car speed >= 1600 the bot
        # flips into 88% of hits, yet there a flip adds little ball speed (+145 at 1600-1800, +66 at
        # 1800-2000, -125 above 2000) and no-flip hits arrive in the air ~2x as often
        # (analysis/shot_height.py at 504.7M). So the flip bonus fades out between 1600 and 2000.
        # Everything else is exactly stage 11, so STAGE = 11 restores it.
        return [(name, PowerTouchReward(flip_fade=(FLIP_FADE_START, FLIP_FADE_END)), weight)
                if name == "Power touch" else (name, fn, weight)
                for name, fn, weight in make_rewards(11)]
    if stage == 13:
        # ~505M: stage 12 failed and was rolled back to 504.7M. Same rewards as stage 11; the change is
        # the bounce drill (see build_env and drills.BounceDrillMutator). analysis/setup_check.py: the bot
        # can't finish bouncing balls in games (powershot 0.6% vs 5.3% rolling), but given a good bounce
        # in the drill it scores more than off a rolling ball (43% vs 32% within 10 s).
        return make_rewards(11)
    if stage == 14:
        # ~535M: stage 13 kept (eval 535.4M vs 504.7M: 65%, Elo +108), but real-game bounce finishing didn't
        # improve: the clean drill's bounces were already easy. Same rewards; half the bounce drill becomes
        # the messy variant (ball heading any way, shooter 25-110 deg off the line, same space).
        return make_rewards(11)
    if stage == 15:
        # ~553M: Raul, playing the bot himself, chips it over the bot for a free goal every time (chip_test.py:
        # the bot concedes 88% of chips). His plan: teach the bot to CHIP, so self-play makes the other side
        # learn to defend chips. chip_rate.py at 553.1M: chips are 3.7% of hits with the opponent in front
        # (0.25 per car-min) and score 16% vs 7%. Chip is the stepping stone; drills as stage 14.
        return make_rewards(14) + [("Chip", ChipReward(), CHIP_WEIGHT)]
    if stage == 16:
        # ~601.6M: stage 15 kept (eval 601.6M vs 553.1M: 69.2%, Elo +140; chips 3.7 -> 6.8% of chances) but chip
        # DEFENSE didn't follow (chip_test.py: conceded 85.8 -> 91.2%). Same rewards; the change is the drill mix:
        # chip-defense drill 10% (direct reps), taken from the messy bounce drill (15 -> 5%: no gain in ~66M steps).
        return make_rewards(15)
    raise ValueError(f"No reward set for STAGE = {stage}")


def build_env():
    # Imports live inside the function because every worker process calls it.
    from rlgym.api import RLGym
    from rlgym.rocket_league.action_parsers import LookupTableAction, RepeatAction
    from rlgym.rocket_league.done_conditions import (AnyCondition, GoalCondition,
                                                     NoTouchTimeoutCondition, TimeoutCondition)
    from rlgym.rocket_league.obs_builders import DefaultObs
    from pad_vision_obs import PadVisionObs   # + nearest boost pads (see pad_vision_obs.py)
    from rlgym.rocket_league.sim import RocketSimEngine
    from rlgym.rocket_league.state_mutators import (FixedTeamSizeMutator, KickoffMutator,
                                                    MutatorSequence)
    from rlgym.rocket_league import common_values
    from rlgym_ppo.util import RLGymV2GymWrapper
    from drills import (BallChaseDrillMutator, BounceDrillMutator, BoostRouteDrillMutator, ChipDefenseDrillMutator,
                        CounterAttackDrillMutator, RandomMutator, ShotDrillMutator)
    from reward_logging import LoggedCombinedReward

    tick_skip = 8  # each chosen action is held for 8 physics ticks (1/15 s)

    # How each episode starts: one car per team, then ONE of these (see drills.py).
    if STAGE == 1:
        # Warm-up: mostly start near the ball so a fresh bot actually touches it.
        starts = RandomMutator((KickoffMutator(), 0.25), (BallChaseDrillMutator(), 0.45),
                               (ShotDrillMutator(), 0.15), (ShotDrillMutator(fast=True), 0.15))
        no_touch_seconds = 10   # nobody touched it for 10 s: start over near the ball
    elif STAGE >= 13:
        # ~505M: + bounce drill (finish a bouncing ball with space), taken from the defense drills.
        # The bounce drill's other car defends a bouncing shot, so some defense practice remains.
        # If saves drop below ~3.0 at ~5M steps, go back to bounce 10% / defense 15 + 15.
        #   kickoff 40% | chase-back 10% | front-on 10% | shooting 10% | strike 10% | bounce 20%
        # Stage 14: the bounce share splits into clean and messy (MESSY_BOUNCE_SHARE) bounces.
        #   535-553M: kickoff 40% | chase-back 10% | front-on 10% | shooting 10% | strike 10% | bounce 10% | messy 10%
        #   from 553M: kickoff 40% | chase-back 10% | front-on 10% | shooting  5% | strike 10% | bounce 10% | messy 15%
        defense = (0.40 - BOUNCE_DRILL_SHARE) / 2
        #   from 601.6M (stage 16): ... | shooting  5% | strike 10% | bounce 10% | messy  5% | chip defense 10%
        chip_def = 0.0
        if STAGE >= 16:
            messy, clean, shot, chip_def = MESSY_BOUNCE_SHARE_S16, 0.10, SHOT_DRILL_SHARE, CHIP_DEFENSE_SHARE
        elif STAGE >= 14:
            messy, clean, shot = MESSY_BOUNCE_SHARE, 0.10, SHOT_DRILL_SHARE
        else:
            messy, clean, shot = 0.0, BOUNCE_DRILL_SHARE, 0.10
        starts = RandomMutator((ChipDefenseDrillMutator(), chip_def), (KickoffMutator(), 0.40),
                               (CounterAttackDrillMutator(front_on=False), defense),
                               (CounterAttackDrillMutator(front_on=True), defense),
                               (ShotDrillMutator(), shot), (ShotDrillMutator(fast=True), 0.10),
                               (BounceDrillMutator(), clean),
                               (BounceDrillMutator(messy=True), messy))
        no_touch_seconds = 30
    elif STAGE >= 7:
        # ~236M: defend the controlled attack. Kickoffs stay 40% because real matches start
        # from a kickoff (drill episodes are short, so kickoff play is more of the TIME than 40%).
        #   kickoff 40% | chase-back 20% | front-on 20% | shooting drill 10% | strike drill 10%
        starts = RandomMutator((KickoffMutator(), 0.40),
                               (CounterAttackDrillMutator(front_on=False), 0.20),
                               (CounterAttackDrillMutator(front_on=True), 0.20),
                               (ShotDrillMutator(), 0.10), (ShotDrillMutator(fast=True), 0.10))
        no_touch_seconds = 30
    else:
        # v3 ~100M: kickoff 40 -> 50% (drills 30/30 -> 25/25). Real matches (evaluate.py) showed
        # ~0 powershots: the strike drill hands over speed + line-up the bot rarely builds itself.
        # ~219M: + boost route drill at 30% (Boost pickup reward alone, 20 then 40, didn't change
        # the habit: tank empty ~75% of the time). Kickoffs keep the largest share.
        #   kickoff 45% | boost route 30% | shooting drill 12.5% | fast "strike" drill 12.5%
        # Plan: after ~10-15M steps, if boost at hit has risen, drop the boost drill to ~15%
        # (back toward kickoff 50 / 17.5 / 17.5) so real-game habits stay in charge.
        starts = RandomMutator((KickoffMutator(), 0.45), (BoostRouteDrillMutator(), 0.30),
                               (ShotDrillMutator(), 0.125), (ShotDrillMutator(fast=True), 0.125))
        no_touch_seconds = 30

    renderer = None
    if WATCH:
        from rlgym.rocket_league.rlviser import RLViserRenderer
        renderer = RLViserRenderer()

    env = RLGym(
        state_mutator=MutatorSequence(FixedTeamSizeMutator(blue_size=1, orange_size=1), starts),
        # What the bot "sees": positions, velocities, boost etc., scaled to small numbers.
        obs_builder=PadVisionObs(DefaultObs(zero_padding=1,
                               pos_coef=np.asarray([1 / common_values.SIDE_WALL_X,
                                                    1 / common_values.BACK_NET_Y,
                                                    1 / common_values.CEILING_Z]),
                               ang_coef=1 / np.pi,
                               lin_vel_coef=1 / common_values.CAR_MAX_SPEED,
                               ang_vel_coef=1 / common_values.CAR_MAX_ANG_VEL,
                               boost_coef=1 / 100.0)),
        # What the bot can do: pick one of 90 preset button combinations.
        action_parser=RepeatAction(LookupTableAction(), repeats=tick_skip),
        # Rewards for the current STAGE (see make_rewards at the top of this file).
        reward_fn=LoggedCombinedReward(*[(fn, weight) for _, fn, weight in make_rewards(STAGE)]),
        # The physics simulator.
        transition_engine=RocketSimEngine(),
        # Episode ends properly on a goal...
        termination_cond=GoalCondition(),
        # ...or gets cut short if nobody touches the ball for a while (10 s in stage 1, else 30 s),
        # or after 5 minutes.
        truncation_cond=AnyCondition(NoTouchTimeoutCondition(timeout_seconds=no_touch_seconds),
                                     TimeoutCondition(timeout_seconds=300)),
        # Only used when WATCH is True: sends game states to the RLViser window.
        renderer=renderer,
    )
    return RLGymV2GymWrapper(env)


if __name__ == "__main__":
    # On Windows this guard is required: worker processes re-import this file,
    # and without it each one would try to start its own training run.
    from rlgym_ppo import Learner
    from reward_logging import RewardBreakdownLogger

    # ~258M: pad vision made the observation 92 -> 112 numbers. Widen the newest checkpoint
    # with zero weights for the new inputs (graft.py) so the bot keeps everything it learned.
    # Does nothing once the checkpoint already has 112 inputs.
    from graft import graft_latest_if_needed
    from pad_vision_obs import PAD_VISION_SIZE
    graft_latest_if_needed("data/checkpoints/bot-v3", 92 + PAD_VISION_SIZE, "data/checkpoints/pre-graft")

    learner = Learner(
        build_env,
        n_proc=N_PROC,
        min_inference_size=max(1, int(round(N_PROC * 0.9))),
        # Prints the reward breakdown; names come from the same list as the rewards.
        metrics_logger=RewardBreakdownLogger([name for name, _, _ in make_rewards(STAGE)]),
        # Show game #1 in RLViser at real-time speed; the other games train at full speed.
        render=WATCH,
        render_delay=8 / 120,
        # Network size (v3, ~179M steps into v2): the official RLGym "Training an Agent" setup,
        # 4 layers of 2048/2048/1024/1024 for both networks (~25x bigger than v2's 512x512),
        # so the bot can learn the fine control powershots need. v2 is kept in /bot-v2.
        policy_layer_sizes=(2048, 2048, 1024, 1024),
        critic_layer_sizes=(2048, 2048, 1024, 1024),
        # How much experience per update (also the official settings):
        ts_per_iteration=100_000,
        exp_buffer_size=300_000,      # 2-3x the batch size
        ppo_batch_size=100_000,
        # Processed in chunks to fit the 8 GB GPU; same result as one big chunk.
        # If you get a CUDA "out of memory" error, halve this to 12_500.
        ppo_minibatch_size=25_000,
        ppo_epochs=2,
        # Bonus for staying random (keeps the bot trying new things). The guide calls 0.01 the
        # golden value for a fresh bot. ~315M: 0.01 -> 0.005. Entropy sat at ~3.8-3.9 of a max
        # 4.50 for 150M+ steps; probe_bot.py: top move only 8% likely, steer left/straight/right
        # 36/34/29%, pad steering difference just 0.036. Too random to show fine preferences.
        # Expect entropy to drift down. If powershots (~0.31) or saves (~1.9) drop >10%, or
        # entropy falls below ~3.0 quickly, go back to 0.01.
        ppo_ent_coef=0.005,
        # Fresh bot that can't score yet -> 2e-4 (Zealan's guide). Tune toward a clip
        # fraction of ~0.08: much lower -> raise, much higher or unstable -> lower.
        # v3 at ~82M: 2e-4 -> 3e-4. Clip fraction sat at ~0.05 and progress plateaued from
        # ~60M (on target flat ~14%). If clip goes above ~0.2 or stats get worse, go back to 2e-4.
        policy_lr=3e-4,
        critic_lr=3e-4,
        standardize_returns=True,
        standardize_obs=False,
        # Saving: every 1M steps into one fixed folder, data/checkpoints/bot (ignored by Git).
        # A fixed folder (no timestamp) makes "resume from latest" pick the newest checkpoint;
        # the timestamped default in rlgym-ppo 1.3.13 always reloaded the oldest run.
        # v3 = fresh run with the big network; checkpoints from a different network size
        # can't be loaded, so it starts at step 0 (v2 stays in /bot-v2, v1 in /bot).
        checkpoints_save_folder="data/checkpoints/bot-v3",
        add_unix_timestamp=False,
        save_every_ts=1_000_000,
        # Default keeps only the newest 5, which deleted checkpoints we wanted for evaluate.py.
        # 100 = the last 100M steps (~17 GB at ~174 MB each). Lower it if the disk fills up.
        n_checkpoints_to_keep=100,
        timestep_limit=1_000_000_000,
        # Weights & Biases graphs are off: wandb.ai can be slow or blocked from China.
        log_to_wandb=False,
    )
    # Keep the first checkpoint after every 100M steps forever (100M, 200M, 300M, ...) in
    # data/checkpoints/milestones/bot-v3; the 100 rolling checkpoints above get deleted.
    from milestones import keep_milestones
    keep_milestones(learner, "data/checkpoints/milestones/bot-v3")
    learner.learn()
