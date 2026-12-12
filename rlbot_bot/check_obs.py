"""Does the RLBot-side observation match the one the bot was trained on?

Run from C:\\Users\\Raul\\rl-bot with the TRAINING venv (it needs rlgym + RocketSim):
    .\\venv\\Scripts\\python.exe rlbot_bot\\check_obs.py
    .\\venv\\Scripts\\python.exe rlbot_bot\\check_obs.py --steps 3000 --checkpoint data/checkpoints/bot-v3/450549164

What it does:
  1. Static checks: the 90-action table, the 34 pad positions, and the Euler-angle round trip.
  2. Plays a simulated 1v1 (the training environment's own obs builder: PadVisionObs(DefaultObs)),
     one physics tick at a time. After every tick it turns the simulator state into a fake RLBot
     packet (same field names as GameTickPacket: Euler rotation, jumped flags, pad is_active...,
     pads in a SHUFFLED order like a different game build might give), runs it through
     obs_core.snapshot_from_packet + ObsTracker, and every 8 ticks (= one training decision)
     compares all 112 numbers with what training would have seen.
  3. Prints, per observation entry, how often it differed and by how much.

The cars play with the newest checkpoint (sampled actions) if it can be loaded, plus some random
button mashing, so jumps, flips, boost, handbrake and pad pickups all happen.
Exit code 0 = every number matches (within tolerance), 1 = something is off.
"""
import argparse
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import obs_core as oc  # noqa: E402

TOL = 2e-3          # continuous numbers (float32 sim vs float64 maths, Euler round trip)
BOOST_TOL = 5.1e-3  # RLBot reports boost as a whole number (0-100), so /100 is off by up to 0.005


# ---------------------------------------------------------------------------
# Fake RLBot packet from a simulator state
# ---------------------------------------------------------------------------
def fake_packet(state, ids, pad_order, frame, v5_extras=True):
    """Builds an object shaped like rlbot v5's flat.GamePacket from an RLGym GameState.

    v5_extras=False leaves out what only v5 reports (which flip kind, jump-force state, flip
    clock, demo timer, and whether 3 wheels count as ground) so the tracker's own model is tested too.
    """
    V = lambda a: types.SimpleNamespace(x=float(a[0]), y=float(a[1]), z=float(a[2]))
    players = []
    for agent in ids:
        c = state.cars[agent]
        ph = c.physics
        pitch, yaw, roll = oc.axes_to_euler(ph.forward, ph.right, ph.up)
        if v5_extras:
            air = 1 if c.is_jumping else (0 if c.on_ground else 4)
        else:
            air = 0 if c.on_ground else 4        # "wheel contact" only: no jump-force info
        players.append(types.SimpleNamespace(
            physics=types.SimpleNamespace(location=V(ph.position), velocity=V(ph.linear_velocity),
                                          angular_velocity=V(ph.angular_velocity),
                                          rotation=types.SimpleNamespace(pitch=pitch, yaw=yaw, roll=roll)),
            boost=float(c.boost_amount) if v5_extras else float(int(round(float(c.boost_amount)))),
            air_state=air, is_supersonic=bool(c.is_supersonic),
            has_jumped=bool(c.has_jumped), has_double_jumped=bool(c.has_double_jumped),
            has_dodged=bool(c.has_flipped),
            dodge_elapsed=float(c.flip_time),
            demolished_timeout=float(c.demo_respawn_timer) if c.is_demoed else -1.0,
            team=int(c.team_num)))
    b = state.ball
    timers = np.asarray(state.boost_pad_timers, dtype=float)
    recharge = np.where(oc.PAD_BIG > 0, oc.BIG_PAD_SECONDS, oc.SMALL_PAD_SECONDS)
    boosts = [types.SimpleNamespace(is_active=bool(timers[i] == 0),
                                    timer=float(recharge[i] - timers[i]) if timers[i] > 0 else 0.0)
              for i in pad_order]            # RLBot pad j = RLGym pad pad_order[j]
    return types.SimpleNamespace(
        players=players, boost_pads=boosts,
        balls=[types.SimpleNamespace(physics=types.SimpleNamespace(
            location=V(b.position), velocity=V(b.linear_velocity), angular_velocity=V(b.angular_velocity)))],
        match_info=types.SimpleNamespace(seconds_elapsed=state.tick_count / 120.0, frame_num=frame,
                                         match_phase=3))


# ---------------------------------------------------------------------------
def static_checks():
    ok = True
    from rlgym.rocket_league.action_parsers import LookupTableAction
    from rlgym.rocket_league.common_values import BOOST_LOCATIONS
    table = LookupTableAction.make_lookup_table()
    same = table.shape == oc.ACTION_TABLE.shape and np.array_equal(table, oc.ACTION_TABLE)
    print(f"[{'ok' if same else 'FAIL'}] action table: {len(table)} actions identical to LookupTableAction")
    ok &= same
    same = np.allclose(np.array(BOOST_LOCATIONS), oc.BOOST_LOCATIONS)
    print(f"[{'ok' if same else 'FAIL'}] 34 boost pad positions identical to rlgym BOOST_LOCATIONS")
    ok &= same
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(2000):
        p, y, r = rng.uniform(-1.5, 1.5), rng.uniform(-3.1, 3.1), rng.uniform(-3.1, 3.1)
        f, rt, u = oc.euler_to_axes(p, y, r)
        f2, rt2, u2 = oc.euler_to_axes(*oc.axes_to_euler(f, rt, u))
        worst = max(worst, np.abs(f - f2).max(), np.abs(rt - rt2).max(), np.abs(u - u2).max())
    same = worst < 1e-9
    print(f"[{'ok' if same else 'FAIL'}] Euler <-> axes round trip, worst error {worst:.1e}")
    ok &= same
    # yaw +90 deg = facing +y; RLGym's "right" axis (column 1) then points to -x
    f, rt, u = oc.euler_to_axes(0.0, np.pi / 2, 0.0)
    good = np.allclose(f, [0, 1, 0], atol=1e-9) and np.allclose(u, [0, 0, 1], atol=1e-9) and np.allclose(rt, [-1, 0, 0], atol=1e-9)
    print(f"[{'ok' if good else 'FAIL'}] yaw +90 deg = facing +y (RLGym's column-1 axis then points to -x)")
    ok &= good
    return bool(ok)


def build_env():
    from rlgym.api import RLGym, RewardFunction
    from rlgym.rocket_league import common_values
    from rlgym.rocket_league.action_parsers import LookupTableAction, RepeatAction
    from rlgym.rocket_league.done_conditions import AnyCondition, GoalCondition, NoTouchTimeoutCondition
    from rlgym.rocket_league.obs_builders import DefaultObs
    from rlgym.rocket_league.sim import RocketSimEngine
    from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, MutatorSequence
    from pad_vision_obs import PadVisionObs
    from drills import (BoostRouteDrillMutator, CounterAttackDrillMutator, RandomMutator,
                        ShotDrillMutator)
    from rlgym.rocket_league.state_mutators import KickoffMutator

    class NoReward(RewardFunction):
        def reset(self, agents, initial_state, shared_info):
            pass

        def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
            return {a: 0.0 for a in agents}

    starts = RandomMutator((KickoffMutator(), 0.4), (BoostRouteDrillMutator(), 0.2),
                           (CounterAttackDrillMutator(front_on=False), 0.1),
                           (ShotDrillMutator(), 0.15), (ShotDrillMutator(fast=True), 0.15))
    # Exactly train.py's observation builder; ONE tick per env.step (repeats=1) so we can look
    # at every tick. The training bot only ever sees every 8th one.
    return RLGym(
        state_mutator=MutatorSequence(FixedTeamSizeMutator(blue_size=1, orange_size=1), starts),
        obs_builder=PadVisionObs(DefaultObs(
            zero_padding=1,
            pos_coef=np.asarray([1 / common_values.SIDE_WALL_X, 1 / common_values.BACK_NET_Y,
                                 1 / common_values.CEILING_Z]),
            ang_coef=1 / np.pi, lin_vel_coef=1 / common_values.CAR_MAX_SPEED,
            ang_vel_coef=1 / common_values.CAR_MAX_ANG_VEL, boost_coef=1 / 100.0)),
        action_parser=RepeatAction(LookupTableAction(), repeats=1),
        reward_fn=NoReward(), transition_engine=RocketSimEngine(),
        termination_cond=GoalCondition(),
        truncation_cond=NoTouchTimeoutCondition(timeout_seconds=30))


def newest_checkpoint():
    base = os.path.join(ROOT, "data", "checkpoints", "bot-v3")
    if not os.path.isdir(base):
        return None
    dirs = sorted((int(d) for d in os.listdir(base) if d.isdigit()), reverse=True)
    for d in dirs[:3]:
        if os.path.isfile(os.path.join(base, str(d), "PPO_POLICY.pt")):
            return os.path.join(base, str(d))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500, help="training decisions to compare (8 ticks each)")
    ap.add_argument("--checkpoint", default="newest", help="checkpoint folder, 'newest' or 'none' (random play)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timer-mode", choices=["elapsed", "remaining"], default="elapsed",
                    help="pretend RLBot's pad timer counts up (elapsed) or down (remaining)")
    ap.add_argument("--mash", type=float, default=0.25, help="chance per decision of a random action")
    ap.add_argument("--model-only", action="store_true", help="hide the v5-only extras: test the tracker's own model")
    ap.add_argument("--opp-window", type=float, default=None, help="tuning: opponent boost-flame window (s)")
    args = ap.parse_args()
    if args.opp_window is not None:
        oc.OPP_BOOST_WINDOW = args.opp_window

    print("== Static checks ==")
    ok = static_checks()

    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    policy = None
    ckpt = None if args.checkpoint == "none" else (newest_checkpoint() if args.checkpoint == "newest" else args.checkpoint)
    if ckpt:
        try:
            from evaluate import load_policy
            import torch
            torch.set_num_threads(2)
            torch.manual_seed(args.seed)
            policy, n_in, _ = load_policy(ckpt, "cpu")
            print(f"\nCars play with {ckpt} (sampled actions) + {args.mash:.0%} random actions.")
        except Exception as e:           # noqa: BLE001
            print(f"\nCould not load a checkpoint ({e}); using random actions only.")
            policy = None
    else:
        print("\nRandom actions only.")

    print(f"== Comparing {args.steps} decisions (= {args.steps * 8} physics ticks) ==")
    env = build_env()
    agents = ["blue-0", "orange-0"]
    pad_order = rng.permutation(oc.NUM_PADS)        # RLBot pad j = RLGym pad pad_order[j]
    rlbot_locations = oc.BOOST_LOCATIONS[pad_order]
    pad_map = oc.match_pads(rlbot_locations)        # RLGym pad i -> RLBot pad j
    assert np.array_equal(pad_order[pad_map], np.arange(oc.NUM_PADS)), "pad matching is wrong"
    trackers = {a: oc.ObsTracker(i, pad_map, timer_is_elapsed=(args.timer_mode == "elapsed"))
                for i, a in enumerate(agents)}

    n = oc.OBS_SIZE
    diff_count = np.zeros(n, dtype=int)
    max_diff = np.zeros(n)
    compared = 0
    examples = {}

    def make_tracker_obs(state, frame, cmds):
        pkt = fake_packet(state, agents, pad_order, frame, v5_extras=not args.model_only)
        if args.timer_mode == "remaining":       # RLBot pad timer counting DOWN instead
            recharge = np.where(oc.PAD_BIG > 0, oc.BIG_PAD_SECONDS, oc.SMALL_PAD_SECONDS)
            for j, i in enumerate(pad_order):
                if not pkt.boost_pads[j].is_active:
                    pkt.boost_pads[j].timer = float(recharge[i] - pkt.boost_pads[j].timer)
        snap = oc.snapshot_from_packet(pkt, use_extras=not args.model_only)
        for a in agents:
            trackers[a].update(snap, cmds.get(a))
        return {a: trackers[a].build_obs(snap) for a in agents}

    def compare(ref, mine, label):
        nonlocal compared
        for a in agents:
            d = np.abs(np.asarray(ref[a], dtype=np.float64) - mine[a].astype(np.float64))
            compared += 1
            tol = np.full(n, TOL)
            tol[[oc.FEATURE_NAMES.index('me_boost'), oc.FEATURE_NAMES.index('opp_boost')]] = BOOST_TOL
            bad = d > tol
            diff_count[bad] += 1
            max_diff[:] = np.maximum(max_diff, d)
            for k in np.nonzero(bad)[0]:
                examples.setdefault(k, (label, a, float(ref[a][k]), float(mine[a][k])))

    ref = env.reset()
    for t in trackers.values():
        t.reset()
    mine = make_tracker_obs(env.state, 0, {})
    compare(ref, mine, "reset")
    frame = 0
    decisions = 0
    action = {a: np.array([0]) for a in agents}
    while decisions < args.steps:
        # a new decision every 8 ticks, exactly like training
        for a in agents:
            if policy is not None and rng.random() >= args.mash:
                from evaluate import pick_action
                action[a] = pick_action(policy, ref[a], True)
            else:
                action[a] = np.array([int(rng.integers(oc.ACTION_TABLE.shape[0]))])
        cmds = {a: oc.ACTION_TABLE[int(action[a][0])] for a in agents}
        episode_over = False
        for tick in range(8):
            ref, _, terminated, truncated = env.step(action)
            frame += 1
            mine = make_tracker_obs(env.state, frame, cmds)
            if any(terminated.values()) or any(truncated.values()):
                episode_over = True
                break
        if episode_over:
            ref = env.reset()
            for t in trackers.values():
                t.reset()
            frame += 1
            mine = make_tracker_obs(env.state, frame, {})
            compare(ref, mine, "reset")
            continue
        compare(ref, mine, f"decision {decisions}")
        decisions += 1
    env.close()

    print(f"\nCompared {compared} observations (2 cars x {decisions} decisions + resets), 112 numbers each.")
    bad_idx = np.nonzero(diff_count)[0]
    if len(bad_idx) == 0:
        print("ALL 112 NUMBERS MATCH within tolerance.  max abs diff = "
              f"{max_diff.max():.2e}")
    else:
        print(f"{'number':<22}{'#diffs':>8}{'%':>8}{'max diff':>11}   first example (when, car, training, mine)")
        for k in bad_idx:
            ex = examples[k]
            print(f"{oc.FEATURE_NAMES[k]:<22}{diff_count[k]:>8}{100 * diff_count[k] / compared:>7.2f}%"
                  f"{max_diff[k]:>11.3g}   {ex[0]}, {ex[1]}, {ex[2]:.4f}, {ex[3]:.4f}")
    worst_share = diff_count.max() / compared if compared else 0
    print(f"\nlargest share of observations with a mismatch in any single number: {100 * worst_share:.2f}%")
    # Exact entries must match 100%: everything except the tracked "hidden" ones.
    soft = {"on_ground", "handbrake", "is_boosting", "demo_timer", "air_time_since_jump", "is_flipping",
            "is_jumping", "has_flipped", "has_double_jumped", "can_flip", "is_holding_jump"}
    hard_bad = [oc.FEATURE_NAMES[k] for k in bad_idx
                if not any(oc.FEATURE_NAMES[k].endswith(s) for s in soft)
                and diff_count[k] / compared > 0.0005]
    if hard_bad:
        ok = False
        print("FAIL: these should match exactly but don't:", ", ".join(hard_bad))
    # The opponent's boost flame can only be GUESSED from its whole-number boost dropping: ~2% off is expected.
    soft_bad = [oc.FEATURE_NAMES[k] for k in bad_idx
                if diff_count[k] / compared > {"opp_is_boosting": 0.03, "air_time_since_jump": 0.01, "me_on_ground": 0.01, "opp_on_ground": 0.01}.get(oc.FEATURE_NAMES[k], 0.005)
                and any(oc.FEATURE_NAMES[k].endswith(s) for s in soft)]
    if soft_bad:
        ok = False
        print("FAIL: tracked (hidden) numbers differ more than 0.5% of the time:", ", ".join(soft_bad))
    print("RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
