"""Evaluation yardstick: play 1v1 matches between two saved bots and report who is stronger.

In self-play the bot always plays itself, so goals and zero-sum rewards can't show whether
it got better. This script pits two frozen checkpoints against each other instead.

Run from C:\\Users\\Raul\\rl-bot with the venv:
    .\\venv\\Scripts\\python.exe evaluate.py --a data/checkpoints/bot-v3/68705234 --b data/checkpoints/bot-v2/181023198 --games 20

What one "game" is here (a normal Rocket League match):
  - 5 minutes of game time (--minutes), kickoff at the start and after every goal.
  - Same environment as train.py: DefaultObs, LookupTableAction held for 8 ticks, RocketSim.
  - Kickoffs only (no shooting drills). If nobody touches the ball for 30 s, it's a new kickoff.
  - More goals wins; equal goals is a draw (counted as half a win).
  - Bot A plays blue in even games and orange in odd games, so neither side has an advantage.

It never touches training: it only READS PPO_POLICY.pt, runs on the CPU by default with a
couple of threads, and uses one process unless you ask for more with --workers.
"""
import argparse
import math
import os
import time

import numpy as np
from rlgym.rocket_league.common_values import BOOST_LOCATIONS

TICK_SKIP = 8                  # same as train.py: each action is held for 8 physics ticks
STEPS_PER_SECOND = 120 / TICK_SKIP   # 15 decisions per second of game time
NO_TOUCH_SECONDS = 30          # same as train.py (stages 0 and 3)
# Same "hit" definition as reward_logging.py, so the numbers match the training printout.
HIT_MIN_IMPULSE = 500.0
SUPERSONIC = 2200.0       # uu/s: boosting at this speed adds nothing (same as reward_logging.py)
POWERSHOT_SPEED = 3000.0


# ---------------------------------------------------------------------------
# Loading a policy
# ---------------------------------------------------------------------------
def load_policy(folder, device):
    """Loads PPO_POLICY.pt from a checkpoint folder.

    The layer sizes are read from the saved weights themselves, so a 512x512 bot (v2) and a
    2048/2048/1024/1024 bot (v3) both load without you having to say which is which.
    """
    import torch
    from rlgym_ppo.ppo.discrete_policy import DiscreteFF

    path = os.path.join(folder, "PPO_POLICY.pt")
    if not os.path.isfile(path):
        raise SystemExit(f"No PPO_POLICY.pt in {folder!r}. Pass a checkpoint folder such as "
                         f"data/checkpoints/bot-v3/68705234")
    state_dict = torch.load(path, map_location=device)
    # Keys look like model.0.weight, model.2.weight, ... (odd indices are the ReLUs).
    linear = sorted((int(k.split(".")[1]), v.shape) for k, v in state_dict.items()
                    if k.endswith(".weight"))
    input_size = linear[0][1][1]
    n_actions = linear[-1][1][0]
    hidden = tuple(shape[0] for _, shape in linear[:-1])
    policy = DiscreteFF(input_size, n_actions, hidden, device)
    policy.load_state_dict(state_dict)
    policy.eval()
    return policy, input_size, hidden


# ---------------------------------------------------------------------------
# The environment (copied from train.py's build_env, minus rewards and drills)
# ---------------------------------------------------------------------------
def build_eval_env(renderer=None):
    from rlgym.api import RLGym, RewardFunction
    from rlgym.rocket_league import common_values
    from rlgym.rocket_league.action_parsers import LookupTableAction, RepeatAction
    from rlgym.rocket_league.done_conditions import GoalCondition, NoTouchTimeoutCondition
    from rlgym.rocket_league.obs_builders import DefaultObs
    from pad_vision_obs import PadVisionObs   # + nearest boost pads (see pad_vision_obs.py)
    from rlgym.rocket_league.sim import RocketSimEngine
    from rlgym.rocket_league.state_mutators import (FixedTeamSizeMutator, KickoffMutator,
                                                    MutatorSequence)

    class NoReward(RewardFunction):
        """RLGym needs a reward function; evaluation doesn't use rewards."""
        def reset(self, agents, initial_state, shared_info):
            pass

        def get_rewards(self, agents, state, is_terminated, is_truncated, shared_info):
            return {agent: 0.0 for agent in agents}

    return RLGym(
        state_mutator=MutatorSequence(FixedTeamSizeMutator(blue_size=1, orange_size=1),
                                      KickoffMutator()),
        obs_builder=PadVisionObs(DefaultObs(zero_padding=1,
                               pos_coef=np.asarray([1 / common_values.SIDE_WALL_X,
                                                    1 / common_values.BACK_NET_Y,
                                                    1 / common_values.CEILING_Z]),
                               ang_coef=1 / np.pi,
                               lin_vel_coef=1 / common_values.CAR_MAX_SPEED,
                               ang_vel_coef=1 / common_values.CAR_MAX_ANG_VEL,
                               boost_coef=1 / 100.0)),
        action_parser=RepeatAction(LookupTableAction(), repeats=TICK_SKIP),
        reward_fn=NoReward(),
        transition_engine=RocketSimEngine(),
        renderer=renderer,   # None = no picture (normal evaluation); see watch_match.py
        # A goal ends the "episode"; we then start a new kickoff and keep the match clock running.
        termination_cond=GoalCondition(),
        truncation_cond=NoTouchTimeoutCondition(timeout_seconds=NO_TOUCH_SECONDS),
    )


# ---------------------------------------------------------------------------
# Playing games
# ---------------------------------------------------------------------------
def pick_action(policy, obs, stochastic):
    import torch
    # Bots from before pad vision (~258M) have 92 inputs: they read only the first 92 numbers,
    # which are exactly the old observation (pad vision is appended at the end).
    obs = np.asarray(obs)[:policy.model[0].in_features]
    with torch.no_grad():
        action, _ = policy.get_action(obs, deterministic=not stochastic)
    return np.array([int(np.asarray(action).ravel()[0])])


def new_side_stats():
    return {"goals": 0, "hits": 0, "speed_sum": 0.0, "on_target": 0, "powershots": 0,
            "car_speed_sum": 0.0, "lineup_sum": 0.0, "flips": 0, "saves": 0, "boost_sum": 0.0,
            # boost economy (same rules as reward_logging.py)
            "b_collected": 0.0, "b_used": 0.0, "b_wasted": 0.0, "empty_steps": 0,
            "big_pads": 0, "small_pads": 0, "steps": 0,
            # goals scored soon after a kickoff (a repeatable kickoff trick shows up here)
            "kickoff_goals_5s": 0, "kickoff_goals_10s": 0, "goals_as_blue": 0, "goals_as_orange": 0}


def play_games(a_folder, b_folder, game_indices, minutes, stochastic, device, threads, seed,
               verbose):
    """Plays the games in game_indices; returns one result dict per game."""
    import random
    import torch
    from rewards import hit_setup, save_value, shot_info  # same tests the training printout uses

    torch.set_num_threads(threads)
    policies = {"A": load_policy(a_folder, device)[0], "B": load_policy(b_folder, device)[0]}
    env = build_eval_env()
    total_steps = int(minutes * 60 * STEPS_PER_SECOND)
    results = []
    for g in game_indices:
        random.seed(seed + g)   # kickoff positions are random; seeding makes runs repeatable
        np.random.seed(seed + g)
        a_is_blue = (g % 2 == 0)
        side_of = {"blue-0": "A" if a_is_blue else "B", "orange-0": "B" if a_is_blue else "A"}
        stats = {"A": new_side_stats(), "B": new_side_stats()}
        start = time.time()

        obs = env.reset()
        steps_since_kickoff = 0
        prev_ball_vel = env.state.ball.linear_velocity.copy()
        prev_ball_pos = env.state.ball.position.copy()
        prev_boost = {a: float(c.boost_amount) for a, c in env.state.cars.items()}
        prev_pad_timers = np.array(env.state.boost_pad_timers, dtype=float)
        prev_cars = {a: (c.physics.position.copy(), c.physics.linear_velocity.copy())
                     for a, c in env.state.cars.items()}
        for _ in range(total_steps):
            actions = {agent: pick_action(policies[side_of[agent]], obs[agent], stochastic)
                       for agent in obs}
            obs, _, terminated, truncated = env.step(actions)
            state = env.state
            steps_since_kickoff += 1

            # Boost economy: collected / used / used while already supersonic / empty tank / pads.
            for agent, car in state.cars.items():
                s = stats[side_of[agent]]
                s["steps"] += 1
                change = float(car.boost_amount) - prev_boost[agent]
                if change > 0:
                    s["b_collected"] += change
                elif change < 0:
                    s["b_used"] += -change
                    if np.linalg.norm(prev_cars[agent][1]) >= SUPERSONIC:
                        s["b_wasted"] += -change
                if car.boost_amount < 1:
                    s["empty_steps"] += 1
            timers = np.array(state.boost_pad_timers, dtype=float)
            for i in np.nonzero((prev_pad_timers == 0) & (timers > 0))[0]:   # pad just taken
                taker = min(state.cars, key=lambda a: np.linalg.norm(
                    state.cars[a].physics.position[:2] - np.asarray(BOOST_LOCATIONS[i][:2])))
                stats[side_of[taker]]["big_pads" if timers[i] > 5 else "small_pads"] += 1
            prev_pad_timers = timers

            # Saves: same rule as reward_logging.py (stopped a ball heading into your own goal).
            if not state.goal_scored:
                for agent, car in state.cars.items():
                    if car.ball_touches > 0 and save_value(prev_ball_pos, prev_ball_vel, state.ball.position,
                                                           state.ball.linear_velocity, car.is_orange) > 0:
                        stats[side_of[agent]]["saves"] += 1
            # Hits: same rule as reward_logging.py (a touch that changes ball velocity >= 500 uu/s).
            impulse = float(np.linalg.norm(state.ball.linear_velocity - prev_ball_vel))
            if impulse >= HIT_MIN_IMPULSE:
                for agent, car in state.cars.items():
                    if car.ball_touches > 0:
                        speed, _, _, on_target = shot_info(state.ball,
                                                           attacks_orange_goal=not car.is_orange)
                        s = stats[side_of[agent]]
                        s["hits"] += 1
                        s["speed_sum"] += speed
                        s["on_target"] += int(on_target)
                        s["powershots"] += int(on_target and speed >= POWERSHOT_SPEED)
                        # The powershot steps, measured the same way as the training printout.
                        car_pos, car_vel = prev_cars[agent]
                        car_speed, lineup_deg, flipping = hit_setup(
                            car_pos, car_vel, prev_ball_pos, car.is_flipping, not car.is_orange)
                        s["car_speed_sum"] += car_speed
                        s["lineup_sum"] += lineup_deg
                        s["flips"] += int(flipping)
                        s["boost_sum"] += prev_boost[agent]   # boost on arrival (0-100)
            prev_ball_vel = state.ball.linear_velocity.copy()
            prev_ball_pos = state.ball.position.copy()
            prev_boost = {a: float(c.boost_amount) for a, c in state.cars.items()}
            prev_cars = {a: (c.physics.position.copy(), c.physics.linear_velocity.copy())
                         for a, c in state.cars.items()}

            if any(terminated.values()) or any(truncated.values()):
                if state.goal_scored:
                    scorer = "blue-0" if state.scoring_team == 0 else "orange-0"
                    s = stats[side_of[scorer]]
                    s["goals"] += 1
                    s["goals_as_blue" if scorer == "blue-0" else "goals_as_orange"] += 1
                    s["kickoff_goals_5s"] += int(steps_since_kickoff <= 5 * STEPS_PER_SECOND)
                    s["kickoff_goals_10s"] += int(steps_since_kickoff <= 10 * STEPS_PER_SECOND)
                obs = env.reset()   # kickoff again; the match clock keeps running
                steps_since_kickoff = 0
                prev_ball_vel = env.state.ball.linear_velocity.copy()
                prev_ball_pos = env.state.ball.position.copy()
                prev_boost = {a: float(c.boost_amount) for a, c in env.state.cars.items()}
                prev_pad_timers = np.array(env.state.boost_pad_timers, dtype=float)
                prev_cars = {a: (c.physics.position.copy(), c.physics.linear_velocity.copy())
                             for a, c in env.state.cars.items()}

        ga, gb = stats["A"]["goals"], stats["B"]["goals"]
        if verbose:
            print(f"  game {g + 1:>3}: A ({'blue' if a_is_blue else 'orange'}) {ga} - {gb} B"
                  f"   ({time.time() - start:.0f} s)", flush=True)
        results.append(stats)
    env.close()
    return results


def _worker(args):
    return play_games(*args)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def report(results, a_folder, b_folder, a_info, b_info, minutes):
    n = len(results)
    wins = sum(r["A"]["goals"] > r["B"]["goals"] for r in results)
    losses = sum(r["A"]["goals"] < r["B"]["goals"] for r in results)
    draws = n - wins - losses
    scores = np.array([1.0 if r["A"]["goals"] > r["B"]["goals"] else
                       0.0 if r["A"]["goals"] < r["B"]["goals"] else 0.5 for r in results])
    p = float(scores.mean())
    # 95% range: 1.96 standard errors. With few games this is rough, and that's the point:
    # it tells you whether you need more games before believing the number.
    se = float(scores.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.5
    lo, hi = max(0.0, p - 1.96 * se), min(1.0, p + 1.96 * se)

    def elo(s):
        s = min(max(s, 0.01), 0.99)
        return -400 * math.log10(1 / s - 1)

    print()
    print("=" * 64)
    print(f"A: {a_folder}  (layers {a_info})")
    print(f"B: {b_folder}  (layers {b_info})")
    print(f"{n} games of {minutes:g} min each")
    print("-" * 64)
    print(f"A wins {wins}, draws {draws}, loses {losses}")
    print(f"A win rate (draw = half): {100 * p:.1f}%   95% range: {100 * lo:.0f}% - {100 * hi:.0f}%")
    print(f"  ~ Elo difference A - B: {elo(p):+.0f}  (range {elo(lo):+.0f} to {elo(hi):+.0f})")
    if lo > 0.5:
        print("  -> A is stronger (the whole range is above 50%).")
    elif hi < 0.5:
        print("  -> B is stronger (the whole range is below 50%).")
    else:
        print("  -> Not clear yet: the range includes 50%. Play more games to be sure.")
    print("-" * 64)
    print(f"{'':<28}{'A':>12}{'B':>12}")
    for label, fn in [
        ("Goals per game", lambda s: f"{sum(r[s]['goals'] for r in results) / n:.2f}"),
        # Sides alternate every game, so each bot plays blue in half the games.
        ("  as blue (per blue game)", lambda s: f"{sum(r[s]['goals_as_blue'] for r in results) / (n / 2):.2f}"),
        ("  as orange (per orange game)", lambda s: f"{sum(r[s]['goals_as_orange'] for r in results) / (n / 2):.2f}"),
        ("  within 5 s of kickoff", lambda s: _ratio(results, s, "kickoff_goals_5s", "goals", "{:.0%}")),
        ("  within 10 s of kickoff", lambda s: _ratio(results, s, "kickoff_goals_10s", "goals", "{:.0%}")),
        ("Hits per game", lambda s: f"{sum(r[s]['hits'] for r in results) / n:.1f}"),
        ("Avg ball speed after hit", lambda s: _ratio(results, s, "speed_sum", "hits", "{:.0f}")),
        ("On target % of hits", lambda s: _ratio(results, s, "on_target", "hits", "{:.1%}")),
        ("Powershots per game", lambda s: f"{sum(r[s]['powershots'] for r in results) / n:.2f}"),
        ("Saves per game", lambda s: f"{sum(r[s]['saves'] for r in results) / n:.2f}"),
        # The steps before a powershot (0 deg = car, ball and goal in a straight line):
        ("Line-up angle at hit (deg)", lambda s: _ratio(results, s, "lineup_sum", "hits", "{:.0f}")),
        ("Car speed at hit", lambda s: _ratio(results, s, "car_speed_sum", "hits", "{:.0f}")),
        ("Mid-flip % of hits", lambda s: _ratio(results, s, "flips", "hits", "{:.1%}")),
        ("Boost at hit (0-100)", lambda s: _ratio(results, s, "boost_sum", "hits", "{:.0f}")),
        # Boost economy, per game minute (15 steps per second -> 900 steps per minute):
        ("Boost collected / min", lambda s: _per_min(results, s, "b_collected")),
        ("Boost used / min", lambda s: _per_min(results, s, "b_used")),
        ("  wasted (supersonic) %", lambda s: _ratio(results, s, "b_wasted", "b_used", "{:.0%}")),
        ("Big pads / min", lambda s: _per_min(results, s, "big_pads", "{:.2f}")),
        ("Small pads / min", lambda s: _per_min(results, s, "small_pads", "{:.2f}")),
        ("Empty tank % of time", lambda s: _ratio(results, s, "empty_steps", "steps", "{:.0%}")),
    ]:
        print(f"{label:<28}{fn('A'):>12}{fn('B'):>12}")
    print("=" * 64)


def _per_min(results, side, key, fmt="{:.0f}"):
    steps = sum(r[side]["steps"] for r in results)
    return fmt.format(sum(r[side][key] for r in results) * 900 / steps) if steps else "-"


def _ratio(results, side, num, den, fmt):
    d = sum(r[side][den] for r in results)
    return fmt.format(sum(r[side][num] for r in results) / d) if d else "-"


def main():
    parser = argparse.ArgumentParser(description="Play 1v1 matches between two saved bots.")
    parser.add_argument("--a", required=True, help="checkpoint folder of bot A")
    parser.add_argument("--b", required=True, help="checkpoint folder of bot B")
    parser.add_argument("--games", type=int, default=20, help="number of matches (default 20)")
    parser.add_argument("--minutes", type=float, default=5.0,
                        help="game time per match (default 5, a normal Rocket League match)")
    # Sampled actions are the default (since ~258M): with --deterministic every kickoff from the
    # same spawn replays identically, so "60 games" are really a few scripts repeated and the
    # blue/orange split is an artifact. Sampling is also how the bot plays in training.
    parser.add_argument("--deterministic", dest="stochastic", action="store_false",
                        help="always take the bot's top choice instead of sampling "
                             "(games become repeatable scripts; not recommended for win rates)")
    parser.add_argument("--workers", type=int, default=1,
                        help="processes to run in parallel (default 1, to leave CPU for training)")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads per process (default 2)")
    parser.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    parser.add_argument("--seed", type=int, default=0, help="change it to get different kickoffs")
    args = parser.parse_args()

    _, _, a_info = load_policy(args.a, "cpu")
    _, _, b_info = load_policy(args.b, "cpu")
    print(f"A = {args.a}  layers {a_info}")
    print(f"B = {args.b}  layers {b_info}")
    print(f"Playing {args.games} games of {args.minutes:g} min "
          f"({'stochastic' if args.stochastic else 'deterministic'} actions, "
          f"{args.workers} process(es))...", flush=True)

    start = time.time()
    games = list(range(args.games))
    common = (args.minutes, args.stochastic, args.device, args.threads, args.seed)
    if args.workers <= 1:
        results = play_games(args.a, args.b, games, *common, True)
    else:
        import multiprocessing as mp
        chunks = [games[i::args.workers] for i in range(args.workers)]
        with mp.Pool(args.workers) as pool:
            parts = pool.map(_worker, [(args.a, args.b, c, *common, True) for c in chunks if c])
        results = [r for part in parts for r in part]
    print(f"Done in {time.time() - start:.0f} s.")
    report(results, args.a, args.b, a_info, b_info, args.minutes)


if __name__ == "__main__":
    # Needed on Windows: worker processes re-import this file.
    main()
