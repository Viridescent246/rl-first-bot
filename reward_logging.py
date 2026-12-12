"""Shows how much each reward contributes, printed above every iteration report.

LoggedCombinedReward works like RLGym's CombinedReward but remembers each part.
RewardBreakdownLogger sends those parts from the game processes to the main
process and prints the averages, so you can see what the bot is earning from.
"""
from typing import Any, Dict, List

import numpy as np
from rlgym.api import AgentID
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.reward_functions import CombinedReward
from rlgym_ppo.util import MetricsLogger

from rewards import (BALL_RADIUS, CHIP_CHANCE_DIST, chip_clearance, chip_height_over, goal_line_crossing,
                     hit_setup, launch_angle_deg, save_value, shot_info)
from rlgym.rocket_league.common_values import BACK_WALL_Y

HIT_MIN_IMPULSE = 500.0       # uu/s: a touch that changes the ball's velocity this much is a "hit"
POWERSHOT_LOG_SPEED = 3000.0  # uu/s: a hit this fast AND on target counts as a powershot
# contact steps, hits, sum of ball speed after hits, on-target hits, powershots,
# then the powershot STEPS per hit: sum of car speed, sum of line-up angle, mid-flip hits,
# then saves (touches that stopped a ball heading into your own goal),
# then the sum of boost (0-100) the car had just before each hit,
# then the BOOST ECONOMY, per car: boost collected, boost used, boost used while already
# supersonic (wasted: it adds no speed), steps on an empty tank, big pads taken, small pads taken,
# then AIR PLAY (~389M): air hits (car airborne, ball above ground reach), sum of ball height at hits,
# high balls taken in the air before landing, high balls that landed untouched,
# then SHOT HEIGHT (~436M): hits heading toward the opponent's goal line ("shots"), sum of their launch
# angle (deg), lifted shots (> LIFTED_DEG), on-target shots, on-target shots that reach the line in the air,
# then FAST FLIPS (~505M, stage 12): hits with car speed >= FAST_HIT_SPEED, and how many of those were mid-flip,
# then CHIPS (~553M, stage 15): chances (hit with the opponent in front within CHIP_CHANCE_DIST) and chips
# (the ball's path clears the opponent, the same test ChipReward pays)
N_SHOT_STATS = 29
LIFTED_DEG = 10.0             # a shot rising more steeply than this counts as "lifted"
FAST_HIT_SPEED = 1600.0       # uu/s: where stage 12 starts fading Power touch's flip bonus
AIR_HIT_Z = 190.0             # ball centre above this at a hit = out of reach from the ground (same as AirTouchReward)
HIGH_BALL_Z = 250.0           # a "high ball" starts when the ball goes above this untouched
BALL_LANDED_Z = 110.0         # ...and ends when touched, or when it comes back down below this (radius ~92)
_high_ball_open = False       # is a high ball in the air right now (not touched since it went up)?
SUPERSONIC = 2200.0            # uu/s: at this speed boosting adds nothing
_prev_pad_timers = None        # boost pad respawn timers last step (0 = pad available)
_prev_ball_vel = None          # ball velocity last step, to measure each touch's impulse
_prev_ball_pos = None          # ball position last step, for the line-up angle
_prev_cars = {}                # agent -> (car position, car velocity) last step
_prev_boost = {}               # agent -> boost amount (0-100) last step

# The latest reward parts in THIS game process. Each game runs in its own process,
# so a module-level variable is a safe place to hand the numbers to the logger.
# (GameState uses __slots__, so we can't attach extra attributes to it.)
_last_parts = None


def _remember(state):
    global _prev_ball_vel, _prev_ball_pos, _prev_cars, _prev_boost, _prev_pad_timers
    _prev_pad_timers = np.array(state.boost_pad_timers, dtype=float)
    _prev_ball_vel = state.ball.linear_velocity.copy()
    _prev_ball_pos = state.ball.position.copy()
    _prev_boost = {agent: float(car.boost_amount) for agent, car in state.cars.items()}
    _prev_cars = {agent: (car.physics.position.copy(), car.physics.linear_velocity.copy())
                  for agent, car in state.cars.items()}


class LoggedCombinedReward(CombinedReward):
    def reset(self, agents, initial_state, shared_info) -> None:
        global _high_ball_open
        _high_ball_open = False
        _remember(initial_state)
        super().reset(agents, initial_state, shared_info)

    def get_rewards(self, agents: List[AgentID], state: GameState, is_terminated: Dict[AgentID, bool],
                    is_truncated: Dict[AgentID, bool], shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        combined = {agent: 0.0 for agent in agents}
        # One slot per reward, then 1 if a goal was scored this step, then the shot stats.
        n = len(self.reward_fns)
        parts = np.zeros(n + 1 + N_SHOT_STATS, dtype=np.float32)
        for i, (reward_fn, weight) in enumerate(zip(self.reward_fns, self.weights)):
            rewards = reward_fn.get_rewards(agents, state, is_terminated, is_truncated, shared_info)
            for agent, reward in rewards.items():
                combined[agent] += reward * weight
                # Absolute value: zero-sum rewards (goals, zero-sum ball-to-goal) would
                # always average to exactly 0 in self-play, which hides how active they are.
                parts[i] += abs(reward * weight)
        if agents:
            parts[:n] /= len(agents)
        parts[n] = 1.0 if state.goal_scored else 0.0
        prev_vel = _prev_ball_vel if _prev_ball_vel is not None else state.ball.linear_velocity
        prev_ball_pos = _prev_ball_pos if _prev_ball_pos is not None else state.ball.position
        impulse = float(np.linalg.norm(state.ball.linear_velocity - prev_vel))
        for agent in agents:
            car = state.cars[agent]
            if car.ball_touches > 0:
                parts[n + 1] += 1                       # any contact step
                if not state.goal_scored and save_value(prev_ball_pos, prev_vel, state.ball.position,
                                                        state.ball.linear_velocity, car.is_orange) > 0:
                    parts[n + 9] += 1                   # a save
                if impulse >= HIT_MIN_IMPULSE:          # a real hit
                    attacks_orange = not car.is_orange
                    speed, _, _, on_target = shot_info(state.ball, attacks_orange_goal=attacks_orange)
                    parts[n + 2] += 1
                    parts[n + 3] += speed
                    parts[n + 4] += 1 if on_target else 0
                    parts[n + 5] += 1 if (on_target and speed >= POWERSHOT_LOG_SPEED) else 0
                    car_pos, car_vel = _prev_cars.get(agent, (car.physics.position, car.physics.linear_velocity))
                    car_speed, lineup_deg, flipping = hit_setup(car_pos, car_vel, prev_ball_pos,
                                                                car.is_flipping, attacks_orange)
                    parts[n + 6] += car_speed
                    parts[n + 7] += lineup_deg
                    parts[n + 8] += 1 if flipping else 0
                    s_dir = -1.0 if car.is_orange else 1.0
                    for other in state.cars.values():
                        if other.is_orange == car.is_orange:
                            continue
                        op = other.physics.position
                        if ((s_dir * BACK_WALL_Y - op[1]) * s_dir >= 0 and (op[1] - state.ball.position[1]) * s_dir > 0
                                and np.linalg.norm(op - state.ball.position) < CHIP_CHANCE_DIST):
                            parts[n + 28] += 1                                 # a chip chance
                            if (state.ball.linear_velocity[1] * s_dir > 0 and chip_clearance(
                                    chip_height_over(state.ball.position, state.ball.linear_velocity, op)) > 0):
                                parts[n + 29] += 1                             # a chip
                            break
                    if car_speed >= FAST_HIT_SPEED:
                        parts[n + 26] += 1                                     # a fast hit
                        parts[n + 27] += 1 if flipping else 0                  # ...flipped into
                    parts[n + 10] += _prev_boost.get(agent, car.boost_amount)  # boost on arrival
                    parts[n + 18] += float(state.ball.position[2])              # ball height at hit
                    if not car.on_ground and state.ball.position[2] > AIR_HIT_Z:
                        parts[n + 17] += 1                                     # an air hit
                    cross = goal_line_crossing(state.ball, attacks_orange)
                    if cross is not None:                                      # a shot (toward their goal line)
                        angle = launch_angle_deg(state.ball.linear_velocity)
                        parts[n + 21] += 1
                        parts[n + 22] += angle
                        parts[n + 23] += 1 if angle > LIFTED_DEG else 0
                        if on_target:
                            parts[n + 24] += 1
                            parts[n + 25] += 1 if cross[1] > BALL_RADIUS else 0   # reaches the line in the air
        # High balls: once the ball goes above HIGH_BALL_Z untouched, did anyone touch it before it landed?
        global _high_ball_open
        z = float(state.ball.position[2])
        touched = any(state.cars[a].ball_touches > 0 for a in agents)
        if _high_ball_open:
            if touched:
                parts[n + 19] += 1                    # taken in the air
                _high_ball_open = False
            elif z < BALL_LANDED_Z:
                parts[n + 20] += 1                    # let it land
                _high_ball_open = False
        elif z > HIGH_BALL_Z and not touched:
            _high_ball_open = True
        # Boost economy, averaged per car.
        n_cars = max(len(agents), 1)
        for agent in agents:
            car = state.cars[agent]
            before = _prev_boost.get(agent, float(car.boost_amount))
            change = float(car.boost_amount) - before
            if change > 0:
                parts[n + 11] += change / n_cars                  # collected
            elif change < 0:
                parts[n + 12] += -change / n_cars                 # used
                prev_speed = float(np.linalg.norm(_prev_cars.get(agent, (None, car.physics.linear_velocity))[1]))
                if prev_speed >= SUPERSONIC:
                    parts[n + 13] += -change / n_cars             # used while already supersonic
            if car.boost_amount < 1:
                parts[n + 14] += 1 / n_cars                       # on an empty tank
        timers = np.array(state.boost_pad_timers, dtype=float)
        if _prev_pad_timers is not None and len(timers) == len(_prev_pad_timers):
            for i in np.nonzero((_prev_pad_timers == 0) & (timers > 0))[0]:   # pad just taken
                parts[n + (15 if timers[i] > 5 else 16)] += 1 / n_cars        # big pads respawn in 10 s
        _remember(state)
        global _last_parts
        _last_parts = parts  # picked up by RewardBreakdownLogger below
        return combined


class RewardBreakdownLogger(MetricsLogger):
    def __init__(self, names: List[str]):
        self.names = list(names)

    def _collect_metrics(self, game_state) -> list:
        parts = _last_parts
        if parts is None or len(parts) != len(self.names) + 1 + N_SHOT_STATS:
            parts = np.zeros(len(self.names) + 1 + N_SHOT_STATS, dtype=np.float32)
        return [parts]

    def report_metrics(self, collected_metrics, wandb_run, cumulative_timesteps):
        if not collected_metrics:
            return
        k = len(self.names)
        n = k + 1 + N_SHOT_STATS  # rewards + goal flag + shot stats
        rows = [np.ravel(m) for m in collected_metrics if np.size(m) == n + 2]
        if not rows:
            return
        data = np.stack(rows)[:, 2:]  # strip the shape header written by collect_metrics
        steps = len(data)
        avg = data[:, :k].mean(axis=0)
        goals_per_step = float(data[:, k].mean())
        (contacts, hits, speed_sum, on_target, powershots,
         car_speed_sum, lineup_sum, flips, saves, boost_sum,
         collected, used, wasted, empty_steps, big_pads, small_pads,
         air_hits, hit_height_sum, high_taken, high_landed,
         shots, launch_sum, lifted, shots_on, shots_on_air,
         fast_hits, fast_flips, chip_chances, chips) = data[:, k + 1:].sum(axis=0)
        total = float(avg.sum()) or 1.0
        print("--------REWARD BREAKDOWN (average size per step, per car)--------")
        for name, value in zip(self.names, avg):
            print(f"{name:<18}{value:>9.4f}  ({100 * value / total:4.1f}%)")
        print(f"{'Total':<18}{total:>9.4f}")
        # 15 steps per second of game time (8-tick actions at 120 ticks/s) -> 900 per minute.
        print(f"Goals per game minute: {goals_per_step * 900:.3f}")
        print(f"Contact steps per game minute: {contacts / steps * 900:.2f} | "
              f"hits per game minute: {hits / steps * 900:.2f} | "
              f"saves per game minute: {saves / steps * 900:.3f}")
        if hits > 0:
            print(f"avg ball speed after hit: {speed_sum / hits:.0f} uu/s | "
                  f"on target: {100 * on_target / hits:.1f}% | "
                  f"powershots per game minute: {powershots / steps * 900:.3f}")
            # The steps BEFORE a powershot: line up, arrive fast, flip into the ball.
            print(f"powershot steps at hit: line-up angle {lineup_sum / hits:.0f} deg | "
                  f"car speed {car_speed_sum / hits:.0f} uu/s | mid-flip {100 * flips / hits:.1f}% | "
                  f"boost {boost_sum / hits:.0f}")
        # Per car, per game minute. "wasted" = boost burned while already supersonic (no extra speed).
        per_min = 900 / steps
        print(f"boost economy per car-minute: collected {collected * per_min:.0f} | "
              f"used {used * per_min:.0f} (wasted {100 * wasted / used if used else 0:.0f}%) | "
              f"pads big {big_pads * per_min:.2f} small {small_pads * per_min:.2f} | "
              f"empty tank {100 * empty_steps / steps:.0f}% of time")
        high = high_taken + high_landed
        if hits > 0:
            print(f"air play: air hits {100 * air_hits / hits:.1f}% of hits | "
                  f"ball height at hit {hit_height_sum / hits:.0f} uu | "
                  f"high balls per game minute {high / steps * 900:.2f}, "
                  f"taken in the air {100 * high_taken / high if high else 0:.1f}%")
        if shots > 0:
            print(f"shot height: launch angle {launch_sum / shots:.1f} deg | "
                  f"lifted (>{LIFTED_DEG:.0f} deg) {100 * lifted / shots:.1f}% of shots | "
                  f"on-target arriving in the air {100 * shots_on_air / shots_on if shots_on else 0:.1f}%")
        if fast_hits > 0:
            print(f"fast hits (car >= {FAST_HIT_SPEED:.0f} uu/s): {100 * fast_hits / hits:.1f}% of hits | "
                  f"fast flips {100 * fast_flips / fast_hits:.1f}% of them")
        print(f"chips: chances {chip_chances * per_min / 2:.2f} per car-minute | chips {chips * per_min / 2:.3f} per car-minute "
              f"({100 * chips / chip_chances if chip_chances else 0:.1f}% of chances)")
