"""Custom reward functions for the bot."""
from typing import Any, Dict, List

import numpy as np
from rlgym.api import AgentID, RewardFunction
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import (BACK_WALL_Y, BALL_MAX_SPEED, BALL_RADIUS,
                                               BLUE_GOAL_BACK, BLUE_GOAL_CENTER, BOOST_LOCATIONS, CAR_MAX_SPEED,
                                               GOAL_CENTER_TO_POST, GOAL_HEIGHT, ORANGE_GOAL_BACK,
                                               ORANGE_GOAL_CENTER)


class SpeedTowardBallReward(RewardFunction[AgentID, GameState, float]):
    """Rewards the car for moving toward the ball.

    Each step: (how fast the car moves in the ball's direction) / (max car speed).
    1.0 = full speed straight at the ball, 0 = not getting closer.
    Moving away gives 0, not a penalty, so the bot isn't scared of turning around.
    """

    def reset(self, agents: List[AgentID], initial_state: GameState,
              shared_info: Dict[str, Any]) -> None:
        pass

    def get_rewards(self, agents: List[AgentID], state: GameState,
                    is_terminated: Dict[AgentID, bool], is_truncated: Dict[AgentID, bool],
                    shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        rewards = {}
        for agent in agents:
            car = state.cars[agent].physics
            to_ball = state.ball.position - car.position
            distance = np.linalg.norm(to_ball)
            if distance < 1e-6:
                rewards[agent] = 0.0
                continue
            direction = to_ball / distance
            speed_toward_ball = float(np.dot(car.linear_velocity, direction))
            rewards[agent] = max(speed_toward_ball, 0.0) / CAR_MAX_SPEED
        return rewards


class AlignedApproachReward(RewardFunction[AgentID, GameState, float]):
    """Rewards approaching the ball FROM BEHIND it (powershot step 1: line up).

    Each step: (speed toward the ball / max car speed) x lineup^4, where lineup = cos of the angle
    between car -> ball and ball -> their goal, seen from above. 1.0 = full speed at the ball with
    the goal straight behind it. The ^4 makes it strict: 0 deg pays 1.0, 30 deg 0.56, 45 deg 0.25,
    60 deg 0.06 (with plain cos, a car charging in at 45-60 deg still got 50-70%).
    0 when standing still, so a car can't farm it by parking behind the ball, and 0 when
    approaching from the side or from the goal side (no penalty, so defending isn't punished).
    """

    def reset(self, agents: List[AgentID], initial_state: GameState,
              shared_info: Dict[str, Any]) -> None:
        pass

    def get_rewards(self, agents: List[AgentID], state: GameState,
                    is_terminated: Dict[AgentID, bool], is_truncated: Dict[AgentID, bool],
                    shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        rewards = {}
        ball = state.ball.position
        for agent in agents:
            car = state.cars[agent]
            goal = np.asarray(BLUE_GOAL_CENTER if car.is_orange else ORANGE_GOAL_CENTER, dtype=float)
            to_ball = ball - car.physics.position
            dist = np.linalg.norm(to_ball)
            to_goal_2d = goal[:2] - ball[:2]
            n1, n2 = np.linalg.norm(to_ball[:2]), np.linalg.norm(to_goal_2d)
            if dist < 1e-6 or n1 < 1e-6 or n2 < 1e-6:
                rewards[agent] = 0.0
                continue
            approach = max(float(np.dot(car.physics.linear_velocity, to_ball / dist)), 0.0) / CAR_MAX_SPEED
            lineup = max(float(np.dot(to_ball[:2] / n1, to_goal_2d / n2)), 0.0)
            rewards[agent] = approach * lineup ** 4
        return rewards


class FaceBallReward(RewardFunction[AgentID, GameState, float]):
    """Rewards the car for pointing its nose at the ball.

    Each step: 1.0 = facing the ball exactly, 0 = side-on, -1.0 = facing directly away.
    Helps early learning: a car facing the ball is one throttle press away from chasing it.
    """

    def reset(self, agents: List[AgentID], initial_state: GameState,
              shared_info: Dict[str, Any]) -> None:
        pass

    def get_rewards(self, agents: List[AgentID], state: GameState,
                    is_terminated: Dict[AgentID, bool], is_truncated: Dict[AgentID, bool],
                    shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        rewards = {}
        for agent in agents:
            car = state.cars[agent].physics
            to_ball = state.ball.position - car.position
            distance = np.linalg.norm(to_ball)
            if distance < 1e-6:
                rewards[agent] = 0.0
                continue
            rewards[agent] = float(np.dot(car.forward, to_ball / distance))
        return rewards


class InAirReward(RewardFunction[AgentID, GameState, float]):
    """Gives 1.0 for every step the car is off the ground, else 0.

    Kept tiny. Its only job is to stop the bot from "forgetting" how to jump early on,
    because jumping is needed later for aerial touches.
    """

    def reset(self, agents: List[AgentID], initial_state: GameState,
              shared_info: Dict[str, Any]) -> None:
        pass

    def get_rewards(self, agents: List[AgentID], state: GameState,
                    is_terminated: Dict[AgentID, bool], is_truncated: Dict[AgentID, bool],
                    shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        return {agent: 0.0 if state.cars[agent].on_ground else 1.0 for agent in agents}


class StrongTouchReward(RewardFunction[AgentID, GameState, float]):
    """Rewards touching the ball, scaled by how hard the touch was.

    Each step the car touches the ball: (change in ball speed) / (max car speed), capped at 1.
    A real hit (ball speed changes by ~2300 uu/s or more) earns the full 1.0.
    A gentle push or dribble touch earns very little, so the bot can't farm reward
    by keeping the ball balanced on its car (it found that trick with the plain TouchReward).
    """

    def __init__(self):
        self._last_ball_vel = None

    def reset(self, agents: List[AgentID], initial_state: GameState,
              shared_info: Dict[str, Any]) -> None:
        self._last_ball_vel = initial_state.ball.linear_velocity.copy()

    def get_rewards(self, agents: List[AgentID], state: GameState,
                    is_terminated: Dict[AgentID, bool], is_truncated: Dict[AgentID, bool],
                    shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        ball_vel = state.ball.linear_velocity
        if self._last_ball_vel is None:
            self._last_ball_vel = ball_vel.copy()
        strength = min(float(np.linalg.norm(ball_vel - self._last_ball_vel)) / CAR_MAX_SPEED, 1.0)
        self._last_ball_vel = ball_vel.copy()
        return {agent: strength if state.cars[agent].ball_touches > 0 else 0.0
                for agent in agents}


class NewTouchReward(RewardFunction[AgentID, GameState, float]):
    """Stage-1 warm-up: 1.0 for a NEW touch of the ball, however weak; 0 otherwise.

    Unlike RLGym's TouchReward (1.0 for EVERY step in contact), this pays once per touch
    and then waits `cooldown_steps` (default 8 = ~0.5 s) before paying this car again.
    So keeping the ball on the car (dribbling) earns at most ~2 touches per second
    instead of 15, and the bot learns to go and FIND the ball, not to farm contact.
    """

    def __init__(self, cooldown_steps: int = 8):
        self.cooldown_steps = cooldown_steps
        self._since_paid = {}

    def reset(self, agents: List[AgentID], initial_state: GameState,
              shared_info: Dict[str, Any]) -> None:
        self._since_paid = {agent: self.cooldown_steps for agent in agents}

    def get_rewards(self, agents: List[AgentID], state: GameState,
                    is_terminated: Dict[AgentID, bool], is_truncated: Dict[AgentID, bool],
                    shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        rewards = {}
        for agent in agents:
            since = self._since_paid.get(agent, self.cooldown_steps) + 1
            if state.cars[agent].ball_touches > 0 and since > self.cooldown_steps:
                rewards[agent] = 1.0
                since = 0
            else:
                rewards[agent] = 0.0
            self._since_paid[agent] = since
        return rewards


class BallToGoalReward(RewardFunction[AgentID, GameState, float]):
    """Rewards the ball moving toward the OPPONENT's goal.

    Each step: (ball speed in the direction of the opponent's goal) / (max ball speed).
    0 if the ball is moving away from that goal (no penalty, same as the official RLGym tutorial).
    Blue attacks the orange goal and orange attacks the blue goal.
    """

    def reset(self, agents: List[AgentID], initial_state: GameState,
              shared_info: Dict[str, Any]) -> None:
        pass

    def get_rewards(self, agents: List[AgentID], state: GameState,
                    is_terminated: Dict[AgentID, bool], is_truncated: Dict[AgentID, bool],
                    shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        ball = state.ball
        rewards = {}
        for agent in agents:
            target = np.asarray(BLUE_GOAL_BACK if state.cars[agent].is_orange else ORANGE_GOAL_BACK,
                                dtype=float)
            to_goal = target - ball.position
            distance = np.linalg.norm(to_goal)
            if distance < 1e-6:
                rewards[agent] = 0.0
                continue
            speed_to_goal = float(np.dot(ball.linear_velocity, to_goal / distance))
            rewards[agent] = max(speed_to_goal, 0.0) / BALL_MAX_SPEED
        return rewards


class ZeroSumBallToGoalReward(RewardFunction[AgentID, GameState, float]):
    """Ball moving toward the opponent's goal is good; toward your OWN goal is equally bad.

    Each step, per car: (ball speed toward the opponent's goal) - (ball speed toward own goal),
    divided by max ball speed. Range about -1 to +1. In a 1v1 the two cars' rewards always
    add up to 0 (zero-sum), so defending matters as much as attacking.
    """

    def reset(self, agents: List[AgentID], initial_state: GameState,
              shared_info: Dict[str, Any]) -> None:
        pass

    @staticmethod
    def _speed_toward(ball, target) -> float:
        to_target = np.asarray(target, dtype=float) - ball.position
        distance = np.linalg.norm(to_target)
        if distance < 1e-6:
            return 0.0
        return max(float(np.dot(ball.linear_velocity, to_target / distance)), 0.0) / BALL_MAX_SPEED

    def get_rewards(self, agents: List[AgentID], state: GameState,
                    is_terminated: Dict[AgentID, bool], is_truncated: Dict[AgentID, bool],
                    shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        toward_orange_goal = self._speed_toward(state.ball, ORANGE_GOAL_BACK)  # good for blue
        toward_blue_goal = self._speed_toward(state.ball, BLUE_GOAL_BACK)      # good for orange
        blue_value = toward_orange_goal - toward_blue_goal
        return {agent: -blue_value if state.cars[agent].is_orange else blue_value
                for agent in agents}


# ---------------------------------------------------------------------------
# Shooting (stage 3): power x accuracy
# ---------------------------------------------------------------------------
GRAVITY_Z = 650.0           # uu/s^2, Rocket League gravity
POWERSHOT_SPEED = 4000.0    # ball speed (uu/s) that counts as full power
GOAL_POST_INSIDE = GOAL_CENTER_TO_POST - BALL_RADIUS  # ball must fit between the posts


def shot_info(ball, attacks_orange_goal: bool):
    """Describes the ball's flight as a shot at the goal this car attacks.

    Returns (speed, power, accuracy, on_target):
      power     0..1, ball speed / POWERSHOT_SPEED (capped)
      accuracy  0..1, how directly the ball heads at the goal centre (cos^2 of the angle)
      on_target True if the ball's path (with gravity) crosses the goal line inside the goal
    """
    vel = np.asarray(ball.linear_velocity, dtype=float)
    pos = np.asarray(ball.position, dtype=float)
    speed = float(np.linalg.norm(vel))
    if speed < 1e-6:
        return 0.0, 0.0, 0.0, False
    goal_center = np.asarray(ORANGE_GOAL_CENTER if attacks_orange_goal else BLUE_GOAL_CENTER, dtype=float)
    to_goal = goal_center - pos
    cos = float(np.dot(vel / speed, to_goal / np.linalg.norm(to_goal)))
    accuracy = max(cos, 0.0) ** 2
    power = min(speed / POWERSHOT_SPEED, 1.0)

    on_target = False
    goal_y = BACK_WALL_Y if attacks_orange_goal else -BACK_WALL_Y
    vy = vel[1]
    if (goal_y - pos[1]) * vy > 0:  # moving toward that goal line
        t = (goal_y - pos[1]) / vy
        x_at_line = pos[0] + vel[0] * t
        z_at_line = pos[2] + vel[2] * t - 0.5 * GRAVITY_Z * t * t
        # z below 0 means it bounces first; a low shot that bounces in still counts
        on_target = abs(x_at_line) < GOAL_POST_INSIDE and z_at_line < GOAL_HEIGHT - BALL_RADIUS
    return speed, power, accuracy, on_target


def hit_setup(prev_car_pos, prev_car_vel, prev_ball_pos, is_flipping: bool, attacks_orange_goal: bool):
    """How well the car SET UP a hit (the steps before a powershot), measured just before contact.

    Positions/velocity are from the step BEFORE the touch (the touch itself changes them).
    Returns (car_speed, lineup_deg, flipping):
      car_speed   car speed (uu/s) arriving at the ball          -> step 2: build speed
      lineup_deg  angle between car->ball and ball->goal, seen from above
                  (0 = car, ball and goal in a straight line)     -> step 1: line up
      flipping    True if the car is mid-flip at the touch        -> step 4: flip into it
    """
    goal = np.asarray(ORANGE_GOAL_CENTER if attacks_orange_goal else BLUE_GOAL_CENTER, dtype=float)[:2]
    car_to_ball = np.asarray(prev_ball_pos, dtype=float)[:2] - np.asarray(prev_car_pos, dtype=float)[:2]
    ball_to_goal = goal - np.asarray(prev_ball_pos, dtype=float)[:2]
    n1, n2 = np.linalg.norm(car_to_ball), np.linalg.norm(ball_to_goal)
    lineup_deg = 90.0
    if n1 > 1e-6 and n2 > 1e-6:
        cos = float(np.clip(np.dot(car_to_ball, ball_to_goal) / (n1 * n2), -1.0, 1.0))
        lineup_deg = float(np.degrees(np.arccos(cos)))
    return float(np.linalg.norm(prev_car_vel)), lineup_deg, bool(is_flipping)


# A "hit" is judged by how much the touch CHANGED the ball's velocity (the impulse), not by the
# state the car and ball happen to be in. Continuous contact (dribbling, pushing) changes the
# ball's velocity by only ~50-200 uu/s per step, so it earns almost nothing, however many
# steps it lasts. A real strike changes it by 1000-4000 uu/s.
IMPULSE_FULL = 1500.0       # velocity change (uu/s) that counts as a full hit


def impulse_factor(prev_ball_vel, ball_vel) -> float:
    """0..1: how much of a real hit this touch was (velocity change / IMPULSE_FULL, capped)."""
    return min(float(np.linalg.norm(np.asarray(ball_vel) - np.asarray(prev_ball_vel))) / IMPULSE_FULL, 1.0)


class ShotReward(RewardFunction[AgentID, GameState, float]):
    """Rewards hard, accurate shots: power x accuracy x impulse, doubled if on target.

    Paid only when this car touches the ball. Range 0..2 per hit.
      power     ball speed after the hit / 4000 (capped at 1)
      accuracy  how directly the ball now heads at the goal centre (cos^2)
      impulse   how much THIS touch changed the ball's velocity (dribble pushes ~0)
    All multiplied, so only a hard, accurate, real strike pays well.
    """

    def __init__(self):
        self._prev_ball_vel = None

    def reset(self, agents: List[AgentID], initial_state: GameState,
              shared_info: Dict[str, Any]) -> None:
        self._prev_ball_vel = initial_state.ball.linear_velocity.copy()

    def get_rewards(self, agents: List[AgentID], state: GameState,
                    is_terminated: Dict[AgentID, bool], is_truncated: Dict[AgentID, bool],
                    shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        if self._prev_ball_vel is None:
            self._prev_ball_vel = state.ball.linear_velocity.copy()
        impulse = impulse_factor(self._prev_ball_vel, state.ball.linear_velocity)
        rewards = {}
        for agent in agents:
            car = state.cars[agent]
            if car.ball_touches <= 0:
                rewards[agent] = 0.0
                continue
            _, power, accuracy, on_target = shot_info(state.ball, attacks_orange_goal=not car.is_orange)
            rewards[agent] = power * accuracy * (2.0 if on_target else 1.0) * impulse
        self._prev_ball_vel = state.ball.linear_velocity.copy()
        return rewards


class PowerTouchReward(RewardFunction[AgentID, GameState, float]):
    """Rewards HOW the car strikes the ball: closing in fast, and flipping into it.

    Paid only when this car touches the ball. Per hit (range 0..1.5):
      closing  how fast the car was closing on the ball just BEFORE the touch, measured
               RELATIVE to the ball (car velocity minus ball velocity) / max car speed.
               While dribbling the car and ball move together, so this is ~0.
      flip     +flip_bonus (default 0.5) if the car is mid-flip at the touch
    Both multiplied by the impulse factor, so only real strikes count.
    flip_bonus=0 pays purely for arriving fast (stage 5: flipping was already a habit).
    flip_fade=(start, end) (stage 12) fades the flip bonus out with the car's speed just before
    the touch: full at <= start, 0 at >= end. At ~1600+ uu/s a flip adds little ball speed
    (and above 2000 it costs some) but flattens the shot (analysis/shot_height.py at 504.7M).
    """

    def __init__(self, flip_bonus: float = 0.5, flip_fade=None):
        self.flip_bonus = flip_bonus
        self.flip_fade = flip_fade   # None or (start speed, end speed) in uu/s
        self._prev = {}            # agent -> (car position, car velocity) from last step
        self._prev_ball = None     # (ball position, ball velocity) from last step

    def fade_factor(self, car_speed: float) -> float:
        """1 at or below the fade start, 0 at or above the end, a straight line between."""
        if self.flip_fade is None:
            return 1.0
        start, end = self.flip_fade
        return float(np.clip((end - car_speed) / (end - start), 0.0, 1.0))

    def reset(self, agents: List[AgentID], initial_state: GameState,
              shared_info: Dict[str, Any]) -> None:
        self._prev = {}
        self._remember(agents, initial_state)

    def _remember(self, agents, state):
        for agent in agents:
            car = state.cars[agent].physics
            self._prev[agent] = (car.position.copy(), car.linear_velocity.copy())
        self._prev_ball = (state.ball.position.copy(), state.ball.linear_velocity.copy())

    def get_rewards(self, agents: List[AgentID], state: GameState,
                    is_terminated: Dict[AgentID, bool], is_truncated: Dict[AgentID, bool],
                    shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        if self._prev_ball is None:
            self._remember(agents, state)
        ball_pos, ball_vel = self._prev_ball
        impulse = impulse_factor(ball_vel, state.ball.linear_velocity)
        rewards = {}
        for agent in agents:
            car = state.cars[agent]
            if car.ball_touches <= 0:
                rewards[agent] = 0.0
                continue
            car_pos, car_vel = self._prev.get(agent, (car.physics.position, car.physics.linear_velocity))
            to_ball = ball_pos - car_pos
            distance = np.linalg.norm(to_ball)
            closing = 0.0
            if distance > 1e-6:
                closing = float(np.dot(car_vel - ball_vel, to_ball / distance))
                closing = min(max(closing, 0.0) / CAR_MAX_SPEED, 1.0)
            flip = self.flip_bonus if car.is_flipping else 0.0
            if flip and self.flip_fade is not None:
                flip *= self.fade_factor(float(np.linalg.norm(car_vel)))
            rewards[agent] = (closing + flip) * impulse
        self._remember(agents, state)
        return rewards


# ---------------------------------------------------------------------------
# Defending: saves
# ---------------------------------------------------------------------------
SAVE_MAX_SECONDS = 2.5      # a ball reaching your goal line later than this isn't a threat yet
SAVE_FULL_SPEED = 2000.0    # ball speed (uu/s) at which a threat counts in full


class _BallLike:
    """Just position + velocity, so shot_info can judge the ball as it was LAST step."""
    __slots__ = ("position", "linear_velocity")

    def __init__(self, position, linear_velocity):
        self.position = np.asarray(position, dtype=float)
        self.linear_velocity = np.asarray(linear_velocity, dtype=float)


def goal_threat(ball_pos, ball_vel, defends_orange_goal: bool) -> float:
    """0..1: how dangerous the ball is to the goal this car DEFENDS.

    0 if its path misses that goal, or it would take over SAVE_MAX_SECONDS to get there.
    Otherwise ball speed / SAVE_FULL_SPEED (capped at 1): a fast shot is a bigger threat.
    """
    ball = _BallLike(ball_pos, ball_vel)
    speed, _, _, on_target = shot_info(ball, attacks_orange_goal=defends_orange_goal)
    if not on_target:
        return 0.0
    goal_y = BACK_WALL_Y if defends_orange_goal else -BACK_WALL_Y
    seconds = (goal_y - ball.position[1]) / ball.linear_velocity[1]   # > 0: shot_info checked direction
    if seconds > SAVE_MAX_SECONDS:
        return 0.0
    return min(speed / SAVE_FULL_SPEED, 1.0)


def save_value(prev_ball_pos, prev_ball_vel, ball_pos, ball_vel, defends_orange_goal: bool) -> float:
    """0..1 if this touch was a SAVE: the ball was a threat to your goal and now isn't.

    Worth the threat it removed, so stopping a fast shot pays more than a slow roller.
    """
    before = goal_threat(prev_ball_pos, prev_ball_vel, defends_orange_goal)
    if before <= 0.0:
        return 0.0
    after = goal_threat(ball_pos, ball_vel, defends_orange_goal)
    return before if after <= 0.0 else 0.0


class SaveReward(RewardFunction[AgentID, GameState, float]):
    """Rewards stopping shots: the ball was heading into YOUR goal (within ~2.5 s), you touched it,
    and now it isn't. Worth 0..1 by how fast the shot was (2000+ uu/s = 1.0).

    In self-play the defender is the same brain as the shooter, so better saves make weak
    pushes stop scoring, and only hard, accurate shots keep paying.
    """

    def __init__(self):
        self._prev_ball = None   # (position, velocity) last step

    def reset(self, agents: List[AgentID], initial_state: GameState,
              shared_info: Dict[str, Any]) -> None:
        self._prev_ball = (initial_state.ball.position.copy(), initial_state.ball.linear_velocity.copy())

    def get_rewards(self, agents: List[AgentID], state: GameState,
                    is_terminated: Dict[AgentID, bool], is_truncated: Dict[AgentID, bool],
                    shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        if self._prev_ball is None:
            self._prev_ball = (state.ball.position.copy(), state.ball.linear_velocity.copy())
        prev_pos, prev_vel = self._prev_ball
        rewards = {}
        for agent in agents:
            car = state.cars[agent]
            if car.ball_touches <= 0 or state.goal_scored:
                rewards[agent] = 0.0
                continue
            rewards[agent] = save_value(prev_pos, prev_vel, state.ball.position,
                                        state.ball.linear_velocity, defends_orange_goal=car.is_orange)
        self._prev_ball = (state.ball.position.copy(), state.ball.linear_velocity.copy())
        return rewards


# ---------------------------------------------------------------------------
# Boost economy
# ---------------------------------------------------------------------------
class BoostPickupReward(RewardFunction[AgentID, GameState, float]):
    """Rewards COLLECTING boost: sqrt(boost after / 100) - sqrt(boost before / 100) when it went up.

    The square root makes boost worth more when you're low on it:
      big pad (+100) from empty: 1.00     small pad (+12) from empty: 0.35
      big pad from 50:           0.29     small pad from 80:          0.06
    So the bot learns to refuel when it's running dry, not to hoard a full tank.
    Using boost is never punished (spending it to arrive fast is the point).
    Added at ~188M steps: the bot reached the ball with only ~10/100 boost, so it had nothing
    left to accelerate into the hit, and arrival speed stayed stuck at ~1,500 uu/s.
    """

    def __init__(self):
        self._prev = {}

    def reset(self, agents: List[AgentID], initial_state: GameState,
              shared_info: Dict[str, Any]) -> None:
        self._prev = {agent: float(initial_state.cars[agent].boost_amount) for agent in agents}

    def get_rewards(self, agents: List[AgentID], state: GameState,
                    is_terminated: Dict[AgentID, bool], is_truncated: Dict[AgentID, bool],
                    shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        rewards = {}
        for agent in agents:
            now = float(state.cars[agent].boost_amount)
            before = self._prev.get(agent, now)
            gain = np.sqrt(max(now, 0.0) / 100.0) - np.sqrt(max(before, 0.0) / 100.0)
            rewards[agent] = max(float(gain), 0.0)
            self._prev[agent] = now
        return rewards


class PadGuidanceReward(RewardFunction[AgentID, GameState, float]):
    """Feedback on EVERY step for steering toward a nearby boost pad when the tank is low (~289M).

    Why: a probe of the 289M bot showed its critic rates a full tank as very valuable (+17% of
    the value spread, ~10x a 2000 uu push upfield), yet its steering barely reacts to a pad right
    next to it (left vs right changes steer by 0.02 on a -1..+1 scale). The pickup reward only
    arrives AFTER driving over a pad, mixed with Ball to goal's constant swings, so training
    couldn't tell which steering decisions led there. This pays for each step of getting closer.

    Each step, per car (nearest AVAILABLE pad, within RADIUS):
        closeness = max(0, 1 - distance / RADIUS) ** 2          (0 far away ... 1 on the pad)
        reward    = (1 - boost_before / 100) * (closeness_now - closeness_before)
    Progress is measured toward the pad that was nearest on the PREVIOUS step, so getting closer
    pays and moving away pays back the same; circling or wandering near pads nets 0 or less (an
    earlier version that re-picked the target each step leaked free reward at target switches:
    a circling test car earned ~113/min). Only actually arriving on a pad keeps its approach
    reward: at most 1.0 per pad with an empty tank (pickup happens at closeness ~0.7-0.8).
    A full tank pays 0.
    The pickup itself is paid by BoostPickupReward.
    """

    RADIUS = 1000.0
    _PAD_XY = np.array([p[:2] for p in BOOST_LOCATIONS], dtype=np.float64)

    def __init__(self):
        self._prev = {}

    def _closeness(self, pos_xy, pad_xy) -> float:
        return max(0.0, 1.0 - float(np.linalg.norm(pos_xy - pad_xy)) / self.RADIUS) ** 2

    def _nearest(self, pos_xy, timers):
        available = np.nonzero(np.asarray(timers) == 0)[0]
        if len(available) == 0:
            return None
        return int(available[np.argmin(np.linalg.norm(self._PAD_XY[available] - pos_xy, axis=1))])

    def reset(self, agents: List[AgentID], initial_state: GameState,
              shared_info: Dict[str, Any]) -> None:
        self._prev = {}
        for a in agents:
            pos = initial_state.cars[a].physics.position[:2].astype(np.float64).copy()
            self._prev[a] = (pos, float(initial_state.cars[a].boost_amount),
                             self._nearest(pos, initial_state.boost_pad_timers))

    def get_rewards(self, agents: List[AgentID], state: GameState,
                    is_terminated: Dict[AgentID, bool], is_truncated: Dict[AgentID, bool],
                    shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        rewards = {}
        for agent in agents:
            car = state.cars[agent]
            pos = car.physics.position[:2].astype(np.float64)
            prev_pos, prev_boost, target = self._prev.get(
                agent, (pos, float(car.boost_amount), None))
            r = 0.0
            if target is not None and prev_boost < 100:
                # Progress toward the pad that was nearest LAST step (locked target): switching
                # targets can then never hand out free reward, and wandering near pads nets <= 0.
                # If that pad was just picked up, this step still counts as arriving there.
                pad = self._PAD_XY[target]
                r = (1.0 - prev_boost / 100.0) * (self._closeness(pos, pad) - self._closeness(prev_pos, pad))
            rewards[agent] = r
            self._prev[agent] = (pos.copy(), float(car.boost_amount), self._nearest(pos, state.boost_pad_timers))
        return rewards


# ---------------------------------------------------------------------------
# Air play (stage 9): meet the ball in the air instead of waiting for it to land
# ---------------------------------------------------------------------------
AIR_START_Z = 190.0   # ball centre height (uu) where pay starts: a car on the ground reaches up to ~185
AIR_FULL_Z = 500.0    # full pay from here up (about double-jump height)


class AirTouchReward(RewardFunction[AgentID, GameState, float]):
    """Rewards meeting the ball HIGH, in the air, before it lands (~389M, stage 9).

    Why: at 388.7M the bot let 73% of high balls land before touching them (9 per minute),
    and only 3.9% of its hits were above ground reach. Waiting hands the opponent the first touch.

    Paid only on a real touch, never for jumping or flying around (no "brainless" jumping:
    a jump that misses earns nothing and leaves the car out of position). Per touch, 0..1:
        height     0 at ball height <= 190 uu (a car on the ground reaches up to ~185), 1 at >= 500
        airborne   the car must be off the ground (wall/ceiling driving doesn't count)
        impulse    how much THIS touch changed the ball's velocity (/1500, capped): a graze or an
                   air-dribble nudge earns little, a real strike earns full
        direction  1 if the ball now heads away from your own goal, 0.5 if sideways, 0 if it heads
                   within ~60 deg of your own goal (so knocking it toward your own net never pays;
                   Power touch already pays hard hits in any direction)
    All multiplied. Only each car's FIRST air touch per "ball up" counts: the ball has to come back
    down to ground reach (< 190 uu) before that car can earn again, so juggling can't farm it.
    """

    def __init__(self):
        self._prev_ball_vel = None
        self._used = set()   # cars that already had their air touch since the ball last came down

    def reset(self, agents: List[AgentID], initial_state: GameState,
              shared_info: Dict[str, Any]) -> None:
        self._prev_ball_vel = initial_state.ball.linear_velocity.copy()
        self._used = set()

    @staticmethod
    def height_factor(z: float) -> float:
        return min(max((z - AIR_START_Z) / (AIR_FULL_Z - AIR_START_Z), 0.0), 1.0)

    @staticmethod
    def direction_factor(ball_pos, ball_vel, defends_orange_goal: bool) -> float:
        speed = float(np.linalg.norm(ball_vel))
        if speed < 1e-6:
            return 0.0
        own_goal = np.asarray(ORANGE_GOAL_BACK if defends_orange_goal else BLUE_GOAL_BACK, dtype=float)
        to_own = own_goal - np.asarray(ball_pos, dtype=float)
        cos_own = float(np.dot(ball_vel, to_own)) / (speed * float(np.linalg.norm(to_own)) + 1e-9)
        return min(max(0.5 - cos_own, 0.0), 1.0)

    def get_rewards(self, agents: List[AgentID], state: GameState,
                    is_terminated: Dict[AgentID, bool], is_truncated: Dict[AgentID, bool],
                    shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        if self._prev_ball_vel is None:
            self._prev_ball_vel = state.ball.linear_velocity.copy()
        impulse = impulse_factor(self._prev_ball_vel, state.ball.linear_velocity)
        height = self.height_factor(float(state.ball.position[2]))
        if height <= 0.0:
            self._used.clear()          # the ball is back within ground reach: everyone can earn again
        rewards = {}
        for agent in agents:
            car = state.cars[agent]
            if car.ball_touches <= 0 or car.on_ground or height <= 0.0 or agent in self._used:
                rewards[agent] = 0.0
                continue
            self._used.add(agent)
            rewards[agent] = height * impulse * self.direction_factor(
                state.ball.position, state.ball.linear_velocity, defends_orange_goal=car.is_orange)
        self._prev_ball_vel = state.ball.linear_velocity.copy()
        return rewards


HIGH_BALL_Z = 250.0     # a "high ball" starts when the ball goes above this untouched (same as the log stat)
BALL_LANDED_Z = 110.0   # ...and it has landed when it comes back below this (ball radius ~92)


class EarlyTouchReward(RewardFunction[AgentID, GameState, float]):
    """Stepping stone for air play (~404M): be FIRST to a high ball, before it lands, at any height.

    Air touch alone barely moved the habit in 15M steps (high balls taken before landing
    ~27% -> ~30%): going early paid only ~6-7 per touch, because most early touches are low
    (190-300 uu) and soft. This pays the habit itself, "don't wait for the bounce", from the
    first, easiest version (a flip into a ball just before it lands) up. Air touch still pays
    extra for meeting it higher.

    A high ball "opens" when the ball goes above 250 uu with nobody touching it. The FIRST touch
    after that, while the ball is still above 110 uu (not landed), pays that car:
        direction  x  (0.3 + 0.7 x impulse)
    direction as in AirTouchReward (1 upfield, 0.5 sideways, 0 toward your own goal); the 0.3 floor
    lets a soft "take it first" touch count, and a real strike earns full. One payment per high
    ball, then it closes; if the ball lands untouched it closes with no pay.
    Exactly the "taken in the air" stat in the training printout, so that stat measures this reward.
    """

    def __init__(self):
        self._prev_ball_vel = None
        self._open = False

    def reset(self, agents: List[AgentID], initial_state: GameState,
              shared_info: Dict[str, Any]) -> None:
        self._prev_ball_vel = initial_state.ball.linear_velocity.copy()
        self._open = False

    def get_rewards(self, agents: List[AgentID], state: GameState,
                    is_terminated: Dict[AgentID, bool], is_truncated: Dict[AgentID, bool],
                    shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        if self._prev_ball_vel is None:
            self._prev_ball_vel = state.ball.linear_velocity.copy()
        impulse = impulse_factor(self._prev_ball_vel, state.ball.linear_velocity)
        z = float(state.ball.position[2])
        touchers = [a for a in agents if state.cars[a].ball_touches > 0]
        rewards = {agent: 0.0 for agent in agents}
        if self._open:
            if touchers:
                if z > BALL_LANDED_Z:
                    for agent in touchers:
                        rewards[agent] = AirTouchReward.direction_factor(
                            state.ball.position, state.ball.linear_velocity,
                            defends_orange_goal=state.cars[agent].is_orange) * (0.3 + 0.7 * impulse)
                self._open = False
            elif z < BALL_LANDED_Z:
                self._open = False
        elif z > HIGH_BALL_Z and not touchers:
            self._open = True
        self._prev_ball_vel = state.ball.linear_velocity.copy()
        return rewards


# ---------------------------------------------------------------------------
# Shot height (stage 11): put height on shots instead of rolling them along the ground
# ---------------------------------------------------------------------------
LIFT_START_DEG = 3.0    # launch angle (deg up) where pay starts: the bot's median shot at 435M is ~3 deg
LIFT_FULL_DEG = 15.0    # full pay from here up (if it still goes under the crossbar)


def launch_angle_deg(ball_vel) -> float:
    """How steeply the ball is rising after a touch (degrees above horizontal; negative = going down)."""
    v = np.asarray(ball_vel, dtype=float)
    return float(np.degrees(np.arctan2(v[2], np.linalg.norm(v[:2]) + 1e-9)))


def goal_line_crossing(ball, attacks_orange_goal: bool):
    """(x, z) of the ball centre where its flight (with gravity, ignoring bounces) crosses the goal
    line it attacks, or None if it isn't moving toward that line. z <= BALL_RADIUS = bounces first."""
    pos = np.asarray(ball.position, dtype=float)
    vel = np.asarray(ball.linear_velocity, dtype=float)
    goal_y = BACK_WALL_Y if attacks_orange_goal else -BACK_WALL_Y
    if (goal_y - pos[1]) * vel[1] <= 0:
        return None
    t = (goal_y - pos[1]) / vel[1]
    return pos[0] + vel[0] * t, pos[2] + vel[2] * t - 0.5 * GRAVITY_Z * t * t


class ShotLiftReward(RewardFunction[AgentID, GameState, float]):
    """Stepping stone toward high shots (~436M, stage 11): lift the ball when shooting.

    Why: at 435M the bot's shots leave at a median of 3 deg. 96.5% of its on-target shots bounce
    before the goal line and score 18%; the few that reach the line in the air scored ~59% (the
    opponent bot barely goes in the air to stop them). Paying only shots that cross the line high
    would be too rare (~0.1 per car-min) to steer anything, so this first rung pays the LIFT itself
    on shots that head into the goal mouth, at any distance.

    Per touch (0..1), all multiplied:
        lift      0 at launch <= 3 deg, 1 at >= 15 deg
        aimed     1 if the ball's path crosses the goal line between the posts (seen from above),
                  and it doesn't sail over the crossbar if it's still in the air there; else 0
        power     ball speed after the touch / 4000 (as ShotReward): a soft pop-up earns little
        impulse   how much THIS touch changed the ball's velocity: dribble nudges earn ~0
    Later rung (if lift becomes a habit): pay by how HIGH the ball crosses the goal line.
    """

    def __init__(self):
        self._prev_ball_vel = None

    def reset(self, agents: List[AgentID], initial_state: GameState,
              shared_info: Dict[str, Any]) -> None:
        self._prev_ball_vel = initial_state.ball.linear_velocity.copy()

    @staticmethod
    def lift_factor(ball_vel) -> float:
        return min(max((launch_angle_deg(ball_vel) - LIFT_START_DEG) / (LIFT_FULL_DEG - LIFT_START_DEG), 0.0), 1.0)

    @staticmethod
    def aimed(ball, attacks_orange_goal: bool) -> bool:
        cross = goal_line_crossing(ball, attacks_orange_goal)
        return cross is not None and abs(cross[0]) < GOAL_POST_INSIDE and cross[1] < GOAL_HEIGHT - BALL_RADIUS

    def get_rewards(self, agents: List[AgentID], state: GameState,
                    is_terminated: Dict[AgentID, bool], is_truncated: Dict[AgentID, bool],
                    shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        if self._prev_ball_vel is None:
            self._prev_ball_vel = state.ball.linear_velocity.copy()
        impulse = impulse_factor(self._prev_ball_vel, state.ball.linear_velocity)
        lift = self.lift_factor(state.ball.linear_velocity)
        power = min(float(np.linalg.norm(state.ball.linear_velocity)) / POWERSHOT_SPEED, 1.0)
        rewards = {}
        for agent in agents:
            car = state.cars[agent]
            if car.ball_touches <= 0 or lift <= 0.0 or impulse <= 0.0:
                rewards[agent] = 0.0
                continue
            ok = self.aimed(state.ball, attacks_orange_goal=not car.is_orange)
            rewards[agent] = lift * power * impulse if ok else 0.0
        self._prev_ball_vel = state.ball.linear_velocity.copy()
        return rewards


# ---------------------------------------------------------------------------
# Stage 15: chip the ball over the opponent
# ---------------------------------------------------------------------------
CHIP_CHANCE_DIST = 2500.0   # opponent within this of the ball, in front of it (between ball and its goal)
CHIP_PASS_LATERAL = 400.0   # the ball's path passes this close (seen from above) to the opponent's spot
CHIP_MIN_Z, CHIP_FULL_Z = 250.0, 330.0     # height over the opponent: 0 pay at 250, full at 330 (ground reach ~300)
CHIP_HIGH_Z, CHIP_MAX_Z = 700.0, 1200.0    # full up to 700, fading to 0 at 1200 (a sky ball, not a chip)


def chip_height_over(ball_pos, ball_vel, opp_pos):
    """Ball centre height (gravity, no bounces) when its path passes over the opponent's spot, if it does so
    0.1-1.5 s from now within CHIP_PASS_LATERAL; else None. Also used by analysis/chip_rate.py."""
    v = np.asarray(ball_vel, float); p = np.asarray(ball_pos, float); q = np.asarray(opp_pos, float)
    vxy2 = v[0] ** 2 + v[1] ** 2
    if vxy2 < 1e-6:
        return None
    t = ((q[0] - p[0]) * v[0] + (q[1] - p[1]) * v[1]) / vxy2
    if not 0.1 <= t <= 1.5:
        return None
    if np.hypot(p[0] + v[0] * t - q[0], p[1] + v[1] * t - q[1]) > CHIP_PASS_LATERAL:
        return None
    return float(p[2] + v[2] * t - 0.5 * GRAVITY_Z * t * t)


def chip_clearance(h) -> float:
    """0..1 for a height over the opponent: ramps in 250 -> 330, full to 700, fades out by 1200."""
    if h is None:
        return 0.0
    up = np.clip((h - CHIP_MIN_Z) / (CHIP_FULL_Z - CHIP_MIN_Z), 0.0, 1.0)
    down = np.clip((CHIP_MAX_Z - h) / (CHIP_MAX_Z - CHIP_HIGH_Z), 0.0, 1.0)
    return float(min(up, down))


class ChipReward(RewardFunction[AgentID, GameState, float]):
    """Stepping stone (~553M, Raul): chip the ball OVER the opponent instead of into it.

    analysis/chip_rate.py at 553.1M (480 game min, kickoff starts): 6.7 "chances" per car-min (a hit with the
    opponent in front of the ball, within 2500 uu); 3.7% of them are chips (0.25 per car-min). Chips scored
    16.3% (opponent touched first 43%) vs 7.1% for other hits (opponent first 72%). Shot pays power x aim even
    when the ball goes straight into the defender, so the softer chip earns less right away while winning
    more goals. Raul's plan: once the bot chips, self-play makes the other side learn to defend chips.

    Paid only to the single car touching the ball, when an opponent is in front of the ball (between it and the
    opponent's goal, along the field) within 2500 uu, and the ball now heads toward the opponent's goal:
        clearance(height when the ball passes over the opponent's spot) x impulse factor
    clearance: 0 at <= 250 uu (blockable from the ground), full 330-700, fading to 0 at 1200 (sky ball).
    Range 0..1 per touch.
    """

    def __init__(self):
        self._prev_ball_vel = None

    def reset(self, agents: List[AgentID], initial_state: GameState,
              shared_info: Dict[str, Any]) -> None:
        self._prev_ball_vel = initial_state.ball.linear_velocity.copy()

    def get_rewards(self, agents: List[AgentID], state: GameState,
                    is_terminated: Dict[AgentID, bool], is_truncated: Dict[AgentID, bool],
                    shared_info: Dict[str, Any]) -> Dict[AgentID, float]:
        if self._prev_ball_vel is None:
            self._prev_ball_vel = state.ball.linear_velocity.copy()
        rewards = {agent: 0.0 for agent in agents}
        touchers = [a for a in agents if state.cars[a].ball_touches > 0]
        if len(touchers) == 1 and not state.goal_scored:
            a = touchers[0]
            car = state.cars[a]
            s = -1.0 if car.is_orange else 1.0              # direction toward the opponent's goal (+y for blue)
            ball = state.ball
            if ball.linear_velocity[1] * s > 0:
                goal_y = s * BACK_WALL_Y
                best = 0.0
                for other in state.cars.values():
                    if other.is_orange == car.is_orange:
                        continue
                    op = other.physics.position
                    in_front = (goal_y - op[1]) * s >= 0 and (op[1] - ball.position[1]) * s > 0
                    if in_front and np.linalg.norm(op - ball.position) < CHIP_CHANCE_DIST:
                        best = max(best, chip_clearance(chip_height_over(ball.position, ball.linear_velocity, op)))
                if best > 0:
                    rewards[a] = best * impulse_factor(self._prev_ball_vel, ball.linear_velocity)
        self._prev_ball_vel = state.ball.linear_velocity.copy()
        return rewards
