"""Training drills: start some episodes in a shooting situation instead of a kickoff.

Like a player practising shots: the bot gets far more shooting chances per minute
than it would from kickoffs alone, so it can learn powershots much faster.
"""
import random
from typing import Any, Dict, List, Tuple

import numpy as np
from rlgym.api import StateMutator
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import BACK_WALL_Y, BALL_RESTING_HEIGHT, BLUE_TEAM, BOOST_LOCATIONS


class RandomMutator(StateMutator[GameState]):
    """Each episode, picks ONE of the given mutators at random, using the given chances."""

    def __init__(self, *mutators_and_chances: Tuple[StateMutator, float]):
        self.mutators = [m for m, _ in mutators_and_chances]
        self.chances = [c for _, c in mutators_and_chances]

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        random.choices(self.mutators, weights=self.chances, k=1)[0].apply(state, shared_info)


def _yaw_toward(frm, to) -> float:
    return float(np.arctan2(to[1] - frm[1], to[0] - frm[0]))


def _place_car(car, pos, yaw, speed, boost):
    car.physics.position = np.array([pos[0], pos[1], 17.0], dtype=np.float32)
    car.physics.linear_velocity = np.array([np.cos(yaw) * speed, np.sin(yaw) * speed, 0.0],
                                           dtype=np.float32)
    car.physics.angular_velocity = np.zeros(3, dtype=np.float32)
    car.physics.euler_angles = np.array([0.0, yaw, 0.0], dtype=np.float32)
    car.boost_amount = boost


class BallChaseDrillMutator(StateMutator[GameState]):
    """Stage-1 warm-up: every car starts near the ball, so a fresh bot touches it often.

    - Ball: resting anywhere on the field (away from the walls), barely moving.
    - Each car: 400-2000 uu from the ball in a random direction, facing a random way
      (so it has to learn to turn toward the ball), 0-1000 uu/s, 20-100 boost.
    A random bot touches the ball ~once a minute from a kickoff; starting this close it
    bumps into it far more often, which is what gives the touch reward something to teach.
    """

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        ball_xy = np.array([random.uniform(-3000, 3000), random.uniform(-4000, 4000)])
        state.ball.position = np.array([ball_xy[0], ball_xy[1], BALL_RESTING_HEIGHT], dtype=np.float32)
        state.ball.linear_velocity = np.array([random.uniform(-200, 200), random.uniform(-200, 200), 0.0],
                                              dtype=np.float32)
        state.ball.angular_velocity = np.zeros(3, dtype=np.float32)
        for car in state.cars.values():
            angle = random.uniform(-np.pi, np.pi)
            pos = ball_xy + random.uniform(400, 2000) * np.array([np.cos(angle), np.sin(angle)])
            pos[0] = np.clip(pos[0], -ShotDrillMutator.FIELD_X, ShotDrillMutator.FIELD_X)
            pos[1] = np.clip(pos[1], -ShotDrillMutator.FIELD_Y, ShotDrillMutator.FIELD_Y)
            _place_car(car, pos, random.uniform(-np.pi, np.pi), random.uniform(0, 1000),
                       random.uniform(20, 100))


class ShotDrillMutator(StateMutator[GameState]):
    """One car (random team) gets a shooting chance in the opponent's half.

    - Ball: on the ground in the attacking half, rolling slowly in a random direction.
    - Shooter: 700-2000 uu behind the ball (on the far side from the goal it attacks),
      roughly facing the ball, already moving 0-1400 uu/s, with 20-100 boost.
    - Defender: half the time in front of its goal (a goalkeeper), half the time somewhere
      in its own half, so the shooter practises both open-net and defended shots.
    Must run after FixedTeamSizeMutator (it moves existing cars). Designed for 1v1.

    fast=True is the "strike" variant: the shooter starts closer (600-1500 uu), almost
    lined up (+/-15 deg), already at 1500-2200 uu/s with 50-100 boost. It hands the bot
    the fast approaches it wasn't discovering on its own, so it can feel what a hard hit pays.
    """

    def __init__(self, fast: bool = False):
        self.fast = fast

    FIELD_X = 3800.0   # keep cars away from the side walls
    FIELD_Y = 4800.0   # and from the back walls

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        cars: List = list(state.cars.values())
        shooter = random.choice(cars)
        self.last_shooter_team = shooter.team_num   # read by analysis scripts
        s = 1.0 if shooter.team_num == BLUE_TEAM else -1.0   # +1: attacks the orange goal (+y)
        goal = np.array([0.0, s * BACK_WALL_Y])

        # Ball in the attacking half, rolling slowly.
        ball_xy = np.array([random.uniform(-2500, 2500), s * random.uniform(500, 3500)])
        state.ball.position = np.array([ball_xy[0], ball_xy[1], BALL_RESTING_HEIGHT], dtype=np.float32)
        state.ball.linear_velocity = np.array([random.uniform(-500, 500), random.uniform(-500, 500), 0.0],
                                              dtype=np.float32)
        state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

        # Shooter behind the ball, on the line from goal through ball (+/- 35 degrees).
        away_from_goal = ball_xy - goal
        base_angle = np.arctan2(away_from_goal[1], away_from_goal[0])
        spread, (dmin, dmax) = (15, (600, 1500)) if self.fast else (35, (700, 2000))
        angle = base_angle + np.radians(random.uniform(-spread, spread))
        dist = random.uniform(dmin, dmax)
        pos = ball_xy + dist * np.array([np.cos(angle), np.sin(angle)])
        pos[0] = np.clip(pos[0], -self.FIELD_X, self.FIELD_X)
        pos[1] = np.clip(pos[1], -self.FIELD_Y, self.FIELD_Y)
        if self.fast:
            yaw = _yaw_toward(pos, ball_xy) + np.radians(random.uniform(-8, 8))
            _place_car(shooter, pos, yaw, random.uniform(1500, 2200), random.uniform(50, 100))
        else:
            yaw = _yaw_toward(pos, ball_xy) + np.radians(random.uniform(-20, 20))
            _place_car(shooter, pos, yaw, random.uniform(0, 1400), random.uniform(20, 100))

        # Everyone else defends the goal the shooter attacks.
        for car in cars:
            if car is shooter:
                continue
            if random.random() < 0.5:   # goalkeeper
                dpos = np.array([random.uniform(-800, 800), s * random.uniform(4300, 4800)])
            else:                       # caught out of position somewhere in its own half
                dpos = np.array([random.uniform(-3000, 3000), s * random.uniform(1000, 4500)])
            _place_car(car, dpos, _yaw_toward(dpos, ball_xy), 0.0, random.uniform(20, 100))


class BoostRouteDrillMutator(StateMutator[GameState]):
    """Boost route: an almost-empty car, a big boost pad roughly on the way, the ball beyond it.

    Added at ~219M steps: rewarding boost pickup (weight 20, then 40) didn't change the habit
    (tank empty ~75% of the time, ~1.3 big pads/min). In a normal game, leaving the ball to
    refuel has always gone badly for the bot, so it never found out what a full tank is for.
    Here the pad costs almost no detour, so the bot can feel the difference:
      grab the pad -> arrive full and fast -> big Shot / Power touch;  skip it -> arrive slow.

    - Big pads sit by the walls, so the route bends at the pad (like curving through it):
      car -> pad 800-2000 uu, pad -> ball 1200-3000 uu, and going via the pad is at most
      30% longer than driving straight at the ball.
    - Runner (random team): 0-15 boost, facing the pad (+/-30 deg), moving 0-1200 uu/s.
    - Ball: rolling slowly, mid-field or in the half the runner attacks.
    - Other car defends the goal the runner attacks (keeper or somewhere in its own half).
    Must run after FixedTeamSizeMutator. Designed for 1v1.
    """

    BIG_PADS = [i for i, p in enumerate(BOOST_LOCATIONS) if p[2] > 72]
    MAX_DETOUR = 1.3

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        cars: List = list(state.cars.values())
        runner = random.choice(cars)
        s = 1.0 if runner.team_num == BLUE_TEAM else -1.0   # +1: attacks the orange goal (+y)
        fx, fy = ShotDrillMutator.FIELD_X, ShotDrillMutator.FIELD_Y

        # Fallback layout (always valid): up the side of the field through the mid-side pad.
        side = random.choice((-1.0, 1.0))
        pad_idx = next(i for i in self.BIG_PADS
                       if BOOST_LOCATIONS[i][1] == 0 and np.sign(BOOST_LOCATIONS[i][0]) == side)
        car_pos = np.array([side * 2600, -s * 1400])
        ball_xy = np.array([side * 800, s * 2200])
        for _ in range(500):   # rejection sampling: try random layouts until one fits
            idx = random.choice(self.BIG_PADS)
            pad = np.array(BOOST_LOCATIONS[idx][:2])
            a, b = random.uniform(-np.pi, np.pi), random.uniform(-np.pi, np.pi)
            car = pad + random.uniform(800, 2000) * np.array([np.cos(a), np.sin(a)])
            ball = pad + random.uniform(1200, 3000) * np.array([np.cos(b), np.sin(b)])
            if not (abs(car[0]) <= fx and abs(car[1]) <= fy
                    and abs(ball[0]) <= 3000 and abs(ball[1]) <= 4000 and s * ball[1] >= -1000):
                continue
            via_pad = np.linalg.norm(car - pad) + np.linalg.norm(pad - ball)
            if via_pad <= self.MAX_DETOUR * np.linalg.norm(ball - car):
                pad_idx, car_pos, ball_xy = idx, car, ball
                break

        pad = np.array(BOOST_LOCATIONS[pad_idx][:2])
        state.boost_pad_timers[pad_idx] = 0.0                  # make sure the pad is there
        state.ball.position = np.array([ball_xy[0], ball_xy[1], BALL_RESTING_HEIGHT], dtype=np.float32)
        state.ball.linear_velocity = np.array([random.uniform(-300, 300), random.uniform(-300, 300), 0.0],
                                              dtype=np.float32)
        state.ball.angular_velocity = np.zeros(3, dtype=np.float32)
        yaw = _yaw_toward(car_pos, pad) + np.radians(random.uniform(-30, 30))
        _place_car(runner, car_pos, yaw, random.uniform(0, 1200), random.uniform(0, 15))

        for car in cars:
            if car is runner:
                continue
            if random.random() < 0.5:   # goalkeeper
                dpos = np.array([random.uniform(-800, 800), s * random.uniform(4300, 4800)])
            else:                       # somewhere in its own half
                dpos = np.array([random.uniform(-3000, 3000), s * random.uniform(1000, 4500)])
            _place_car(car, dpos, _yaw_toward(dpos, ball_xy), 0.0, random.uniform(20, 100))


class CounterAttackDrillMutator(StateMutator[GameState]):
    """Defending a controlled attack (stage 7, ~236M).

    Real matches at 235.9M showed the bot now wins by placement and control (on target 22%,
    0 powershots). These drills practise that attack AND stopping it: in self-play the same
    bot is attacker and defender, so both sides learn at once (an arms race).

    - Attacker (random team): mid-field, ball 150-400 uu in front of it, both moving
      600-1200 uu/s toward the goal it attacks (+/-25 deg), 20-100 boost.
    - front_on=False, "chase-back": the defender is caught out, behind the play or beside it,
      moving 0-1400 uu/s roughly the same way, 0-100 boost (it has to catch up and recover).
    - front_on=True: the defender is waiting in its own goal, facing the ball, 20-100 boost
      (it has to hold position and time the challenge).
    Must run after FixedTeamSizeMutator. Designed for 1v1.
    """

    def __init__(self, front_on: bool = False):
        self.front_on = front_on

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        cars: List = list(state.cars.values())
        attacker = random.choice(cars)
        s = 1.0 if attacker.team_num == BLUE_TEAM else -1.0   # +1: attacks the orange goal (+y)
        fx, fy = ShotDrillMutator.FIELD_X, ShotDrillMutator.FIELD_Y
        goal = np.array([0.0, s * BACK_WALL_Y])

        lo, hi = (-500, 2000) if self.front_on else (-1500, 1500)
        att_pos = np.array([random.uniform(-2500, 2500), s * random.uniform(lo, hi)])
        heading = _yaw_toward(att_pos, goal) + np.radians(random.uniform(-25, 25))
        fwd = np.array([np.cos(heading), np.sin(heading)])
        speed = random.uniform(600, 1200)
        _place_car(attacker, att_pos, heading, speed, random.uniform(20, 100))

        ball_xy = att_pos + random.uniform(150, 400) * fwd
        state.ball.position = np.array([ball_xy[0], ball_xy[1], BALL_RESTING_HEIGHT], dtype=np.float32)
        ball_vel = fwd * speed * random.uniform(0.9, 1.1)   # rolling along with the attacker
        state.ball.linear_velocity = np.array([ball_vel[0], ball_vel[1], 0.0], dtype=np.float32)
        state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

        for car in cars:
            if car is attacker:
                continue
            if self.front_on:
                dpos = np.array([random.uniform(-800, 800), s * random.uniform(4300, 4800)])
                _place_car(car, dpos, _yaw_toward(dpos, ball_xy), 0.0, random.uniform(20, 100))
                continue
            side = np.array([-fwd[1], fwd[0]]) * random.choice((-1.0, 1.0))
            if random.random() < 0.5:   # behind the play
                dpos = att_pos - random.uniform(500, 1500) * fwd + random.uniform(-800, 800) * side
            else:                       # beside the play
                dpos = att_pos + random.uniform(800, 1800) * side + random.uniform(-500, 300) * fwd
            dpos[0] = np.clip(dpos[0], -fx, fx)
            dpos[1] = np.clip(dpos[1], -fy, fy)
            _place_car(car, dpos, heading + np.radians(random.uniform(-30, 30)),
                       random.uniform(0, 1400), random.uniform(0, 100))


class HighBallDrillMutator(StateMutator[GameState]):
    """A race for a HIGH ball (stage 9, ~404M): practise meeting it in the air instead of waiting.

    At 388-404M the bot let ~70% of high balls land before touching them, and Air touch alone
    (paid only for real air touches) stayed at ~0.3% of reward: successful air touches were too
    rare to learn from. This drill hands it many easy-to-medium chances, like the shot drills did.

    - Ball: away from the walls, 350-900 uu up, falling or lobbed (up to +600 uu/s up),
      drifting 0-600 uu/s sideways: it lands in roughly 0.7-2 s.
    - Near car (random team): 500-1300 uu from the ball, facing it (+/-20 deg), already moving
      400-1500 uu/s, 30-100 boost. It can get there first if it goes early.
    - Far car: 1500-3000 uu from the ball on a random side, facing it, 0-1200 uu/s, 20-100 boost.
      It learns to contest (or to recover) instead of watching.
    Then the episode plays on like any other. Must run after FixedTeamSizeMutator. Designed for 1v1.

    NOT USED YET. Tested at 404M (40 game min, drill-only starts): the bot took the drill's high
    ball in the air only 15% of the time, and paid air touches per car-minute didn't rise
    (1.02 vs 0.94 in normal starts): one chance per ~45 s episode, ignored. Try it once the bot
    actually goes for high balls (then the extra reps can help).
    """

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        cars: List = list(state.cars.values())
        near = random.choice(cars)
        fx, fy = ShotDrillMutator.FIELD_X, ShotDrillMutator.FIELD_Y

        ball_xy = np.array([random.uniform(-2500, 2500), random.uniform(-3300, 3300)])
        drift = random.uniform(0, 2 * np.pi)
        dspeed = random.uniform(0, 600)
        state.ball.position = np.array([ball_xy[0], ball_xy[1], random.uniform(350, 900)], dtype=np.float32)
        state.ball.linear_velocity = np.array([np.cos(drift) * dspeed, np.sin(drift) * dspeed,
                                               random.uniform(-300, 600)], dtype=np.float32)
        state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

        for car in cars:
            dmin, dmax = (500, 1300) if car is near else (1500, 3000)
            angle = random.uniform(-np.pi, np.pi)
            pos = ball_xy + random.uniform(dmin, dmax) * np.array([np.cos(angle), np.sin(angle)])
            pos[0] = np.clip(pos[0], -fx, fx)
            pos[1] = np.clip(pos[1], -fy, fy)
            yaw = _yaw_toward(pos, ball_xy) + np.radians(random.uniform(-20, 20))
            if car is near:
                _place_car(car, pos, yaw, random.uniform(400, 1500), random.uniform(30, 100))
            else:
                _place_car(car, pos, yaw, random.uniform(0, 1200), random.uniform(20, 100))


class BounceDrillMutator(StateMutator[GameState]):
    """Finish a BOUNCING ball (setup plan, rung 1, ~505M): as if the shooter had just popped it up.

    analysis/setup_check.py at 504.7M: off bouncing balls (110-190 uu) the bot's shots reach the goal
    in the air 6x as often as off rolling balls and score more per on-target shot, but it can't strike
    them: powershots 0.6% vs 5.3%, on target 30% vs 52%. A self-setup reward would pay too rarely
    (0.07 per car-min), so first the bot practises the FINISH, paid by the rewards it already has.

    - Ball: in the attacking half, 150-450 uu up, moving 200-900 uu/s roughly toward the goal it is
      attacked on (+/-40 deg) and -300..+500 uu/s vertically, so it is bouncing as the shooter arrives.
    - Shooter (random team): 900-2000 uu behind the ball on the goal->ball line (+/-25 deg), facing it,
      already moving 800-1800 uu/s, 30-100 boost.
    - Defender: like the shot drill, half the time in goal, half the time out of position in its own
      half, but never closer than 1500 uu to the ball (the shooter has space).
    Must run after FixedTeamSizeMutator (it moves existing cars). Designed for 1v1.

    messy=True (stage 14, ~535M): bounces like real games, from DIFFERENT ANGLES. Stage 13's clean drill
    made the bot stronger (65% vs 504.7M) but real-game bounce finishing didn't improve: the clean bounces
    were already easy (43% scored in 10 s). Real bounces go sideways or come back at the car, and the car
    isn't lined up. Same space as the clean drill (Raul: different angles, not more contested):
    - Ball: same height and vertical speed, but heading in ANY direction at 200-1100 uu/s.
    - Shooter: 900-2000 uu from the ball, 25-110 deg off the goal->ball line (either side, so never
      lined up), facing the ball (+/-20 deg), 500-1800 uu/s, 30-100 boost.
    """

    SPACE = 1500.0

    def __init__(self, messy: bool = False):
        self.messy = messy

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        cars: List = list(state.cars.values())
        shooter = random.choice(cars)
        self.last_shooter_team = shooter.team_num   # read by analysis scripts
        s = 1.0 if shooter.team_num == BLUE_TEAM else -1.0   # +1: attacks the orange goal (+y)
        goal = np.array([0.0, s * BACK_WALL_Y])
        fx, fy = ShotDrillMutator.FIELD_X, ShotDrillMutator.FIELD_Y

        ball_xy = np.array([random.uniform(-2500, 2500), s * random.uniform(500, 3300)])
        to_goal = goal - ball_xy
        if self.messy:
            heading = random.uniform(-np.pi, np.pi)
            hspeed = random.uniform(200, 1100)
        else:
            heading = np.arctan2(to_goal[1], to_goal[0]) + np.radians(random.uniform(-40, 40))
            hspeed = random.uniform(200, 900)
        state.ball.position = np.array([ball_xy[0], ball_xy[1], random.uniform(150, 450)], dtype=np.float32)
        state.ball.linear_velocity = np.array([np.cos(heading) * hspeed, np.sin(heading) * hspeed,
                                               random.uniform(-300, 500)], dtype=np.float32)
        state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

        away_from_goal = ball_xy - goal
        off = random.uniform(25, 110) * random.choice((-1, 1)) if self.messy else random.uniform(-25, 25)
        angle = np.arctan2(away_from_goal[1], away_from_goal[0]) + np.radians(off)
        pos = ball_xy + random.uniform(900, 2000) * np.array([np.cos(angle), np.sin(angle)])
        pos[0] = np.clip(pos[0], -fx, fx)
        pos[1] = np.clip(pos[1], -fy, fy)
        if self.messy:
            yaw = _yaw_toward(pos, ball_xy) + np.radians(random.uniform(-20, 20))
            _place_car(shooter, pos, yaw, random.uniform(500, 1800), random.uniform(30, 100))
        else:
            yaw = _yaw_toward(pos, ball_xy) + np.radians(random.uniform(-10, 10))
            _place_car(shooter, pos, yaw, random.uniform(800, 1800), random.uniform(30, 100))

        for car in cars:
            if car is shooter:
                continue
            for _ in range(20):   # keep the defender at least SPACE from the ball
                if random.random() < 0.5:   # goalkeeper
                    dpos = np.array([random.uniform(-800, 800), s * random.uniform(4300, 4800)])
                else:                       # out of position somewhere in its own half
                    dpos = np.array([random.uniform(-3000, 3000), s * random.uniform(1000, 4500)])
                if np.linalg.norm(dpos - ball_xy) >= self.SPACE:
                    break
            else:
                dpos = np.array([0.0, s * 4700.0])
            _place_car(car, dpos, _yaw_toward(dpos, ball_xy), 0.0, random.uniform(20, 100))


class ChipDefenseDrillMutator(StateMutator[GameState]):
    """A chip over the defender's head toward its goal (Raul, ~553M: playing the bot himself, chipping it
    over the bot is "a free goal every time"). NOT USED IN TRAINING YET: analysis/chip_test.py measures it.

    - Defender (random team): 2500-4500 uu out from its own goal line, |x| < 1500, facing upfield toward the
      ball, moving 0-1200 uu/s upfield (it was challenging), 20-100 boost.
    - Ball: 300-900 uu upfield of the defender, 200-450 uu up, lobbed back over the defender toward its goal
      mouth: 1000-1700 uu/s horizontally, +400..+800 uu/s up (peaks ~450-900 uu, over a jumping car's reach
      near the defender, but it can be met with a jump/aerial early or saved after turning back).
    - Attacker: 800-1800 uu behind the ball (upfield), facing the defender's goal, 1000-1800 uu/s: it just chipped it.
    Must run after FixedTeamSizeMutator (it moves existing cars). Designed for 1v1.
    """

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        cars: List = list(state.cars.values())
        defender = random.choice(cars)
        self.last_defender_team = defender.team_num   # read by analysis scripts
        d = -1.0 if defender.team_num == BLUE_TEAM else 1.0   # side of the defender's goal (blue goal is -y)
        u = -d                                                 # upfield, away from the defender's goal
        goal_y = d * BACK_WALL_Y
        fx, fy = ShotDrillMutator.FIELD_X, ShotDrillMutator.FIELD_Y

        dpos = np.array([random.uniform(-1500, 1500), goal_y + u * random.uniform(2500, 4500)])
        ball_xy = dpos + np.array([random.uniform(-400, 400), u * random.uniform(300, 900)])
        target = np.array([random.uniform(-700, 700), goal_y])
        to_target = (target - ball_xy) / np.linalg.norm(target - ball_xy)
        hspeed = random.uniform(1000, 1700)
        state.ball.position = np.array([ball_xy[0], ball_xy[1], random.uniform(200, 450)], dtype=np.float32)
        state.ball.linear_velocity = np.array([to_target[0] * hspeed, to_target[1] * hspeed,
                                               random.uniform(400, 800)], dtype=np.float32)
        state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

        yaw = _yaw_toward(dpos, ball_xy) + np.radians(random.uniform(-15, 15))
        _place_car(defender, dpos, yaw, random.uniform(0, 1200), random.uniform(20, 100))
        for car in cars:
            if car is defender:
                continue
            apos = ball_xy + np.array([random.uniform(-300, 300), u * random.uniform(800, 1800)])
            apos[0] = np.clip(apos[0], -fx, fx)
            apos[1] = np.clip(apos[1], -fy, fy)
            _place_car(car, apos, _yaw_toward(apos, target), random.uniform(1000, 1800), random.uniform(20, 100))
