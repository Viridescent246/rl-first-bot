"""Check a reward STAGE against scripted drivers before training with it.

Usage (venv active, in the rl-bot folder):
    python test_rewards.py            # tests the STAGE set in train.py
    python test_rewards.py 3          # tests another stage

Both cars use the same scripted driver, one driver at a time:
    idle    presses nothing
    random  presses random buttons (what a fresh bot does)
    chaser  drives at the ball at full speed and keeps pushing it (can it farm contact?)
    liner   drives round to a spot behind the ball first, then hits it toward their goal
    jumper  chaser that jumps to meet high balls (air play)    hopper  chaser that jumps all the time (farm test)
A good warm-up reward pays the chaser far more than random, and random a little more than idle.
"""
import sys

import numpy as np

import reward_logging
import train
from rlgym.rocket_league.action_parsers import LookupTableAction

TABLE = LookupTableAction.make_lookup_table()  # rows: throttle, steer, pitch, yaw, roll, jump, boost, handbrake
STEPS = 9000                                   # 10 game minutes per driver (15 steps per second)


def find_action(throttle, steer, boost):
    for i, row in enumerate(TABLE):
        if (row[0], row[1], row[5], row[6], row[7]) == (throttle, steer, 0, boost, 0):
            return i
    raise ValueError("no such action")


IDLE = find_action(0, 0, 0)
CHASE = {s: find_action(1, s, 1) for s in (-1, 0, 1)}
CHASE_SLOW = {s: find_action(1, s, 0) for s in (-1, 0, 1)}  # no boost


def chaser(car, ball):
    to_ball = ball.position[:2] - car.physics.position[:2]
    fwd = car.physics.forward[:2]
    cross = fwd[0] * to_ball[1] - fwd[1] * to_ball[0]          # >0: ball is to the left
    angle = np.arctan2(cross, np.dot(fwd, to_ball))
    steer = 0 if abs(angle) < 0.15 else (1 if angle > 0 else -1)  # RL: steer +1 turns left? fixed below
    return CHASE[steer * STEER_SIGN]


STEER_SIGN = 1


def liner(car, ball):
    """Like the chaser, but first drives to a spot BEHIND the ball (goal-side opposite),
    so it hits with car, ball and goal in a line: a scripted 'line up' (powershot step 1)."""
    goal = np.array([0.0, -5120.0 if car.is_orange else 5120.0])
    ball_xy, car_xy = ball.position[:2], car.physics.position[:2]
    back = ball_xy - goal
    back /= max(np.linalg.norm(back), 1e-6)
    spot = ball_xy + 900 * back
    to_ball = ball_xy - car_xy
    lined_up = np.dot(to_ball / max(np.linalg.norm(to_ball), 1e-6), -back) > 0.9
    target = ball.position if lined_up else np.array([spot[0], spot[1], 0.0])

    class _P:   # chaser() only needs .position
        position = target
    return chaser(car, _P)


BIG_PADS = np.array([[-3072, -4096], [3072, -4096], [-3584, 0], [3584, 0], [-3072, 4096], [3072, 4096]], dtype=float)


def grabber(car, ball):
    """Chaser that refuels: below 30 boost it detours to the nearest big pad first."""
    if car.boost_amount < 30:
        pad = BIG_PADS[np.argmin(np.linalg.norm(BIG_PADS - car.physics.position[:2], axis=1))]

        class _P:
            position = np.array([pad[0], pad[1], 0.0])
        return chaser(car, _P)
    return chaser(car, ball)


from rlgym.rocket_league.common_values import BOOST_LOCATIONS as _BL
_PADS = np.array([p[:2] for p in _BL], dtype=float)


def padchaser(car, ball, pad_timers):
    """Chaser that grabs pads ON THE WAY: below 50 boost, an available pad within 900 uu and
    within 70 deg of its heading -> drive over it first, otherwise chase the ball."""
    if car.boost_amount < 50:
        pos = car.physics.position[:2]
        fwd = car.physics.forward[:2] / max(np.linalg.norm(car.physics.forward[:2]), 1e-6)
        best = None
        for i in np.nonzero(np.asarray(pad_timers) == 0)[0]:
            d = _PADS[i] - pos
            dist = np.linalg.norm(d)
            if 50 < dist < 900 and np.dot(d / dist, fwd) > np.cos(np.radians(70)):
                if best is None or dist < best[0]:
                    best = (dist, _PADS[i])
        if best is not None:
            class _P:
                position = np.array([best[1][0], best[1][1], 0.0])
            return chaser(car, _P)
    return chaser(car, ball)


CIRCLE = find_action(1, 1, 0)   # full throttle, full steer, no boost: drives in circles


def _jump_action(steer):
    """Full throttle + jump + boost, no pitch/roll. The lookup table has no steering while
    jumping, so every steer direction maps to the same straight jump."""
    for i, row in enumerate(TABLE):
        if (row[0], row[2], row[4], row[5], row[6]) == (1, 0, 0, 1, 1):
            return i
    raise ValueError("no jump action")


JUMP = None   # filled in lazily (steer -> action index)


def jumper(car, ball):
    """Chaser that goes for HIGH balls: when the ball is up (200-700 uu) and close ahead, it jumps
    and holds jump (a scripted 'meet it in the air'). Otherwise it chases on the ground."""
    global JUMP
    if JUMP is None:
        JUMP = {s: _jump_action(s) for s in (-1, 0, 1)}
    a = chaser(car, ball)
    steer = [k for k, v in CHASE.items() if v == a][0]
    d = np.linalg.norm(ball.position[:2] - car.physics.position[:2])
    z = ball.position[2]
    if 200 < z < 700 and d < 250 + 0.8 * z:
        return JUMP[steer]
    return a


def hopper(car, ball):
    """Farm test: chaser that jumps EVERY time it can, whatever the ball is doing (brainless jumping)."""
    global JUMP
    if JUMP is None:
        JUMP = {s: _jump_action(s) for s in (-1, 0, 1)}
    a = chaser(car, ball)
    steer = [k for k, v in CHASE.items() if v == a][0]
    return JUMP[steer]


def keeper(car, ball):
    """Scripted goalkeeper: waits on the line between its own goal and the ball, ~700 uu out,
    and only attacks the ball once it comes within 1,500 uu of its goal."""
    own_goal = np.array([0.0, 5120.0 if car.is_orange else -5120.0])
    ball_xy = ball.position[:2]
    if np.linalg.norm(ball_xy - own_goal) < 1500:
        return chaser(car, ball)
    out = ball_xy - own_goal
    spot = own_goal + 700 * out / max(np.linalg.norm(out), 1e-6)

    class _P:
        position = np.array([spot[0], spot[1], 0.0])
    if np.linalg.norm(car.physics.position[:2] - spot) < 250:
        return IDLE   # in position: wait
    return chaser(car, _P)


def run(env, driver):
    rng = np.random.default_rng(0)
    names = [n for n, _, _ in train.make_rewards(train.STAGE)]
    k = len(names)
    totals = np.zeros(k)
    contacts = hits = saves = boost_hits = 0
    economy = np.zeros(6)
    air = np.zeros(4)
    steps_stats = np.zeros(3)   # car speed, line-up angle, mid-flip (sums over hits)
    env.reset()
    for _ in range(STEPS):
        state = env.state
        actions = {}
        for agent, car in state.cars.items():
            if driver == "idle":
                a = IDLE
            elif driver == "random":
                a = int(rng.integers(len(TABLE)))
            elif driver == "slowchase":   # chaser without boost: arrives slower
                a = CHASE_SLOW[[k for k, v in CHASE.items() if v == chaser(car, state.ball)][0]]
            elif driver == "padchaser":
                a = padchaser(car, state.ball, state.boost_pad_timers)
            elif driver == "jumper":
                a = jumper(car, state.ball)
            elif driver == "hopper":
                a = hopper(car, state.ball)
            elif driver == "circle":
                a = CIRCLE
            elif driver == "grabber":
                a = grabber(car, state.ball)
            elif driver == "liner":
                a = liner(car, state.ball)
            elif driver == "duel":     # blue shoots (liner), orange keeps goal
                a = keeper(car, state.ball) if car.is_orange else liner(car, state.ball)
            elif driver == "duel-nokeeper":   # same shooter, orange just idles
                a = IDLE if car.is_orange else liner(car, state.ball)
            else:
                a = chaser(car, state.ball)
            actions[agent] = np.array([a])
        _, _, terminated, truncated = env.step(actions)
        parts = reward_logging._last_parts
        totals += parts[:k]
        contacts += parts[k + 1]
        hits += parts[k + 2]
        steps_stats += parts[k + 6:k + 9]
        saves += parts[k + 9]
        boost_hits += parts[k + 10]
        economy += parts[k + 11:k + 17]   # per car: collected, used, wasted, empty, big, small
        air += parts[k + 17:k + 21]       # air hits, ball height sum, high balls taken / landed
        if any(terminated.values()) or any(truncated.values()):
            env.reset()
    minutes = STEPS / 900
    per_min = totals / minutes
    print(f"\n{driver}: contact steps/min {contacts / minutes / 2:.1f} | hits/min {hits / minutes / 2:.1f} "
          f"(per car) | saves/min {saves / minutes:.2f} (both cars) | total reward/min per car {per_min.sum():.0f}")
    if hits:
        print(f"    powershot steps at hit: line-up {steps_stats[1] / hits:.0f} deg | "
              f"car speed {steps_stats[0] / hits:.0f} uu/s | mid-flip {100 * steps_stats[2] / hits:.1f}% | "
              f"boost {boost_hits / hits:.0f}")
    c, u, w, e, big, small = economy
    print(f"    boost economy per car-minute: collected {c / minutes:.0f} | used {u / minutes:.0f} "
          f"(wasted {100 * w / u if u else 0:.0f}%) | pads big {big / minutes:.2f} small {small / minutes:.2f} | "
          f"empty tank {100 * e / STEPS:.0f}% of time")
    high = air[2] + air[3]
    if hits:
        print(f"    air play: air hits {100 * air[0] / hits:.1f}% of hits | ball height at hit {air[1] / hits:.0f} | "
              f"high balls/min {high / minutes:.1f}, taken in the air {100 * air[2] / high if high else 0:.0f}%")
    for name, v in zip(names, per_min):
        print(f"    {name:<16}{v:>9.1f}/min  ({100 * v / max(per_min.sum(), 1e-9):4.1f}%)")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        train.STAGE = int(sys.argv[1])
    train.WATCH = False
    env = train.build_env().rlgym_env

    # Figure out which steer sign turns LEFT, by physics rather than by luck: drive with steer +1
    # for 1 s and see which way the car's nose turned. (The old "try both, keep the one that
    # touches more" test was random: drill starts differ, so it sometimes picked the wrong sign.)
    turns = []
    for _ in range(5):
        env.reset()
        agent = next(iter(env.state.cars))
        before = env.state.cars[agent].physics.forward[:2].copy()
        for _ in range(15):
            env.step({a: np.array([CHASE[1]]) for a in env.state.cars})
        after = env.state.cars[agent].physics.forward[:2]
        turns.append(np.sign(before[0] * after[1] - before[1] * after[0]))   # >0: turned left
    globals()["STEER_SIGN"] = 1 if sum(turns) > 0 else -1

    print(f"Testing STAGE {train.STAGE} reward set")
    for driver in (sys.argv[2].split(",") if len(sys.argv) > 2 else ("idle", "random", "chaser", "liner")):
        run(env, driver)
