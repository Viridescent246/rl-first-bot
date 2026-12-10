"""How high does the bot shoot? Runs a checkpoint vs itself in the TRAINING env (current STAGE,
drills included, sampled actions) and records every hit, where shots would cross the goal line,
and what happened to each on-target shot (goal / touched by someone first / other).
Usage: python analysis/shot_height.py <checkpoint folder> <game minutes>"""
import sys
sys.path.insert(0, r"C:\Users\Raul\rl-bot")
import numpy as np
import train
from evaluate import load_policy, pick_action
from rewards import shot_info, GRAVITY_Z
from rlgym.rocket_league.common_values import BACK_WALL_Y, GOAL_HEIGHT, BALL_RADIUS

folder, minutes = sys.argv[1], float(sys.argv[2])
train.WATCH = False
env = train.build_env().rlgym_env
policy, _, _ = load_policy(folder, "cpu")
import torch
torch.set_num_threads(4)

# Net thirds by ball CENTRE height where it crosses the goal line (goal is 643 tall).
LOW_TOP, MID_TOP = GOAL_HEIGHT / 3, 2 * GOAL_HEIGHT / 3   # 214, 428
BINS = ["bounces first", "low third", "middle third", "upper third"]


def crossing(ball, attacks_orange):
    """Ball centre height where its flight (with gravity) crosses that goal line; None if not heading there."""
    pos, vel = np.asarray(ball.position, float), np.asarray(ball.linear_velocity, float)
    goal_y = BACK_WALL_Y if attacks_orange else -BACK_WALL_Y
    if (goal_y - pos[1]) * vel[1] <= 0:
        return None
    t = (goal_y - pos[1]) / vel[1]
    return pos[2] + vel[2] * t - 0.5 * GRAVITY_Z * t * t


def bin_of(z):
    if z <= BALL_RADIUS:
        return 0
    return 1 if z < LOW_TOP else (2 if z < MID_TOP else 3)


steps = int(minutes * 900)
ball_z = np.zeros(steps)
hits = []      # per hit toward the opponent's goal line: launch angle (deg), ball z at hit, car airborne, flipping, on target, cross z, setup
# "setup" = this car also made the previous touch, less than 2 s ago, and nobody else touched in between
# (it set the ball up for itself), split by whether that first touch sent the ball up (launch > 10 deg)
last_touch = None   # (car id, step, launch angle of that touch)
prev_car_vel = {}    # agent -> car velocity last step (speed arriving at the ball)
shots = []     # per on-target shot: (bin, outcome) outcome 0 goal, 1 touched first, 2 other (missed / episode cut)
goals_z = []   # ball z on the step a goal is scored
open_shot = None   # (bin, team of shooter)
obs = env.reset()
prev_vel = env.state.ball.linear_velocity.copy()
for t in range(steps):
    actions = {a: pick_action(policy, o, True) for a, o in obs.items()}
    obs, rew, term, trunc = env.step(actions)
    st = env.state
    ball = st.ball
    ball_z[t] = ball.position[2]
    imp = float(np.linalg.norm(ball.linear_velocity - prev_vel))
    touchers = [car for car in st.cars.values() if car.ball_touches > 0]
    if st.goal_scored:
        goals_z.append(float(ball.position[2]))
        if open_shot is not None:
            scored_on_orange = ball.position[1] > 0
            shots.append((open_shot[0], 0 if scored_on_orange == (open_shot[1] == 0) else 2))
            open_shot = None
    elif touchers and open_shot is not None:
        shots.append((open_shot[0], 1))
        open_shot = None
    setup = 0
    if touchers and imp >= 500 and not st.goal_scored:
        car = touchers[0]
        cid = [a for a, c in st.cars.items() if c is car][0]
        if last_touch is not None and last_touch[0] == cid and t - last_touch[1] <= 30:
            setup = 2 if last_touch[2] > 10 else 1
        attacks_orange = not car.is_orange
        z_cross = crossing(ball, attacks_orange)
        if z_cross is not None:
            v = np.asarray(ball.linear_velocity, float)
            angle = float(np.degrees(np.arctan2(v[2], np.linalg.norm(v[:2]))))
            on_t = shot_info(ball, attacks_orange)[3]
            dv = np.asarray(ball.linear_velocity, float) - np.asarray(prev_vel, float)
            push = float(np.degrees(np.arctan2(dv[2], np.linalg.norm(dv[:2]) + 1e-9)))  # >0 = hit from below
            cspeed = float(np.linalg.norm(prev_car_vel.get(cid, car.physics.linear_velocity)))
            hits.append((angle, float(ball.position[2]), 0 if car.on_ground else 1,
                         1 if car.is_flipping else 0, 1 if on_t else 0, z_cross, setup, push, cspeed,
                         float(np.linalg.norm(ball.linear_velocity))))
            if on_t:
                open_shot = (bin_of(z_cross), 1 if car.is_orange else 0)
    if touchers:
        v = np.asarray(ball.linear_velocity, float)
        ids = [a for a, c in st.cars.items() if c.ball_touches > 0]
        last_touch = (ids[0] if len(ids) == 1 else None, t, float(np.degrees(np.arctan2(v[2], np.linalg.norm(v[:2]) + 1e-9))))
    prev_vel = ball.linear_velocity.copy()
    prev_car_vel = {a: c.physics.linear_velocity.copy() for a, c in st.cars.items()}
    if any(term.values()) or any(trunc.values()):
        last_touch = None
        if open_shot is not None:
            shots.append((open_shot[0], 2))
            open_shot = None
        obs = env.reset()
        prev_vel = env.state.ball.linear_velocity.copy()

H, S, G = np.array(hits), np.array(shots), np.array(goals_z)
print(f"{folder}  {minutes:.0f} game min")
print(f"ball height over time: >200 uu {np.mean(ball_z > 200):.1%} | >400 {np.mean(ball_z > 400):.1%} | "
      f">643 (above crossbar) {np.mean(ball_z > 643):.1%} | median {np.median(ball_z):.0f}")
print(f"hits heading toward the opponent's goal line: {len(H)} ({len(H) / minutes / 2:.1f} per car-min)")
print(f"launch angle after hit (deg up): median {np.median(H[:, 0]):.1f} | >10 deg {np.mean(H[:, 0] > 10):.1%} | "
      f">20 deg {np.mean(H[:, 0] > 20):.1%} | going down {np.mean(H[:, 0] < 0):.1%}")
for name, m in [("car on ground", H[:, 2] == 0), ("car airborne", H[:, 2] == 1),
                ("mid-flip", H[:, 3] == 1), ("not flipping", H[:, 3] == 0)]:
    if m.any():
        print(f"  {name:<14} {m.mean():5.1%} of hits | median launch {np.median(H[m, 0]):5.1f} deg | "
              f">10 deg {np.mean(H[m, 0] > 10):5.1%}")
on = H[:, 4] == 1
print(f"on-target hits: {on.sum()} ({on.mean():.1%} of these hits) -> where they cross the goal line:")
for b, name in enumerate(BINS):
    m = S[:, 0] == b if len(S) else np.array([], bool)
    n = int(m.sum())
    if n:
        g, tch, oth = (np.mean(S[m, 1] == k) for k in (0, 1, 2))
        print(f"  {name:<14} {n / len(S):5.1%} of shots (n={n:4d}) | goal {g:5.1%} | touched first {tch:5.1%} | other {oth:5.1%}")
    else:
        print(f"  {name:<14}  0 shots")
if len(G):
    print(f"goals: {len(G)} | ball centre height when it went in: median {np.median(G):.0f} | "
          f"upper third (>{MID_TOP:.0f}) {np.mean(G > MID_TOP):.1%} | low (<{LOW_TOP:.0f}) {np.mean(G < LOW_TOP):.1%}")
print("launch angle by ball height at the hit:")
for lo, hi, name in [(0, 110, "rolling (<110)"), (110, 190, "bouncing (110-190)"), (190, 300, "low air (190-300)"), (300, 9999, "high (>300)")]:
    m = (H[:, 1] >= lo) & (H[:, 1] < hi)
    if m.any():
        air = m & (H[:, 4] == 1) & (H[:, 5] > BALL_RADIUS)
        print(f"  {name:<20} {m.mean():5.1%} of shots | median launch {np.median(H[m, 0]):5.1f} deg | >10 deg {np.mean(H[m, 0] > 10):5.1%} | "
              f"on target AND arriving in the air {air.sum() / m.sum():5.1%}")
print("self setups (same car touched it < 2 s before, nobody in between):")
for v, name in [(0, "no setup"), (1, "setup, flat first touch"), (2, "setup, first touch lifted it (>10 deg)")]:
    m = H[:, 6] == v
    if m.any():
        air = m & (H[:, 4] == 1) & (H[:, 5] > BALL_RADIUS)
        print(f"  {name:<40} {m.mean():5.1%} of shots | median launch {np.median(H[m, 0]):5.1f} | on target {H[m, 4].mean():5.1%} | "
              f"on target AND arriving in the air {air.sum() / m.sum():5.1%}")
print("HIT FROM BELOW: push angle = direction of the velocity change the hit gave the ball (deg up; >0 = struck below centre)")
print(f"  all shots: median push {np.median(H[:, 7]):.1f} deg | push > 10 deg {np.mean(H[:, 7] > 10):.1%} | "
      f"corr(push, launch) {np.corrcoef(H[:, 7], H[:, 0])[0, 1]:.2f}")
for lo, hi, name in [(-90, 0, "push down (<0)"), (0, 10, "push 0-10"), (10, 25, "push 10-25"), (25, 90, "push >25")]:
    m = (H[:, 7] >= lo) & (H[:, 7] < hi)
    if m.any():
        air = m & (H[:, 4] == 1) & (H[:, 5] > BALL_RADIUS)
        print(f"  {name:<16} {m.mean():5.1%} of shots | median launch {np.median(H[m, 0]):5.1f} | on target {H[m, 4].mean():5.1%} | "
              f"on target AND in the air {air.sum() / m.sum():5.1%} | median car speed {np.median(H[m, 8]):5.0f}")
print("flip vs no flip, by car speed (does driving in fast lift it?):")
for lo, hi in [(0, 1000), (1000, 1400), (1400, 1600), (1600, 1800), (1800, 2000), (2000, 3000)]:
    for f, fname in [(1, "mid-flip"), (0, "no flip")]:
        m = (H[:, 8] >= lo) & (H[:, 8] < hi) & (H[:, 3] == f)
        if m.sum() >= 10:
            air = m & (H[:, 4] == 1) & (H[:, 5] > BALL_RADIUS)
            print(f"  car {lo:>4}-{hi:<4} {fname:<9} n={int(m.sum()):4d} | median push {np.median(H[m, 7]):5.1f} | median launch {np.median(H[m, 0]):5.1f} | "
                  f"on target {H[m, 4].mean():5.1%} | on target AND in the air {air.sum() / m.sum():5.1%} | ball speed {np.median(H[m, 9]):5.0f}")
print("rolling balls only (<110 uu), no flip vs flip:")
for f, fname in [(1, "mid-flip"), (0, "no flip")]:
    m = (H[:, 1] < 110) & (H[:, 3] == f)
    if m.sum() >= 10:
        print(f"  {fname:<9} n={int(m.sum()):4d} | median push {np.median(H[m, 7]):5.1f} | median launch {np.median(H[m, 0]):5.1f} | "
              f">10 deg {np.mean(H[m, 0] > 10):5.1%} | median car speed {np.median(H[m, 8]):5.0f} | median ball speed after {np.median(H[m, 9]):5.0f} | "
              f"on target {H[m, 4].mean():5.1%}")
