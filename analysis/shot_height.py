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
hits = []      # per hit toward the opponent's half: launch angle (deg), ball z at hit, car airborne, flipping, on target, cross z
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
    if touchers and imp >= 500 and not st.goal_scored:
        car = touchers[0]
        attacks_orange = not car.is_orange
        z_cross = crossing(ball, attacks_orange)
        if z_cross is not None:
            v = np.asarray(ball.linear_velocity, float)
            angle = float(np.degrees(np.arctan2(v[2], np.linalg.norm(v[:2]))))
            on_t = shot_info(ball, attacks_orange)[3]
            hits.append((angle, float(ball.position[2]), 0 if car.on_ground else 1,
                         1 if car.is_flipping else 0, 1 if on_t else 0, z_cross))
            if on_t:
                open_shot = (bin_of(z_cross), 1 if car.is_orange else 0)
    prev_vel = ball.linear_velocity.copy()
    if any(term.values()) or any(trunc.values()):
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
