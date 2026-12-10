"""Baseline: how does a checkpoint play high balls? Runs the bot vs itself in the TRAINING env
(stage 8 rewards, drills), sampled actions, and records every hit and every 'high ball' event.
Usage: python air_baseline.py <checkpoint folder> <game minutes> <out.npz>"""
import sys
sys.path.insert(0, r"C:\Users\Raul\rl-bot")
import numpy as np
import train
import reward_logging
from evaluate import load_policy, pick_action
from rlgym.rocket_league.common_values import BLUE_GOAL_BACK, ORANGE_GOAL_BACK

folder, minutes, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
train.WATCH = False
env = train.build_env().rlgym_env
policy, _, _ = load_policy(folder, "cpu")
import torch
torch.set_num_threads(4)

HIGH = 250.0       # ball centre above this = can't be touched from the ground (needs a jump)
GROUND = 110.0     # ball centre below this = ball is on the ground (radius ~92)
steps = int(minutes * 900)
hits = []          # per hit: ball z, car airborne, impulse factor, cos(ball vel, dir to own goal), car z, flip, car on wall
events = []        # high-ball events: (taken_in_air 0/1, seconds high before first touch or landing)
k = len(train.make_rewards(train.STAGE))
parts_sum = None
obs = env.reset()
prev_ball_vel = env.state.ball.linear_velocity.copy()
event_open, event_t = False, 0
for t in range(steps):
    actions = {a: pick_action(policy, o, True) for a, o in obs.items()}
    obs, rew, term, trunc = env.step(actions)
    st = env.state
    p = reward_logging._last_parts
    parts_sum = p[:k].copy() if parts_sum is None else parts_sum + p[:k]
    ball = st.ball
    z = float(ball.position[2])
    imp = float(np.linalg.norm(ball.linear_velocity - prev_ball_vel))
    touched = False
    for ag, car in st.cars.items():
        if car.ball_touches > 0:
            touched = True
            if imp >= 500:
                own = np.asarray(ORANGE_GOAL_BACK if car.is_orange else BLUE_GOAL_BACK, float)
                to_own = own - ball.position
                v = ball.linear_velocity
                cos_own = float(np.dot(v, to_own) / (np.linalg.norm(v) * np.linalg.norm(to_own) + 1e-9))
                cz = float(car.physics.position[2])
                on_wall = bool(car.on_ground and cz > 60)
                hits.append((z, 0 if car.on_ground else 1, min(imp / 1500, 1), cos_own, cz,
                             1 if car.is_flipping else 0, 1 if on_wall else 0))
    # high-ball events: ball goes above HIGH; ends at first touch (taken in air) or landing
    if not event_open and z > HIGH and not touched:
        event_open, event_t = True, 0
    elif event_open:
        event_t += 1
        if touched:
            events.append((1 if z > GROUND else 0, event_t / 15)); event_open = False
        elif z < GROUND:
            events.append((0, event_t / 15)); event_open = False
    prev_ball_vel = ball.linear_velocity.copy()
    if any(term.values()) or any(trunc.values()):
        obs = env.reset(); prev_ball_vel = env.state.ball.linear_velocity.copy(); event_open = False
np.savez(out, hits=np.array(hits), events=np.array(events), parts=parts_sum / steps, minutes=minutes,
         names=np.array([n for n, _, _ in train.make_rewards(train.STAGE)]))
H = np.array(hits); E = np.array(events)
print(f"{minutes:.0f} game min, {len(H)} hits ({len(H)/minutes/2:.1f} per car-min)")
print(f"ball height at hit: median {np.median(H[:,0]):.0f}, >250: {np.mean(H[:,0]>250):.1%}, >400: {np.mean(H[:,0]>400):.1%}")
print(f"car airborne at hit: {H[:,1].mean():.1%} | airborne AND ball >250: {np.mean((H[:,1]==1)&(H[:,0]>250)):.1%} | car on wall: {H[:,6].mean():.1%}")
print(f"high-ball events: {len(E)} ({len(E)/minutes:.1f}/min) | taken in the air before landing: {E[:,0].mean():.1%} | avg time high {E[:,1].mean():.2f}s")
