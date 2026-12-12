"""Setup check (step 0 of the "pop it up, then powershot the bounce" plan). Measurement only.

Plays a checkpoint vs itself in the TRAINING env (current STAGE, drills included, sampled actions) and answers:
  (a) FINISH: when the bot hits a ball that is bouncing / low in the air, is the shot better than off a
      rolling ball? (ball speed, powershots, on target, goals)
  (b) SETUP: how often does a car touch the ball and then hit it again itself (0.3-2.5 s later, nobody
      in between)? With space (opponent far from the ball at the first touch) or not? Does the first
      touch lift the ball, and what does the finish look like?
  (c) A candidate "Setup shot" reward: paid at the FINISH of a self-setup, only if the ball is off the
      ground at the hit and the shot is on target: power (ball speed / 4000, capped) x impulse factor.
      How often it would pay, how much, and its share of return variance at a few weights.
Usage: python analysis/setup_check.py <checkpoint folder> <game minutes> [save.npy]
(save.npy: also save the per-shot table, so parallel runs can be merged)"""
import sys
sys.path.insert(0, r"C:\Users\Raul\rl-bot")
import numpy as np
import train
from evaluate import load_policy, pick_action
from rewards import shot_info, goal_line_crossing, launch_angle_deg, impulse_factor, hit_setup
from rlgym.rocket_league.common_values import BALL_RADIUS
import torch
torch.set_num_threads(4)

folder, minutes = sys.argv[1], float(sys.argv[2])
train.WATCH = False
env = train.build_env().rlgym_env
policy, _, _ = load_policy(folder, "cpu")
names = [n for n, _, _ in train.make_rewards(train.STAGE)]
k = len(names)

HIT_MIN_IMPULSE = 500.0     # same as the training log
POWERSHOT_SPEED = 3000.0    # same as the training log
SETUP_MIN, SETUP_MAX = 5, 38   # steps between the two touches (0.33-2.5 s at 15 steps/s)
SPACE_DIST = 1500.0         # opponent this far (uu) from the ball at the first touch = "space"
LIFT_Z = 110.0              # ball centre above this at the finish = off the ground (radius ~92)
HEIGHTS = [(0, 110, "rolling (<110)"), (110, 190, "bouncing (110-190)"), (190, 300, "low air (190-300)"),
           (300, 9999, "high (>300)")]

# Wrap every training reward so we get signed per-car values (for the return-variance share).
signed = {}


def wrap(i, fn, w):
    orig = fn.get_rewards
    def g(agents, state, *a, **kw):
        r = orig(agents, state, *a, **kw)
        for ag, v in r.items():
            signed[(ag, i)] = v * w
        return r
    fn.get_rewards = g


for i, (fn, w) in enumerate(zip(env.reward_fn.reward_fns, env.reward_fn.weights)):
    wrap(i, fn, w)

# Per shot (hit heading toward the opponent's goal line):
#  0 ball z at hit, 1 ball speed after, 2 on target, 3 flipping, 4 setup kind (0 none, 1 flat first touch,
#  5 first touch lifted it > 10 deg), 5 space at first touch (1/0, -1 if no setup), 6 launch deg,
#  7 outcome (0 goal, 1 touched first, 2 other; -1 not on target), 8 arrives in the air (on target only),
#  9 car speed arriving, 10 line-up angle (car->ball vs ball->goal, deg)
shots = []
setups_all = 0              # every self-setup pair, shot or not
setups_space = 0
space_touches = 0           # touches made with space (opponent far) - the chances to set up
open_shot = None            # (index in shots, team of shooter)
last_touch = None           # (agent, step, launch deg of that touch, space at that touch)
prev_vel = None
prev_cars, prev_ball_pos = {}, None
pays = []
ep, returns = {}, []


def close_episode():
    for ag, rows in ep.items():
        R = np.array(rows); g = np.zeros(R.shape[1]); out = np.empty_like(R)
        for j in range(len(R) - 1, -1, -1):
            g = R[j] + 0.99 * g; out[j] = g
        returns.append(out)


def finish_open(outcome):
    global open_shot
    if open_shot is not None:
        shots[open_shot[0]][7] = outcome
        open_shot = None


steps = int(minutes * 900)
obs = env.reset()
prev_vel = env.state.ball.linear_velocity.copy()
prev_ball_pos = env.state.ball.position.copy()
for t in range(steps):
    actions = {a: pick_action(policy, o, True) for a, o in obs.items()}
    signed.clear()
    obs, rew, term, trunc = env.step(actions)
    st = env.state
    ball = st.ball
    imp = float(np.linalg.norm(ball.linear_velocity - prev_vel))
    touch_ids = [a for a, c in st.cars.items() if c.ball_touches > 0]
    pay = {a: 0.0 for a in st.cars}
    if st.goal_scored:
        if open_shot is not None:
            team = open_shot[1]
            finish_open(0 if (ball.position[1] > 0) == (team == 0) else 2)
    elif touch_ids and open_shot is not None:
        finish_open(1)
    if len(touch_ids) == 1 and not st.goal_scored:
        cid = touch_ids[0]
        car = st.cars[cid]
        others = [c for a, c in st.cars.items() if a != cid]
        opp_dist = min((float(np.linalg.norm(c.physics.position - ball.position)) for c in others), default=9999.0)
        space = opp_dist >= SPACE_DIST
        space_touches += space
        setup, setup_space = 0, -1
        if last_touch is not None and last_touch[0] == cid and SETUP_MIN <= t - last_touch[1] <= SETUP_MAX:
            setup = 2 if last_touch[2] > 10 else 1
            setup_space = int(last_touch[3])
        if imp >= HIT_MIN_IMPULSE:
            if setup:
                setups_all += 1
                setups_space += setup_space == 1
            attacks_orange = not car.is_orange
            cross = goal_line_crossing(ball, attacks_orange)
            if cross is not None:
                speed, _, _, on_t = shot_info(ball, attacks_orange)
                z = float(ball.position[2])
                cpos, cvel = prev_cars.get(cid, (car.physics.position, car.physics.linear_velocity))
                cspeed, lineup, _ = hit_setup(cpos, cvel, prev_ball_pos, car.is_flipping, attacks_orange)
                shots.append([z, speed, int(on_t), int(car.is_flipping), setup, setup_space,
                              launch_angle_deg(ball.linear_velocity), -1,
                              int(on_t and cross[1] > BALL_RADIUS), cspeed, lineup])
                if on_t:
                    open_shot = (len(shots) - 1, 1 if car.is_orange else 0)
                    if setup and z > LIFT_Z:   # candidate Setup shot pay
                        pay[cid] = min(speed / 4000.0, 1.0) * impulse_factor(prev_vel, ball.linear_velocity)
                        pays.append(pay[cid])
        v = np.asarray(ball.linear_velocity, float)
        # A dribble (continuous soft contact) keeps refreshing the first touch, so the pair is measured
        # from the LAST soft touch before the finish.
        last_touch = (cid, t, launch_angle_deg(v), space)
    elif len(touch_ids) > 1:
        last_touch = None
    for ag in st.cars:
        ep.setdefault(ag, []).append([signed.get((ag, i), 0.0) for i in range(k)] + [pay[ag]])
    prev_vel = ball.linear_velocity.copy()
    prev_ball_pos = ball.position.copy()
    prev_cars = {a: (c.physics.position.copy(), c.physics.linear_velocity.copy()) for a, c in st.cars.items()}
    if any(term.values()) or any(trunc.values()):
        finish_open(2)
        last_touch = None
        close_episode(); ep = {}
        obs = env.reset()
        prev_vel = env.state.ball.linear_velocity.copy()
        prev_ball_pos = env.state.ball.position.copy()
        prev_cars = {}
finish_open(2)
close_episode()

S = np.array(shots)
if len(sys.argv) > 3:
    np.save(sys.argv[3], S)
car_min = minutes * 2
print(f"{folder}  {minutes:.0f} game min, STAGE {train.STAGE}, {len(S)} shots ({len(S) / car_min:.1f} per car-min)")


def row(name, m):
    n = int(m.sum())
    if n < 5:
        print(f"  {name:<34} n={n}")
        return
    on = m & (S[:, 2] == 1)
    ps = on & (S[:, 1] >= POWERSHOT_SPEED)
    goals = on & (S[:, 7] == 0)
    print(f"  {name:<34} n={n:5d} {n / len(S):6.1%} | ball speed {np.median(S[m, 1]):5.0f} | "
          f"powershot {ps.sum() / n:5.1%} | on target {on.sum() / n:5.1%} | "
          f"goal per on-target {goals.sum() / max(on.sum(), 1):5.1%} | in the air {S[m, 8].sum() / max(on.sum(), 1):5.1%} | "
          f"mid-flip {S[m, 3].mean():5.1%} | car speed {np.median(S[m, 9]):5.0f} | line-up {np.median(S[m, 10]):3.0f} deg")


print("(a) FINISH quality by ball height at the hit ('in the air' = share of on-target shots reaching the line in the air):")
for lo, hi, name in HEIGHTS:
    row(name, (S[:, 0] >= lo) & (S[:, 0] < hi))
print("    off the ground (>110), flip vs no flip:")
for f, fname in [(1, "mid-flip"), (0, "no flip")]:
    row(f"off the ground, {fname}", (S[:, 0] >= LIFT_Z) & (S[:, 3] == f))
print(f"(b) SETUPS: self-setup pairs (same car, {SETUP_MIN / 15:.2f}-{SETUP_MAX / 15:.1f} s apart, nobody between), any hit: "
      f"{setups_all / car_min:.2f} per car-min, {setups_space / max(setups_all, 1):.0%} with space "
      f"(opponent >= {SPACE_DIST:.0f} uu from the ball at the first touch)")
print(f"    touches made with space: {space_touches / car_min:.1f} per car-min "
      f"-> {setups_space / max(space_touches, 1):.1%} of them became a self-setup hit")
for v, name in [(0, "no setup"), (1, "setup, flat first touch"), (2, "setup, first touch lifted (>10 deg)")]:
    row(name, S[:, 4] == v)
for sp, name in [(1, "setup WITH space"), (0, "setup, opponent near")]:
    row(name, (S[:, 4] > 0) & (S[:, 5] == sp))
row("setup + ball off the ground at finish", (S[:, 4] > 0) & (S[:, 0] >= LIFT_Z))
row("setup + off ground + space", (S[:, 4] > 0) & (S[:, 0] >= LIFT_Z) & (S[:, 5] == 1))

print("(c) candidate Setup shot reward (paid at the finish: setup + ball off the ground + on target; power x impulse):")
R = np.concatenate(returns)
base = R[:, :k].sum(1)
pays = np.array(pays) if pays else np.zeros(1)
print(f"    pays on {len(pays) if pays.any() else 0} finishes ({len(pays) / car_min if pays.any() else 0:.2f} per car-min), "
      f"avg {pays.mean():.3f} of the weight per paid finish; return std now {base.std():.1f}")
print(f"    {'weight':>6} {'pay/car-min':>12} {'per paid finish':>16} {'variance share':>15}")
for W in (60, 120, 180, 240):
    tot = base + W * R[:, k]
    share = np.cov(W * R[:, k], tot)[0, 1] / tot.var()
    print(f"    {W:>6} {W * pays.sum() / car_min:>12.1f} {W * pays.mean():>16.1f} {100 * share:>14.2f}%")
