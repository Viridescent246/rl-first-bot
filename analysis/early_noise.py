"""Run a checkpoint vs itself in the training env and measure, for the candidate AirTouchReward:
how often it pays, how much, and what share of the RETURN VARIANCE (noise) it adds at several weights.
Also compares a 'time until landing' variant. Usage: python air_noise.py <ckpt> <minutes>"""
import sys
sys.path.insert(0, r"C:\Users\Raul\rl-bot")
import numpy as np
import train
from evaluate import load_policy, pick_action
from rewards import AirTouchReward, EarlyTouchReward, impulse_factor
import torch
torch.set_num_threads(4)

folder, minutes = sys.argv[1], float(sys.argv[2])
train.WATCH = False
train.STAGE = 9
env = train.build_env().rlgym_env
policy, _, _ = load_policy(folder, "cpu")
names = [n for n, _, _ in train.make_rewards(train.STAGE)]
k = len(names)
combined = env.reward_fn
signed = {}


def wrap(i, fn, w):
    orig = fn.get_rewards
    def g(agents, state, *a, **kw):
        r = orig(agents, state, *a, **kw)
        for ag, v in r.items():
            signed[(ag, i)] = v * w
        return r
    fn.get_rewards = g


for i, (fn, w) in enumerate(zip(combined.reward_fns, combined.weights)):
    wrap(i, fn, w)

air = EarlyTouchReward()
G = 650.0
steps = int(minutes * 900)
obs = env.reset(); air.reset(list(env.state.cars), env.state, {})
prev_vel = env.state.ball.linear_velocity.copy(); prev_pos = env.state.ball.position.copy()
ep = {}          # agent -> list of per-step vectors [k components, air, tland]
returns = []
air_pays, tland_pays, tland_low = [], [], 0.0


def close_episode():
    for ag, rows in ep.items():
        R = np.array(rows); g = np.zeros(R.shape[1]); out = np.empty_like(R)
        for j in range(len(R) - 1, -1, -1):
            g = R[j] + 0.99 * g; out[j] = g
        returns.append(out)


for t in range(steps):
    actions = {a: pick_action(policy, o, True) for a, o in obs.items()}
    signed.clear()
    obs, rew, term, trunc = env.step(actions)
    st = env.state
    a_r = air.get_rewards(list(st.cars), st, term, trunc, {})
    imp = impulse_factor(prev_vel, st.ball.linear_velocity)
    for ag, car in st.cars.items():
        row = [signed.get((ag, i), 0.0) for i in range(k)] + [a_r[ag], 0.0]
        if car.ball_touches > 0 and not car.on_ground:
            # variant: time the ball would have stayed up (before this touch), capped at 1.5 s, no height gate
            z0, vz = float(prev_pos[2]) - 93.0, float(prev_vel[2])
            t_land = (vz + np.sqrt(max(vz * vz + 2 * G * max(z0, 0.0), 0.0))) / G if z0 > 0 else 0.0
            tl = min(t_land / 1.5, 1.0) * imp * AirTouchReward.direction_factor(st.ball.position, st.ball.linear_velocity, car.is_orange)
            row[-1] = tl
            if tl > 0:
                tland_pays.append(tl)
                if st.ball.position[2] < 190: tland_low += tl
        if a_r[ag] > 0:
            air_pays.append(a_r[ag])
        ep.setdefault(ag, []).append(row)
    prev_vel = st.ball.linear_velocity.copy(); prev_pos = st.ball.position.copy()
    if any(term.values()) or any(trunc.values()):
        close_episode(); ep = {}
        obs = env.reset(); air.reset(list(env.state.cars), env.state, {})
        prev_vel = env.state.ball.linear_velocity.copy(); prev_pos = env.state.ball.position.copy()
close_episode()
R = np.concatenate(returns)
base = R[:, :k].sum(1)
car_min = minutes * 2
print(f"{minutes:.0f} game min | EarlyTouch pays on {len(air_pays)} touches ({len(air_pays)/car_min:.2f} per car-min), "
      f"avg {np.mean(air_pays):.3f} per paid touch, max {np.max(air_pays):.2f}")
print(f"t_land variant: pays on {len(tland_pays)} touches, {100*tland_low/max(sum(tland_pays),1e-9):.0f}% of its pay goes to touches with ball < 190 uu (ground reach)")
print(f"current stage 9 return std: {base.std():.1f}")
print(f"{'weight':>6} {'air/car-min':>12} {'share of reward size':>21} {'air share of variance':>22} {'total std':>10}")
size_total = np.abs(R[:, :k]).sum()  # not used; use per-step sizes below
for W in (10, 20, 30, 40, 60, 80):
    tot = base + W * R[:, k]
    share = np.cov(W * R[:, k], tot)[0, 1] / tot.var()
    per_min = W * np.sum(air_pays) / car_min
    print(f"{W:>6} {per_min:>12.1f} {'':>21} {100*share:>21.2f}% {tot.std():>10.1f}")
for W in (20, 40):
    tot = base + W * R[:, k + 1]
    share = np.cov(W * R[:, k + 1], tot)[0, 1] / tot.var()
    print(f"t_land variant W={W}: share of variance {100*share:.2f}%")
print("variance shares of existing rewards:")
for i, n in enumerate(names):
    print(f"  {n:<18}{100*np.cov(R[:, i], base)[0,1]/base.var():6.1f}%")
