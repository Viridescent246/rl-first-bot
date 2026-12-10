"""Run a checkpoint vs itself in the training env (stage 10) and measure, for the candidate ShotLiftReward:
how often it pays, how much, and what share of the RETURN VARIANCE (noise) it adds at several weights.
Usage: python analysis/lift_noise.py <ckpt> <minutes>"""
import sys
sys.path.insert(0, r"C:\Users\Raul\rl-bot")
import numpy as np
import train
from evaluate import load_policy, pick_action
from rewards import ShotLiftReward, launch_angle_deg
import torch
torch.set_num_threads(4)

folder, minutes = sys.argv[1], float(sys.argv[2])
train.WATCH = False
train.STAGE = 10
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

lift = ShotLiftReward()
steps = int(minutes * 900)
obs = env.reset(); lift.reset(list(env.state.cars), env.state, {})
ep, returns, pays, angles = {}, [], [], []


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
    l_r = lift.get_rewards(list(st.cars), st, term, trunc, {})
    for ag in st.cars:
        if l_r[ag] > 0:
            pays.append(l_r[ag]); angles.append(launch_angle_deg(st.ball.linear_velocity))
        ep.setdefault(ag, []).append([signed.get((ag, i), 0.0) for i in range(k)] + [l_r[ag]])
    if any(term.values()) or any(trunc.values()):
        close_episode(); ep = {}
        obs = env.reset(); lift.reset(list(env.state.cars), env.state, {})
close_episode()
R = np.concatenate(returns)
base = R[:, :k].sum(1)
car_min = minutes * 2
pays = np.array(pays)
print(f"{minutes:.0f} game min | Shot lift pays on {len(pays)} touches ({len(pays)/car_min:.2f} per car-min), "
      f"avg {pays.mean():.3f} per paid touch (max 1), median launch of paid touches {np.median(angles):.0f} deg")
print(f"stage 10 return std: {base.std():.1f}")
print(f"{'weight':>6} {'pay/car-min':>12} {'avg per paid touch':>19} {'lift share of variance':>23}")
for W in (15, 30, 45, 60, 90):
    tot = base + W * R[:, k]
    share = np.cov(W * R[:, k], tot)[0, 1] / tot.var()
    print(f"{W:>6} {W * pays.sum() / car_min:>12.1f} {W * pays.mean():>19.1f} {100*share:>22.2f}%")
print("variance shares of existing rewards:")
for i, n in enumerate(names):
    print(f"  {n:<18}{100*np.cov(R[:, i], base)[0,1]/base.var():6.1f}%")
