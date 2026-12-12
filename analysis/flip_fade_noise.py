"""Stage 12 check: play a checkpoint vs itself in the stage 11 training env and score every touch with
BOTH Power touch versions (stage 11: flip bonus always; stage 12: flip bonus fades out with car speed).
Prints how much the fade takes away, from which hits (by car speed), and what it does to return noise.
Usage: python analysis/flip_fade_noise.py <ckpt> <minutes>"""
import sys
sys.path.insert(0, r"C:\Users\Raul\rl-bot")
import numpy as np
import train
from evaluate import load_policy, pick_action
from rewards import PowerTouchReward
import torch
torch.set_num_threads(4)

folder, minutes = sys.argv[1], float(sys.argv[2])
train.WATCH = False
train.STAGE = 11
env = train.build_env().rlgym_env
policy, _, _ = load_policy(folder, "cpu")
names = [n for n, _, _ in train.make_rewards(train.STAGE)]
k = len(names)
pt_i = names.index("Power touch")
pt_w = train.make_rewards(11)[pt_i][2]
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

faded = PowerTouchReward(flip_fade=(train.FLIP_FADE_START, train.FLIP_FADE_END))
BINS = [(0, 1000), (1000, 1400), (1400, 1600), (1600, 1800), (1800, 2000), (2000, 3000)]
by_bin = {b: [0, 0, 0.0, 0.0] for b in BINS}   # hits, flips, stage 11 pay, stage 12 pay
prev_speed = {}
steps = int(minutes * 900)
obs = env.reset(); faded.reset(list(env.state.cars), env.state, {})
ep, returns = {}, []


def close_episode():
    for ag, rows in ep.items():
        R = np.array(rows); g = np.zeros(R.shape[1]); out = np.empty_like(R)
        for j in range(len(R) - 1, -1, -1):
            g = R[j] + 0.99 * g; out[j] = g
        returns.append(out)


for t in range(steps):
    prev_speed = {a: float(np.linalg.norm(c.physics.linear_velocity)) for a, c in env.state.cars.items()}
    actions = {a: pick_action(policy, o, True) for a, o in obs.items()}
    signed.clear()
    obs, rew, term, trunc = env.step(actions)
    st = env.state
    new = faded.get_rewards(list(st.cars), st, term, trunc, {})
    for ag, car in st.cars.items():
        old_pay = signed.get((ag, pt_i), 0.0)
        new_pay = new[ag] * pt_w
        if old_pay > 0 or new_pay > 0:
            s = prev_speed.get(ag, 0.0)
            for b in BINS:
                if b[0] <= s < b[1]:
                    by_bin[b][0] += 1; by_bin[b][1] += car.is_flipping
                    by_bin[b][2] += old_pay; by_bin[b][3] += new_pay
        ep.setdefault(ag, []).append([signed.get((ag, i), 0.0) for i in range(k)] + [new_pay])
    if any(term.values()) or any(trunc.values()):
        close_episode(); ep = {}
        obs = env.reset(); faded.reset(list(env.state.cars), env.state, {})
close_episode()
R = np.concatenate(returns)
old_tot = R[:, :k].sum(1)
new_tot = old_tot - R[:, pt_i] + R[:, k]
car_min = minutes * 2
print(f"{minutes:.0f} game min, {folder}")
print(f"{'car speed':>10} {'paid hits':>9} {'flip %':>7} {'stage 11 avg':>13} {'stage 12 avg':>13} {'taken away':>11}")
for b, (n, f, o, w) in by_bin.items():
    if n:
        print(f"{b[0]:>4}-{b[1]:<5} {n:>9} {100*f/n:>6.0f}% {o/n:>13.2f} {w/n:>13.2f} {(o-w)/n:>11.2f}")
o_all = sum(v[2] for v in by_bin.values()); w_all = sum(v[3] for v in by_bin.values())
print(f"Power touch per car-min: stage 11 {o_all/car_min:.1f} -> stage 12 {w_all/car_min:.1f}")
print(f"return std: stage 11 {old_tot.std():.1f} -> stage 12 {new_tot.std():.1f}")
print(f"Power touch share of return variance: stage 11 "
      f"{100*np.cov(R[:, pt_i], old_tot)[0,1]/old_tot.var():.2f}% -> stage 12 "
      f"{100*np.cov(R[:, k], new_tot)[0,1]/new_tot.var():.2f}%")
