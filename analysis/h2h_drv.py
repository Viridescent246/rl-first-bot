"""Head-to-head: a scripted driver from test_rewards.py (TEST, e.g. jumper or padchaser) vs the plain chaser,
signed per-car rewards per minute, goals, and each reward's share of return variance (gamma 0.99).
Usage: python analysis/h2h_drv.py <stage> <driver>     e.g. python analysis/h2h_drv.py 10 jumper"""
import sys
sys.path.insert(0, r"C:\Users\Raul\rl-bot")
import numpy as np
import train
import test_rewards as tr

train.WATCH = False
train.STAGE = int(sys.argv[1]) if len(sys.argv) > 1 else train.STAGE
DRV = sys.argv[2] if len(sys.argv) > 2 else "jumper"
env = train.build_env().rlgym_env
names = [n for n, _, _ in train.make_rewards(train.STAGE)]
combined = env.reward_fn
signed = {}  # (agent, i) -> value this step


def wrap(i, fn, w):
    orig = fn.get_rewards
    def g(agents, state, *a, **k):
        r = orig(agents, state, *a, **k)
        for ag, v in r.items():
            signed[(ag, i)] = v * w
        return r
    fn.get_rewards = g


for i, (fn, w) in enumerate(zip(combined.reward_fns, combined.weights)):
    wrap(i, fn, w)

turns = []
for _ in range(5):
    env.reset(); ag0 = next(iter(env.state.cars)); f0 = env.state.cars[ag0].physics.forward[:2].copy()
    for _ in range(15):
        env.step({a: np.array([tr.CHASE[1]]) for a in env.state.cars})
    f1 = env.state.cars[ag0].physics.forward[:2]; turns.append(np.sign(f0[0] * f1[1] - f0[1] * f1[0]))
tr.STEER_SIGN = 1 if sum(turns) > 0 else -1

STEPS = 9000 * 2
k = len(names)


def match(pad_on_blue):
    totals = {"pad": np.zeros(k), "chase": np.zeros(k)}
    per_step = {"pad": [], "chase": []}
    goals = {"pad": 0, "chase": 0}
    env.reset()
    ep = {"pad": [], "chase": []}
    rets = []
    for _ in range(STEPS):
        st = env.state
        acts, role = {}, {}
        for ag, car in st.cars.items():
            is_pad = (not car.is_orange) == pad_on_blue
            role[ag] = "pad" if is_pad else "chase"
            a = (getattr(tr, DRV)(car, st.ball) if is_pad else tr.chaser(car, st.ball))
            acts[ag] = np.array([a])
        signed.clear()
        _, rew, te, tu = env.step(acts)
        for ag in st.cars:
            r = np.array([signed.get((ag, i), 0.0) for i in range(k)])
            totals[role[ag]] += r
            ep[role[ag]].append(r)
        if env.state.goal_scored:
            scorer = "pad" if (env.state.scoring_team == 0) == pad_on_blue else "chase"
            goals[scorer] += 1
        if any(te.values()) or any(tu.values()):
            for who in ep:
                rr = np.array(ep[who]).reshape(-1, k); g = np.zeros(k); out = np.empty_like(rr)
                for j in range(len(rr) - 1, -1, -1):
                    g = rr[j] + 0.99 * g; out[j] = g
                rets.extend(out.tolist())
            ep = {"pad": [], "chase": []}
            env.reset()
    return totals, goals, rets


T = {"pad": np.zeros(k), "chase": np.zeros(k)}; G = {"pad": 0, "chase": 0}; R = []
for side in (True, False):
    t, g, r = match(side)
    for w in T: T[w] += t[w]; G[w] += g[w]
    R += r
minutes = 2 * STEPS / 900
print(f"goals: TEST {G['pad']}  chaser {G['chase']}  ({minutes:.0f} game minutes)")
print(f"{'reward':<18}{'TEST':>11}{'chaser':>10}{'diff':>9}   (signed, per car per minute)")
for i, n in enumerate(names):
    a, b = T["pad"][i] / minutes, T["chase"][i] / minutes
    print(f"{n:<18}{a:>11.1f}{b:>10.1f}{a - b:>9.1f}")
a, b = T["pad"].sum() / minutes, T["chase"].sum() / minutes
print(f"{'TOTAL':<18}{a:>11.1f}{b:>10.1f}{a - b:>9.1f}")
R = np.array(R)
tot = R.sum(1)
print(f"discounted return (gamma 0.99): mean {tot.mean():.1f}  std {tot.std():.1f}")
print("share of return VARIANCE by reward (cov with total / var total):")
for i, n in enumerate(names):
    c = np.cov(R[:, i], tot)[0, 1] / tot.var()
    print(f"  {n:<18}{100 * c:6.1f}%   own std {R[:, i].std():6.1f}")
