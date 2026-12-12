"""Run a checkpoint vs itself in the training env (stage 14 rewards and drills) and measure, for the candidate
ChipReward: how often it pays, how much, and what share of the RETURN VARIANCE (noise) it adds at several weights.
Usage: python analysis/chip_noise.py <ckpt> <minutes> [save.npz]
       python analysis/chip_noise.py merge a.npz b.npz ..."""
import sys
sys.path.insert(0, r"C:\Users\Raul\rl-bot")
import numpy as np

WEIGHTS = (30, 60, 90, 120)


def report(R, pays, minutes, names):
    k = len(names)
    base = R[:, :k].sum(1)
    car_min = minutes * 2
    print(f"{minutes:.0f} game min | Chip pays on {len(pays)} touches ({len(pays) / car_min:.3f} per car-min), "
          f"avg {np.mean(pays) if len(pays) else 0:.3f} of the weight per paid touch")
    print(f"stage 14 return std: {base.std():.1f}")
    print(f"{'weight':>6} {'pay/car-min':>12} {'avg per paid touch':>19} {'chip share of variance':>23}")
    for W in WEIGHTS:
        tot = base + W * R[:, k]
        share = np.cov(W * R[:, k], tot)[0, 1] / tot.var()
        print(f"{W:>6} {W * np.sum(pays) / car_min:>12.2f} {W * (np.mean(pays) if len(pays) else 0):>19.1f} {100 * share:>22.2f}%")
    print("variance shares of existing rewards:")
    for i, n in enumerate(names):
        print(f"  {n:<18}{100 * np.cov(R[:, i], base)[0, 1] / base.var():6.1f}%")


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        Z = [np.load(f, allow_pickle=True) for f in sys.argv[2:]]
        report(np.concatenate([z["R"] for z in Z]), np.concatenate([z["pays"] for z in Z]),
               sum(float(z["minutes"]) for z in Z), list(Z[0]["names"]))
        sys.exit()
    import torch
    torch.set_num_threads(1)
    import train
    from evaluate import load_policy, pick_action
    from rewards import ChipReward
    folder, minutes = sys.argv[1], float(sys.argv[2])
    train.WATCH = False
    train.STAGE = 14
    env = train.build_env().rlgym_env
    policy, _, _ = load_policy(folder, "cpu")
    names = [n for n, _, _ in train.make_rewards(14)]
    k = len(names)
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
    chip = ChipReward()
    obs = env.reset(); chip.reset(list(env.state.cars), env.state, {})
    ep, returns, pays = {}, [], []

    def close_episode():
        for ag, rows in ep.items():
            R = np.array(rows); g = np.zeros(R.shape[1]); out = np.empty_like(R)
            for j in range(len(R) - 1, -1, -1):
                g = R[j] + 0.99 * g; out[j] = g
            returns.append(out)

    for t in range(int(minutes * 900)):
        actions = {a: pick_action(policy, o, True) for a, o in obs.items()}
        signed.clear()
        obs, rew, term, trunc = env.step(actions)
        st = env.state
        c = chip.get_rewards(list(st.cars), st, term, trunc, {})
        for ag in st.cars:
            if c[ag] > 0:
                pays.append(c[ag])
            ep.setdefault(ag, []).append([signed.get((ag, i), 0.0) for i in range(k)] + [c[ag]])
        if any(term.values()) or any(trunc.values()):
            close_episode(); ep = {}
            obs = env.reset(); chip.reset(list(env.state.cars), env.state, {})
    close_episode()
    R = np.concatenate(returns)
    if len(sys.argv) > 3:
        np.savez(sys.argv[3], R=R, pays=np.array(pays), minutes=minutes, names=np.array(names))
    report(R, pays, minutes, names)
