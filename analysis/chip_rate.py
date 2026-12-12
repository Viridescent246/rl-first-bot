"""How often does the bot CHIP the ball over its opponent in normal games, and do chips score?
Kickoff-only starts (real games), checkpoint vs itself, sampled actions.

A "chance": a real hit (impulse >= 500) by car A while the opponent B is in front of the ball (between the
ball and B's goal, along the field) and within CHANCE_DIST of it.
A "chip": a chance where the ball now heads toward B's goal and its flight (gravity, no bounces) passes
within PASS_LATERAL of B's position, 0.1-1.5 s from now, at a height above GROUND_REACH (B can't touch it
from the ground) and below the crossbar-ish CHIP_MAX_Z.
Outcome of each chance (first event): A's team scores (within 6 s), B touches the ball, or neither.
Usage: python analysis/chip_rate.py <ckpt> <minutes> [save.npy]
       python analysis/chip_rate.py merge <label> a.npy b.npy ..."""
import sys
sys.path.insert(0, r"C:\Users\Raul\rl-bot")
import numpy as np

CHANCE_DIST = 2500.0
PASS_LATERAL = 400.0
GROUND_REACH = 300.0     # ball centre above this over B = B needs a jump/aerial
CHIP_MAX_Z = 1200.0
OUTCOME_STEPS = 90       # 6 s
GRAVITY = 650.0


def chip_over(ball_pos, ball_vel, b_pos):
    """Height of the ball when it passes over B's spot (None if it doesn't pass near B soon)."""
    v = np.asarray(ball_vel, float); p = np.asarray(ball_pos, float); q = np.asarray(b_pos, float)
    vxy2 = v[0] ** 2 + v[1] ** 2
    if vxy2 < 1e-6:
        return None
    t = ((q[0] - p[0]) * v[0] + (q[1] - p[1]) * v[1]) / vxy2
    if not 0.1 <= t <= 1.5:
        return None
    lateral = np.hypot(p[0] + v[0] * t - q[0], p[1] + v[1] * t - q[1])
    if lateral > PASS_LATERAL:
        return None
    return p[2] + v[2] * t - 0.5 * GRAVITY * t * t


def report(label, rows, minutes_total=None):
    """rows: [is_chip, outcome (0 A scores, 1 B touches first, 2 neither), height over B (nan), ball speed, A flipping]"""
    E = np.asarray(rows, float)
    n = len(E)
    chips = E[:, 0] == 1
    print(f"{label}: {n} chances (hit with the opponent in front, within {CHANCE_DIST:.0f} uu)")
    if minutes_total:
        print(f"  chances {n / (minutes_total * 2):.2f} per car-min | chips {chips.sum() / (minutes_total * 2):.3f} per car-min")
    print(f"  chips: {chips.sum()} = {chips.mean():.2%} of chances")
    for name, m in [("chip", chips), ("no chip", ~chips)]:
        if m.sum():
            print(f"    {name:<8} n={int(m.sum()):5d} | A scores {np.mean(E[m, 1] == 0):5.1%} | B touches first {np.mean(E[m, 1] == 1):5.1%} | "
                  f"neither {np.mean(E[m, 1] == 2):5.1%} | ball speed {np.median(E[m, 3]):5.0f} | A mid-flip {E[m, 4].mean():5.1%}"
                  + (f" | height over B median {np.nanmedian(E[m, 2]):4.0f}" if name == "chip" else ""))


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        files = sys.argv[3:]
        report(sys.argv[2], np.concatenate([np.load(f) for f in files]))
        sys.exit()
    import torch
    torch.set_num_threads(1)
    import train
    from evaluate import load_policy, pick_action
    from rlgym.rocket_league.common_values import BACK_WALL_Y
    from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, KickoffMutator, MutatorSequence
    folder, minutes = sys.argv[1], float(sys.argv[2])
    train.WATCH = False
    env = train.build_env().rlgym_env
    env.state_mutator = MutatorSequence(FixedTeamSizeMutator(blue_size=1, orange_size=1), KickoffMutator())
    policy, _, _ = load_policy(folder, "cpu")
    rows, open_ = [], []   # open_: [row index, A agent, A team, steps left]
    obs = env.reset()
    prev_vel = env.state.ball.linear_velocity.copy()
    for _ in range(int(minutes * 900)):
        obs, rew, term, trunc = env.step({a: pick_action(policy, o, True) for a, o in obs.items()})
        st = env.state
        ball = st.ball
        touch = [a for a, c in st.cars.items() if c.ball_touches > 0]
        # resolve open chances
        still = []
        for item in open_:
            idx, a_id, a_team, left = item
            if st.goal_scored:
                scorer_team = 0 if ball.position[1] > 0 else 1   # ball in orange's goal (+y) = blue (0) scored
                rows[idx][1] = 0 if scorer_team == a_team else 2
            elif any(t != a_id for t in touch):
                rows[idx][1] = 1
            elif left <= 1:
                rows[idx][1] = 2
            else:
                still.append([idx, a_id, a_team, left - 1])
        open_ = still
        imp = float(np.linalg.norm(ball.linear_velocity - prev_vel))
        if len(touch) == 1 and imp >= 500 and not st.goal_scored:
            a_id = touch[0]; a = st.cars[a_id]
            b = [c for k, c in st.cars.items() if k != a_id][0]
            s = 1.0 if a.team_num == 0 else -1.0                     # A attacks +y if blue
            b_goal_y = s * BACK_WALL_Y
            bp, pp = b.physics.position, ball.position
            in_front = (b_goal_y - bp[1]) * s >= 0 and (bp[1] - pp[1]) * s > 0   # B between ball and B's goal
            if in_front and np.linalg.norm(bp - pp) < CHANCE_DIST:
                h = chip_over(pp, ball.linear_velocity, bp)
                is_chip = (h is not None and GROUND_REACH < h < CHIP_MAX_Z and ball.linear_velocity[1] * s > 0)
                rows.append([int(is_chip), 2, h if is_chip else np.nan, float(np.linalg.norm(ball.linear_velocity)),
                             int(a.is_flipping)])
                open_.append([len(rows) - 1, a_id, a.team_num, OUTCOME_STEPS])
        prev_vel = ball.linear_velocity.copy()
        if st.goal_scored or any(term.values()) or any(trunc.values()):
            open_ = []
            obs = env.reset()
            prev_vel = env.state.ball.linear_velocity.copy()
    if len(sys.argv) > 3:
        np.save(sys.argv[3], np.asarray(rows, float))
    report(f"chip rate, {folder} ({minutes:.0f} game min, kickoff starts)", rows, minutes)
