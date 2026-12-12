"""What does the bot do when the ball is chipped over its head toward its goal? (Raul: "a free goal every time")
Chip-defense drill starts only (drills.ChipDefenseDrillMutator), each cut after 8 s.
Usage: python analysis/chip_test.py <ckpt> <minutes> [save.npy]
       python analysis/chip_test.py merge <label> a.npy b.npy ..."""
import sys
sys.path.insert(0, r"C:\Users\Raul\rl-bot")
import numpy as np
import torch

EP_STEPS = 120   # 8 s
AIR_Z = 190.0    # ball centre above this at a touch = out of reach from the ground
BLOCK_DIST = 700.0   # a jump with the ball this close counts as a block / aerial attempt


def report(label, rows):
    """rows per episode: conceded, first (0 defender, 1 attacker, 2 nobody), defender touched, defender air touch,
    defender jumped to block (ball < 700 uu away) (or at all if no touch), defender save, time to defender's first touch (s)"""
    E = np.asarray(rows, float)
    n = len(E)
    print(f"{label}: {n} chips (cut at {EP_STEPS / 15:.0f} s)")
    print(f"  conceded within 8 s: {E[:, 0].mean():.1%} | first touch: defender {np.mean(E[:, 1] == 0):.1%} | "
          f"attacker {np.mean(E[:, 1] == 1):.1%} | nobody {np.mean(E[:, 1] == 2):.1%}")
    t = E[E[:, 2] == 1]
    print(f"  defender touched it at all {E[:, 2].mean():.1%} | in the air (ball > {AIR_Z:.0f}, car off ground) {E[:, 3].mean():.1%} | "
          f"jumped to block (ball < 700 uu away) {E[:, 4].mean():.1%} | made a save {E[:, 5].mean():.1%} | "
          f"median time to its first touch {np.median(t[:, 6]) if len(t) else float('nan'):.1f} s")
    for name, m in [("jumped to block", E[:, 4] == 1), ("no block attempt", E[:, 4] == 0)]:
        if m.sum() >= 5:
            print(f"    {name:<30} {m.mean():5.1%} of chips -> conceded {E[m, 0].mean():5.1%}")


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        report(sys.argv[2], np.concatenate([np.load(f) for f in sys.argv[3:]]))
        sys.exit()
    import train
    from evaluate import load_policy, pick_action
    from rewards import save_value
    from drills import ChipDefenseDrillMutator
    from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, MutatorSequence
    torch.set_num_threads(1)
    folder, minutes = sys.argv[1], float(sys.argv[2])
    train.WATCH = False
    env = train.build_env().rlgym_env
    drill = ChipDefenseDrillMutator()
    env.state_mutator = MutatorSequence(FixedTeamSizeMutator(blue_size=1, orange_size=1), drill)
    policy, _, _ = load_policy(folder, "cpu")
    rows = []
    obs = env.reset()

    def new_ep():
        return dict(t=0, conceded=0, first=2, touched=0, air=0, jumped=0, save=0, t_first=np.nan)

    ep = new_ep()
    prev_pos, prev_vel = env.state.ball.position.copy(), env.state.ball.linear_velocity.copy()
    for _ in range(int(minutes * 900)):
        obs, rew, term, trunc = env.step({a: pick_action(policy, o, True) for a, o in obs.items()})
        st = env.state
        ep["t"] += 1
        dname = [a for a, c in st.cars.items() if c.team_num == drill.last_defender_team][0]
        dcar = st.cars[dname]
        touch = [a for a, c in st.cars.items() if c.ball_touches > 0]
        if st.goal_scored:
            # the defender's goal is at -y for blue (team 0)
            ep["conceded"] = int((st.ball.position[1] < 0) == (drill.last_defender_team == 0))
        near = float(np.linalg.norm(st.ball.position - dcar.physics.position)) < BLOCK_DIST
        if not ep["touched"] and near and (dcar.is_jumping or dcar.has_jumped or dcar.has_double_jumped):
            ep["jumped"] = 1   # jumped while the ball was within reach: a block / aerial attempt
            # (the bot also flips ~1.2 s in to turn around, far from the ball: that doesn't count)
        if touch and ep["first"] == 2:
            ep["first"] = 0 if dname in touch else 1
        if dname in touch:
            if not ep["touched"]:
                ep["touched"], ep["t_first"] = 1, ep["t"] / 15
            if not dcar.on_ground and st.ball.position[2] > AIR_Z:
                ep["air"] = 1
            if not st.goal_scored and save_value(prev_pos, prev_vel, st.ball.position, st.ball.linear_velocity,
                                                 dcar.is_orange) > 0:
                ep["save"] = 1
        prev_pos, prev_vel = st.ball.position.copy(), st.ball.linear_velocity.copy()
        if st.goal_scored or any(term.values()) or any(trunc.values()) or ep["t"] >= EP_STEPS:
            rows.append([ep["conceded"], ep["first"], ep["touched"], ep["air"], ep["jumped"], ep["save"], ep["t_first"]])
            obs = env.reset()
            prev_pos, prev_vel = env.state.ball.position.copy(), env.state.ball.linear_velocity.copy()
            ep = new_ep()
    if len(sys.argv) > 3:
        np.save(sys.argv[3], np.asarray(rows, float))
    report(f"chip test, {folder} ({minutes:.0f} game min)", rows)
