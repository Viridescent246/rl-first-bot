"""Does the bot go for (and finish) the bounce drill's ball? Drill-only starts, each cut after 10 s.
Compares the bounce drill with the existing (rolling ball) shot drill on the same measures.
Usage: python analysis/bounce_drill_test.py <ckpt> <minutes> bounce|messy|shot [save.npy]
       python analysis/bounce_drill_test.py merge <label> a.npy b.npy ...   (combine parallel runs)"""
import sys
sys.path.insert(0, r"C:\Users\Raul\rl-bot")
import numpy as np
import train
from evaluate import load_policy, pick_action
from rewards import shot_info, goal_line_crossing, launch_angle_deg
from drills import BounceDrillMutator, ShotDrillMutator
from rlgym.rocket_league.common_values import BALL_RADIUS
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, MutatorSequence
import torch
torch.set_num_threads(4)

EP_STEPS = 150          # 10 s per drill episode
FIRST_WINDOW = 75       # the shooter must make the first touch within 5 s


def report(label, rows):
    """rows: per episode [first, has_hit, z, speed, on_t, powershot, launch, air, flip, goal]"""
    E = np.asarray(rows, float)
    n = len(E)
    H = E[E[:, 1] == 1][:, 2:9]
    print(f"{label}: {n} episodes (cut at {EP_STEPS / 15:.0f} s)")
    print(f"  first touch: shooter {np.mean(E[:, 0] == 0):.1%} | defender {np.mean(E[:, 0] == 1):.1%} | nobody in 5 s {np.mean(E[:, 0] == 2):.1%}")
    if len(H):
        print(f"  shooter's first real hit ({len(H)} = {len(H) / n:.1%} of episodes): ball height median {np.median(H[:, 0]):.0f} "
              f"(off the ground >110: {np.mean(H[:, 0] > 110):.1%}) | ball speed median {np.median(H[:, 1]):.0f} | "
              f"on target {H[:, 2].mean():.1%} | powershot {H[:, 3].mean():.1%}")
        print(f"     launch median {np.median(H[:, 4]):.1f} deg (>10 deg {np.mean(H[:, 4] > 10):.1%}) | on target AND in the air "
              f"{H[:, 5].mean():.1%} | mid-flip {H[:, 6].mean():.1%}")
    print(f"  goals within 10 s: shooter's team {np.mean(E[:, 9] == 1):.1%} | defender's team {np.mean(E[:, 9] == -1):.1%}")


if sys.argv[1] == "merge":
    report(sys.argv[2], np.concatenate([np.load(f) for f in sys.argv[3:]]))
    sys.exit()

folder, minutes, mode = sys.argv[1], float(sys.argv[2]), sys.argv[3]
torch.set_num_threads(1)   # many copies run in parallel
train.WATCH = False
env = train.build_env().rlgym_env
drill = {"bounce": BounceDrillMutator(), "messy": BounceDrillMutator(messy=True), "shot": ShotDrillMutator()}[mode]
env.state_mutator = MutatorSequence(FixedTeamSizeMutator(blue_size=1, orange_size=1), drill)
policy, _, _ = load_policy(folder, "cpu")

eps = []   # per episode: first (0 shooter, 1 defender, 2 nobody), then shooter's first hit stats or None, goal by shooter
obs = env.reset()
t_ep, first, hit, goal = 0, None, None, 0
prev_vel = env.state.ball.linear_velocity.copy()
for t in range(int(minutes * 900)):
    obs, rew, term, trunc = env.step({a: pick_action(policy, o, True) for a, o in obs.items()})
    st = env.state
    t_ep += 1
    shooter = [a for a, c in st.cars.items() if c.team_num == drill.last_shooter_team][0]
    touch = [a for a, c in st.cars.items() if c.ball_touches > 0]
    if st.goal_scored:
        goal = 1 if (st.ball.position[1] > 0) == (drill.last_shooter_team == 0) else -1
    if first is None:
        if touch:
            first = 0 if shooter in touch else 1
        elif t_ep >= FIRST_WINDOW:
            first = 2
    imp = float(np.linalg.norm(st.ball.linear_velocity - prev_vel))
    if hit is None and first == 0 and shooter in touch and imp >= 500:
        car = st.cars[shooter]
        attacks_orange = not car.is_orange
        speed, _, _, on_t = shot_info(st.ball, attacks_orange)
        cross = goal_line_crossing(st.ball, attacks_orange)
        hit = (float(st.ball.position[2]), speed, int(on_t), int(on_t and speed >= 3000),
               launch_angle_deg(st.ball.linear_velocity), int(bool(on_t and cross is not None and cross[1] > BALL_RADIUS)),
               int(car.is_flipping))
    prev_vel = st.ball.linear_velocity.copy()
    if st.goal_scored or any(term.values()) or any(trunc.values()) or t_ep >= EP_STEPS:
        eps.append((first if first is not None else 2, hit, goal))
        obs = env.reset(); prev_vel = env.state.ball.linear_velocity.copy()
        t_ep, first, hit, goal = 0, None, None, 0

rows = [[e[0], 0 if e[1] is None else 1] + (list(e[1]) if e[1] is not None else [0] * 7) + [e[2]] for e in eps]
if len(sys.argv) > 4:
    np.save(sys.argv[4], np.asarray(rows, float))
report(f"{mode} drill, {folder} ({minutes:.0f} game min)", rows)
