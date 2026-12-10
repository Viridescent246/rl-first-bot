"""What does going for a high ball and MISSING cost, vs succeeding, vs not trying?
Runs a checkpoint vs itself (training env, stage 10 rewards, sampled). For every high ball
(above 250 uu untouched) and every car, classify the car as:
  success   jumped near the ball and made the first touch before it landed
  miss      jumped near the ball (airborne, within 700 uu, ball above 190) but didn't get the first touch
  no try    never jumped near it
and record that car's discounted return (gamma 0.99) from the moment the high ball opened.
Usage: python whiff_cost.py <ckpt> <minutes>"""
import sys
sys.path.insert(0, r"C:\Users\Raul\rl-bot")
import numpy as np
import train
from evaluate import load_policy, pick_action
import torch
torch.set_num_threads(4)

folder, minutes = sys.argv[1], float(sys.argv[2])
train.WATCH = False
train.STAGE = 10
env = train.build_env().rlgym_env
policy, _, _ = load_policy(folder, "cpu")
steps = int(minutes * 900)

ep_rewards = {}       # agent -> list of rewards this episode
events = []           # (agent, start index in episode, label, goal_conceded_within_5s placeholder)
pending = []          # events of this episode: dict
open_ev = None
obs = env.reset()
results = []


def finish_episode():
    for ev in pending:
        r = np.array(ep_rewards[ev["agent"]][ev["start"]:ev["start"] + 150])
        g = float(np.sum(r * 0.99 ** np.arange(len(r))))
        results.append((ev["label"], g, ev["conceded"]))


goals_log = []        # (step index in episode, scoring team)
for t in range(steps):
    obs, rew, term, trunc = env.step({a: pick_action(policy, o, True) for a, o in obs.items()})
    st = env.state
    for ag in st.cars:
        ep_rewards.setdefault(ag, []).append(float(rew[ag]))
    idx = len(next(iter(ep_rewards.values()))) - 1
    z = float(st.ball.position[2])
    touchers = [a for a, c in st.cars.items() if c.ball_touches > 0]
    if open_ev is not None:
        for ag, car in st.cars.items():
            d = np.linalg.norm(st.ball.position[:2] - car.physics.position[:2])
            if not car.on_ground and d < 700 and z > 190:
                open_ev["tried"].add(ag)
        if touchers or z < 110:
            first = touchers[0] if (touchers and z > 110) else None
            for ag in st.cars:
                if ag in open_ev["tried"]:
                    label = "success" if ag == first else "miss"
                else:
                    label = "no try"
                pending.append({"agent": ag, "start": open_ev["start"], "label": label, "conceded": 0,
                                "team": st.cars[ag].team_num})
            open_ev = None
    elif z > 250 and not touchers:
        open_ev = {"start": idx, "tried": set()}
    if st.goal_scored:
        for ev in pending:
            if idx - ev["start"] <= 75 and ev["team"] != st.scoring_team:
                ev["conceded"] = 1
    if any(term.values()) or any(trunc.values()):
        finish_episode(); pending = []; ep_rewards = {}; open_ev = None
        obs = env.reset()
finish_episode()
labels = ["success", "miss", "no try"]
print(f"{minutes:.0f} game minutes, {len(results)} car-events")
for lab in labels:
    g = np.array([r[1] for r in results if r[0] == lab]); c = np.array([r[2] for r in results if r[0] == lab])
    if len(g):
        print(f"  {lab:8s} n={len(g):5d}  return next 10 s {g.mean():7.1f} (+/- {g.std() / np.sqrt(len(g)):.1f})  "
              f"conceded a goal within 5 s: {100 * c.mean():.1f}%")
tries = sum(1 for r in results if r[0] in ("success", "miss"))
succ = sum(1 for r in results if r[0] == "success")
print(f"  success rate when trying: {100 * succ / max(tries, 1):.1f}%")
