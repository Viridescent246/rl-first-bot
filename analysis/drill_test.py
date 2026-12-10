"""How much Air touch signal does a checkpoint produce in normal starts vs the high-ball drill?
Usage: python drill_test.py <ckpt> <minutes> normal|drill"""
import sys
sys.path.insert(0, r"C:\Users\Raul\rl-bot")
import numpy as np
import train
from evaluate import load_policy, pick_action
from rewards import AirTouchReward
from drills import HighBallDrillMutator
from rlgym.rocket_league.state_mutators import FixedTeamSizeMutator, MutatorSequence
import torch
torch.set_num_threads(4)

folder, minutes, mode = sys.argv[1], float(sys.argv[2]), sys.argv[3]
train.WATCH = False
train.STAGE = 9
env = train.build_env().rlgym_env
if mode == "drill":
    env.state_mutator = MutatorSequence(FixedTeamSizeMutator(blue_size=1, orange_size=1), HighBallDrillMutator())
policy, _, _ = load_policy(folder, "cpu")
air = AirTouchReward()
steps = int(minutes * 900)
obs = env.reset(); air.reset(list(env.state.cars), env.state, {})
pays, eps, first_taken, ev_open, taken, landed, ep_t = [], 0, [], False, 0, 0, 0
first_done = False
for t in range(steps):
    obs, rew, term, trunc = env.step({a: pick_action(policy, o, True) for a, o in obs.items()})
    st = env.state
    r = air.get_rewards(list(st.cars), st, term, trunc, {})
    pays += [v for v in r.values() if v > 0]
    z = float(st.ball.position[2]); touched = any(c.ball_touches > 0 for c in st.cars.values())
    ep_t += 1
    if mode == "drill" and not first_done:
        if touched:
            first_taken.append(1 if z > 110 else 0); first_done = True
        elif z < 110:
            first_taken.append(0); first_done = True
    if ev_open:
        if touched: taken += 1; ev_open = False
        elif z < 110: landed += 1; ev_open = False
    elif z > 250 and not touched:
        ev_open = True
    if any(term.values()) or any(trunc.values()):
        eps += 1; obs = env.reset(); air.reset(list(env.state.cars), env.state, {}); ev_open = False; first_done = False; ep_t = 0
P = np.array(pays) if pays else np.zeros(1)
print(f"{mode}: {minutes:.0f} game min, {eps} episodes | paid air touches {len(pays)/minutes/2:.2f} per car-min, "
      f"avg pay {P.mean():.3f} (x60 = {60*P.mean():.1f}) | Air touch per car-min x60: {60*P.sum()/minutes/2:.1f}")
print(f"   high balls {(taken+landed)/minutes:.1f}/min, taken in the air {100*taken/max(taken+landed,1):.1f}%"
      + (f" | drill's opening high ball taken in the air: {100*np.mean(first_taken):.1f}% of {len(first_taken)}" if first_taken else ""))
