"""Ask a checkpoint what it believes, without training (added ~289M).

    .\venv\Scripts\python.exe probe_bot.py data/checkpoints/bot-v3/<steps>

Plays 4 minutes of self-play to collect real situations, then reports:
  CRITIC   how much better it rates a situation with a full vs empty tank (its own and enemy's)
  POLICY   how much its move choice depends on pad vision (vs on the ball's position)
  STEERING with a pad 345 uu ahead-left vs ahead-right: the difference in average steer.
           This is the direct test for pad guidance: ~0.02 at 289M (= ignores pads).
           It should climb as the bot learns to steer onto pads.
Takes ~3-5 minutes; runs fine while training.
"""
import sys, random, numpy as np, torch
sys.path.insert(0, ".")
from evaluate import build_eval_env, load_policy, pick_action
from rlgym_ppo.ppo.value_estimator import ValueEstimator
CK = sys.argv[1]
random.seed(0); np.random.seed(0); torch.manual_seed(0)
pol = load_policy(CK, "cpu")[0]
crit = ValueEstimator(112, (2048, 2048, 1024, 1024), "cpu"); crit.load_state_dict(torch.load(f"{CK}/PPO_VALUE_NET.pt", map_location="cpu")); crit.eval()
OWN_BOOST, ENEMY_BOOST = 67, 87

env = build_eval_env(); obs = env.reset(); states = []
for step in range(15 * 60 * 4):                 # 4 minutes of self-play, sampled actions
    if step % 3 == 0:
        states += [np.asarray(o, dtype=np.float32) for o in obs.values()]
    obs, _, term, trunc = env.step({a: pick_action(pol, obs[a], True) for a in obs})
    if any(term.values()) or any(trunc.values()): obs = env.reset()
X = torch.from_numpy(np.stack(states)); print("states sampled:", len(X))

def V(x):
    with torch.no_grad(): return crit(x).squeeze(-1)
def P(x):
    with torch.no_grad(): return pol.model(x)   # model already ends in Softmax

v = V(X)
def with_col(col, val):
    y = X.clone(); y[:, col] = val; return y
print(f"\nCRITIC (how good is my situation?)  spread of values across real situations: std {v.std():.3f}")
for name, col in (("my boost", OWN_BOOST), ("enemy boost", ENEMY_BOOST)):
    d = V(with_col(col, 1.0)) - V(with_col(col, 0.0))
    print(f"  {name:12s} 100 vs 0: value change avg {d.mean():+.4f}  ({100 * d.mean() / v.std():+.1f}% of the spread)")
# reference: ball moved toward the enemy goal by 2000 uu (y is in obs index 1, scaled by 1/BACK_NET_Y)
y = X.clone(); y[:, 1] = torch.clamp(y[:, 1] + 2000 / 6000, -1, 1)
d = V(y) - v
print(f"  reference: ball 2000 uu closer to enemy goal: avg {d.mean():+.4f}  ({100 * d.mean() / v.std():+.1f}% of the spread)")

# POLICY: does pad vision change what it does?
p_real = P(X); z = X.clone(); z[:, 92:] = 0; p_blind = P(z)
tv = 0.5 * (p_real - p_blind).abs().sum(-1)
near = (X[:, 92 + 4] > 0) & (X[:, 92 + 2] < 700 / 2300) & (X[:, OWN_BOOST] < 0.5)
print(f"\nPOLICY  how much its move choice changes if pad vision is switched off (0 = not at all, 1 = completely):")
print(f"  all situations: {tv.mean():.3f}   |   low boost (<50) with a pad within 700 uu: {tv[near].mean():.3f}  (n={int(near.sum())})")
# reference: how much it changes if the ball's position is hidden (zeroed)
zb = X.clone(); zb[:, 0:3] = 0
print(f"  reference: hiding the ball's position changes it by {(0.5 * (p_real - P(zb)).abs().sum(-1)).mean():.3f}")
# entropy (how random the bot's choices are)
ent = -(p_real * torch.log(p_real + 1e-12)).sum(-1)
print(f"\nPOLICY randomness: avg entropy {ent.mean():.2f} (max possible ln 90 = 4.50); "
      f"top move's average probability {p_real.max(-1).values.mean():.2f}")

# Does it steer TOWARD a nearby pad? Same situations, pad moved from the car's left to its right:
from rlgym.rocket_league.action_parsers import LookupTableAction
T = LookupTableAction.make_lookup_table()          # throttle, steer, pitch, yaw, roll, jump, boost, handbrake
steer = torch.tensor(T[:, 1], dtype=torch.float32)
boost_btn = torch.tensor(T[:, 6], dtype=torch.float32)
ground = X[:, 69] > 0.5
sel = near & ground
L = X[sel].clone(); R = X[sel].clone()
L[:, 93] = -L[:, 94].abs() * 0 - 0.15; R[:, 93] = 0.15       # nearest pad 345 uu to one side
L[:, 92] = R[:, 92] = 0.15; L[:, 94] = R[:, 94] = 0.21      # 345 uu ahead, ~490 uu away
sL, sR = (P(L) @ steer).mean(), (P(R) @ steer).mean()
print(f"\nSTEERING with a pad 345 uu ahead-and-left vs ahead-and-right (low boost, on ground, n={int(sel.sum())}):")
print(f"  average steer  pad on left {sL:+.3f}   pad on right {sR:+.3f}   (difference {sR - sL:+.3f}; -1..+1 scale)")
print(f"  boost button used: {float((P(X) @ boost_btn).mean()):.2f} of the time overall")

# How decisive is its STEERING on the ground? (probability of left / straight / right)
pg = P(X[ground])
for name, val in (("left", -1), ("straight", 0), ("right", 1)):
    print(f"  steer {name:8s}: {float(pg[:, (steer == val)].sum(-1).mean()):.2f}", end="")
st = torch.stack([pg[:, (steer == v)].sum(-1) for v in (-1, 0, 1)], -1)
print(f"\n  most likely steer direction gets on average {float(st.max(-1).values.mean()):.2f} "
      f"(1.00 = always decided, 0.33 = coin toss)")
