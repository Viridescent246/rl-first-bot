# Analysis scripts (config chat, stage 8-10 decisions)

Run from the rl-bot folder with the venv's Python, e.g.
`.\venv\Scripts\python.exe analysis\whiff_cost.py data\checkpoints\bot-v3\411144892 120`.
They play a checkpoint against itself in the TRAINING environment (drills included, sampled actions)
or run scripted drivers, so the numbers match what training sees. None of them change any files
except air_baseline.py, which writes the .npz you give it.

| Script | Question it answers | Used for |
|---|---|---|
| `air_baseline.py <ckpt> <min> <out.npz>` | How does the bot play high balls? (hit heights, airborne %, high balls taken before landing) | stage 9 baseline |
| `air_noise.py <ckpt> <min>` | How often would AirTouchReward pay this bot, and what share of return variance would it add at different weights? Also lists every reward's variance share. | stage 9 design, the "noise" check |
| `early_noise.py <ckpt> <min>` | Same for EarlyTouchReward | stage 10 weight |
| `whiff_cost.py <ckpt> <min>` | Going for a high ball: return after success vs miss vs not trying, and the success rate | why the bot waited; Early touch 45 |
| `drill_test.py <ckpt> <min> normal\|drill` | Does the high-ball drill create more air touches for this bot? | the drill was NOT adopted |
| `h2h_drv.py <stage> <driver>` | Scripted driver vs chaser head-to-head: goals, signed rewards, variance shares | zero-sum / over-commit checks |
| `shot_height.py <ckpt> <min>` | How high does the bot shoot? Launch angles by hit type, where on-target shots cross the goal line, and how often each height scores | stage 11 (Shot lift) |
| `lift_noise.py <ckpt> <min>` | How often ShotLiftReward would pay this bot, and its share of return variance at several weights | Shot lift weight 120 |

Earlier one-off checks (in git history of HANDOFF.md, not kept as scripts): pad order vs BOOST_LOCATIONS,
the ZS own-goal test (hard hits toward your own half), the padchaser head-to-head.
