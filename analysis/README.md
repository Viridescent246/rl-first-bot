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
| `flip_fade_noise.py <ckpt> <min>` | Scores every touch with stage 11 and stage 12 Power touch (flip bonus fading 1600-2000 uu/s): pay taken away by car speed, return noise | Stage 12 flip fade |
| `setup_check.py <ckpt> <min> [save.npy]` | Finish quality by ball height at the hit, self-setups (with/without space), and a candidate Setup shot reward's pay and noise | Setup / bounce plan (step 0) |
| `bounce_drill_test.py <ckpt> <min> bounce\|messy\|shot [save.npy]` (or `merge <label> *.npy`) | Drill-only starts (10 s each): does the shooter go first, and how good is its first hit (height, power, on target, in the air, goals) | Bounce drill (setup plan rung 1) |
| `chip_test.py <ckpt> <min> [save.npy]` (or `merge <label> *.npy`) | Ball chipped over the defending bot toward its goal: conceded %, who touches first, block/aerial attempts, saves | Air bottleneck (Raul chips it for free goals) |
| `chip_rate.py <ckpt> <min> [save.npy]` (or `merge`) | Kickoff-start games: how often hits with the opponent in front become chips over it, and chip vs no-chip outcomes | Stage 15 Chip |
| `chip_noise.py <ckpt> <min> [save.npz]` (or `merge`) | ChipReward pay and return-variance share at several weights (stage 14 env) | Chip weight 60 |

Earlier one-off checks (in git history of HANDOFF.md, not kept as scripts): pad order vs BOOST_LOCATIONS,
the ZS own-goal test (hard hits toward your own half), the padchaser head-to-head.
