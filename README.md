# Rocket League AI Bot: Deep Reinforcement Learning

A 1v1 Rocket League bot that learns from scratch by playing millions of matches against itself.
It is trained with **PPO** in **RocketSim**, a fast headless copy of the game's physics, and plays the real game through **RLBot**.

The target play style is **accurate powershots** plus **winning the race to the ball**: meeting high balls in the air instead of waiting for them to land.

<!-- Add a gameplay GIF or screenshot here, e.g. ![Gameplay](docs/gameplay.gif) -->

---

## Highlights

- **~650 million training steps** of self-play on one laptop (24 parallel matches, ~7,000 steps/s)
- **16 training stages** run as experiments. Each has a hypothesis, success criteria and guardrail metrics, and is judged with head-to-head evaluations
- **Best stage:** a **69.2% win rate (Elo +140)** against the previous version after adding a chip-shot reward
- **Custom rewards** for shot power, aim, lift, chips, saves, aerial and early touches, and boost management. Each is checked so scripted test drivers can't exploit it
- **Drill curriculum:** some episodes start from scripted situations (shots, bounces, defense, chip defense) to give practice on rare skills
- **Plays the real game** through an RLBot v5 connector, with an observation check against the training environment

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.11 |
| Deep learning | PyTorch 2.11 (CUDA 12.8), NumPy |
| RL algorithm | PPO via [rlgym-ppo](https://github.com/AechPro/rlgym-ppo) |
| Environment | [RLGym](https://rlgym.org) 2.0, [RocketSim](https://github.com/ZealanL/RocketSim), RLViser (3D viewer) |
| Game integration | [RLBot](https://rlbot.org) v5 |
| Hardware | Ryzen 9 8945HX, RTX 5060 Laptop GPU, 32 GB RAM |

## How it works

```
        RocketSim (24 parallel 1v1 self-play matches)
                │  observation: 112 numbers per decision
                ▼
     Policy network (MLP 2048-2048-1024-1024) ──► 1 of 90 actions, held for 8 ticks (15 decisions/s)
                │
                ▼
     Custom rewards + drill starts ──► PPO update every 100k steps ──► checkpoint every 1M steps
```

- **Observation (112):** RLGym's default observation (ball, both cars, boost pad timers) plus **pad vision**, 20 extra numbers for the 4 nearest available boost pads (`pad_vision_obs.py`).
- **Actions:** a 90-entry lookup table of controller inputs (throttle, steer, pitch, yaw, roll, jump, boost, handbrake).
- **Training:** PPO with separate policy and critic networks, a 300k-step experience buffer, standardized returns, gamma 0.99.
- **Rewards (`rewards.py`):** shot quality (power × aim), power touches with a flip bonus, ball-toward-goal, saves, aerial and early touches, shot lift, chips, boost pickup and pad guidance, and goals.
- **Drills (`drills.py`):** episodes can start from kickoffs, chase-back defense, front-on defense, rolling shots, fast strikes, clean and messy bounces, or chip defense.

## Experiment process

Each stage changes one thing (a reward, a weight, or the drill mix). Then:

1. **Before:** reward tests with 6 scripted drivers (idle, random, chaser, liner, jumper, hopper) check that the new reward can't be farmed and isn't too loud. Its share of return variance is measured.
2. **During:** a logger tracks goals, saves, powershots, on-target %, air touches, shot height, chips and the full boost economy. `summarize_log.py` turns the log into tables.
3. **After:** `evaluate.py` plays 60 sampled games between the new checkpoint and the stage start. It reports win rate with a confidence interval, Elo and per-game stats. Skill-specific scripts in `analysis/` (chip defense, bounce finishing, shot height) measure the targeted behaviour.
4. **Keep or roll back.** Failed stages are archived, not deleted.

### Selected results

| Stage | Change | Result |
|---|---|---|
| 13 | Bounce drill (20% of starts) | **65.0%** vs stage start, Elo +108 |
| 15 | Chip reward | **69.2%** vs stage start, Elo +140; chips 3.7% → 6.8% of chances |
| 12 | Speed-aware flip bonus | Powershots −30% → **rolled back** |
| 16 | Chip-defense drill | Self-play stats said "best ever", head-to-head fell to 42% → **rolled back** |

**Lessons learned**
- Self-play statistics measure the bot against *itself*. They can rise while real strength falls (self-play cycling), so every stage is judged against the stage start **and** a mid checkpoint.
- Deterministic evaluation replays each kickoff the same way and overstated win rates (78% deterministic vs 50.8% sampled for the same pair), so evaluation uses sampled actions.
- Shot lift comes from *where the ball is at the hit* (bouncing or airborne balls), not from removing flips.

## Project structure

| Path | Purpose |
|---|---|
| `train.py` | Training entry point: environment, network, PPO settings, stage switch |
| `rewards.py` | Custom reward functions |
| `drills.py` | Scripted episode starts (state mutators) |
| `pad_vision_obs.py` | Boost-pad observation extension |
| `reward_logging.py` | In-training metrics (shots, saves, boost economy, ...) |
| `evaluate.py` | Head-to-head checkpoint evaluation (win rate, Elo, stats) |
| `test_rewards.py` | Reward sanity tests with scripted drivers |
| `summarize_log.py` | Training log → tables |
| `milestones.py` | Keeps a permanent checkpoint every 100M steps |
| `watch_match.py` | Watch two checkpoints play in RLViser |
| `analysis/` | Skill tests and reward-noise studies ([README](analysis/README.md)) |
| `rlbot_bot/` | RLBot v5 connector for playing in the real game ([README](rlbot_bot/README.md)) |

## Running it

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install rlgym==2.0.1 rlgym-ppo==1.3.13 rocketsim==2.2.1 rlviser-py==0.6.13 "numpy<2"

# Train (p = pause, c = save, q = save and quit)
python -u train.py

# Compare two checkpoints
python evaluate.py --a data/checkpoints/bot-v3/<A> --b data/checkpoints/bot-v3/<B> --games 60 --workers 8
```

RocketSim needs collision meshes dumped from your own copy of Rocket League. They are not included in this repo.

## Status

This is a personal learning project and is still being trained. The goal is steady improvement, not a pro-level bot.
