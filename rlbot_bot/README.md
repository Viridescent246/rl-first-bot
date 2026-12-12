# Playing bot-v3 in the real Rocket League (RLBot v5 connector)

**Goal:** open the RLBot v5 GUI, pick **Raul Bot v3**, start a match (you vs bot, or bot vs Psyonix bot), watch it drive.
**Offline only. Read topic 0 first.**

| File | What it is (C# analogy) |
|---|---|
| `bot.toml` | the bot's manifest: id, name, the command RLBot runs to start it (like a `.csproj` + launch profile) |
| `match.toml` | optional ready-made match: you (blue) vs the bot (orange), default mutators |
| `bot.py` | the RLBot v5 bot: gets a game packet, decides every 8th tick (an event handler) |
| `obs_core.py` | converts the game packet into the 112 numbers the network was trained on (a DTO mapper) |
| `policy_server.py` | a small second program that runs the neural network (a worker process, talks over pipes) |
| `settings.json` | which checkpoint to load, CPU/GPU, sampled or deterministic actions |
| `check_obs.py` | test: compares my 112 numbers with the training ones (run in the training **venv**) |
| `selftest_bot.py` | test: runs the whole bot on real RLBot v5 packet objects without the game (run in `.venv5`) |
| `.venv5\` | a small Python environment with only `rlbot` + `numpy` (do not commit it) |

---

## Topic 0: Safety

- **Never use this game for online matches.** Use it only for matches created by the RLBot GUI (you vs bot, bot vs bot, bot vs Psyonix).
- The RLBot v5 wiki says v5 uses an official Psyonix API, which makes it safer than v4 (v4 injected a DLL and removed anti-cheat). I could not verify from here how the game is launched on your PC, so keep the rule anyway: **when you are done, close Rocket League, and for online play start it normally from Epic.**
- **Remove the old v4 launch arguments** (`-rlbot RLBot_ControllerURL=...` etc.) from Rocket League's Epic launch options if you added them. v5 launches the game itself.

**Quiz 0**
1. What do you do with the game window after an RLBot match, before playing online?
2. Which old v4 setting must you remove from Epic for v5?

---

## Topic 1: How it works (and why PyTorch is not a problem in v5)

RLBot v5 does not run bots inside the GUI's Python. `RLBotServer.exe` talks to the game and starts each bot as a **separate program**
with the command in `bot.toml` (`run_command`, run from the bot's folder). The wiki's own example runs a Necto bot with a venv python the same way.
So:

```
Rocket League --> RLBotServer.exe --packets--> bot.py   (.venv5: rlbot + numpy)
                                                  |  every 8th tick: 112 numbers (448 bytes) -->
                                                  |                          policy_server.py (training venv, PyTorch)
                                                  |  <-- 1 action number 0..89
                                                  v
                                       controller inputs, held for 8 ticks
```

Why two environments? `.venv5` is tiny and made of exactly what RLBot needs (`rlbot 2.0.0b58`, `rlbot_flatbuffers 0.19.0`, `numpy`,
installed from the Tsinghua mirror). Your training `venv` stays untouched (no risk of changing numpy/torch versions) and the bot starts
`policy_server.py` with the training venv's `python.exe` for PyTorch. Cost: two processes; the pipe call takes ~2 ms.

**Quiz 1**
1. Who starts `bot.py`: the GUI, `RLBotServer.exe`, or you? Which setting says how?
2. Why not install `rlbot` into the training venv?

---

## Topic 2: The observation (why a mismatch is the most likely bug)

The network only sees 112 numbers and nothing tells it what they mean. A different scale, order or mirroring makes the bot play
like a drunk version of itself without any error. Training used `PadVisionObs(DefaultObs(zero_padding=1, ...))`:

| Numbers | Meaning |
|---|---|
| 0-8 | ball position / (4096, 6000, 2044), velocity / 2300, angular velocity / 5.5 |
| 9-42 | 34 boost pad timers / 10 (seconds until back, 0 = available) |
| 43-51 | our jump/flip state: holding jump, handbrake, has jumped, is jumping, has flipped, is flipping, has double-jumped, can flip, air time since jump |
| 52-71 | our car: position, forward, up, velocity, angular velocity, boost/100, demo timer, on ground, boosting, supersonic |
| 72-91 | opponent car (same 20 numbers) |
| 92-111 | the 4 nearest available pads: forward, right, distance, big, present |

Conventions handled in `obs_core.py`:
- **Orange is mirrored** (x, y negated, pad list reversed) so the bot always attacks "up". Actions are *not* mirrored.
- RLBot gives Euler angles (pitch, yaw, roll); training used a rotation matrix. RLGym calls the car's +y axis "right"; RLBot calls the same axis "left".
- Pads: the packet's pad order is matched to RLGym's order **by position** (field info), not by index.
- v5 tells us more than v4 (flip vs double jump, jump-force phase, flip clock, demo timer, exact boost). What it still does not tell (jump button held, handbrake amount, boost flame, air time) `ObsTracker` follows itself from the commands it sent, with the simulator's rules.

### Run the check (training venv, a few minutes; quit training first if you want it fast)

```powershell
cd C:\Users\Raul\rl-bot
.\venv\Scripts\python.exe rlbot_bot\check_obs.py
```

It plays a simulated 1v1 with the training environment's own observation builder, turns each state into a fake RLBot **v5** packet (shuffled pad order,
Euler angles, `AirState`, ...), runs it through `obs_core.py` and compares all 112 numbers at every training decision.
`--model-only` hides the v5-only extras to test the tracker's own model; `--steps 2500` runs longer; `--checkpoint none` = random play.

Results (newest checkpoint ~504M, 2,000 decisions, plus 300-decision runs in both modes): **PASS**.
- Exact (within 0.002): ball, 34 pad timers, all car positions/orientations/velocities, boost, supersonic, pad vision, the 90-action table.
- Not exact: on ground (v5 `OnGround` needs all wheels, the simulator counts 3) wrong ~0.1%; our/opponent boost flame ~0.1% (v5 model-only mode: opponent ~2%); air time ~0.2%.
- Rare: two pads at exactly equal distance can swap order in pad vision.
- **Not testable without the real game:** whether the real game reports things the way the v5 docs say (the bot logs an "Orientation check" after ~2 s of driving).

**Quiz 2**
1. The bot is orange and the ball is at x=+1000, y=+2000. Which x and y go into the observation (before dividing)?
2. Why does `check_obs.py` use the simulator instead of the real game?

---

## Topic 3: The actions

The network outputs 0..89. `obs_core.ACTION_TABLE` (identical to `LookupTableAction`, verified by the check) turns it into 8 inputs
(throttle, steer, pitch, yaw, roll, jump, boost, handbrake). `bot.py` holds it for 8 frames (1/15 s), like `RepeatAction(..., 8)`.
Actions are **sampled** from the network's probabilities (as in training and `evaluate.py`); `"deterministic": true` in `settings.json` repeats itself and plays worse.

**Quiz 3**
1. 120 frames per second, a decision every 8 frames: how many decisions per second?
2. Why would "always the top action" make every kickoff identical?

---

## Topic 4: Before you start

1. **Quit training** (`q`, wait for "saved"). The game needs the CPU/GPU.
2. Check the observation: the `check_obs.py` command from topic 2 (expect `RESULT: PASS`).
3. Test the bot without the game, using `.venv5` (this python has `rlbot`):

```powershell
cd C:\Users\Raul\rl-bot
.\rlbot_bot\.venv5\Scripts\python.exe rlbot_bot\selftest_bot.py
```

Expected end: `bot.toml parsed`, `match.toml parsed`, `gaps: [8]`, `SELFTEST PASS`. It uses RLBot's own toml loaders and packet classes.

**Which checkpoint?** `settings.json` has `"checkpoint": "newest"` (newest folder in `data/checkpoints/bot-v3`, falling back to older ones if it is half-written).
For a specific one: `"checkpoint": "data/checkpoints/milestones/bot-v3/400143744"`.

**Quiz 4**
1. What does the line `Policy ready: READY ...\bot-v3\504655282 112` tell you?
2. Why is the check run with `venv` and the selftest with `.venv5`?

---

## Topic 5: In the RLBot v5 GUI

I could not open the GUI from here, so the click names below are **my best guess from the wiki; the wiki says the bot pack is built into the GUI and local bots appear in the same bot list**.

1. Finish "RLBot Setup": platform **Epic**. "Download the botpack" is recommended, but it comes from GitHub: **turn your VPN on for that step** (browser VPN may not cover the GUI program; if the download fails, skip it: our bot does not need the pack, only the Psyonix bots/built-ins may need it).
2. Add your bot: look in the GUI for something like **Add bot / Add local bot / scan a folder** and choose the folder `C:\Users\Raul\rl-bot\rlbot_bot` (it contains `bot.toml`). "Raul Bot v3" should appear in the bot list.
3. Make a match: **Human on Blue, Raul Bot v3 on Orange** (or the bot vs a Psyonix bot). 1v1 only. Mode **Soccar**, a normal map (DFH Stadium), **all mutators default**.
   (Or load `match.toml` if the GUI can load a match file.)
4. Start the match. RLBot launches Rocket League via Epic, then starts the bot with `.venv5\Scripts\python.exe bot.py`.
5. In the bot's log / GUI console look for:
   - `Policy ready: READY ...\bot-v3\<steps> 112`: the network loaded.
   - `Orientation check OK ... (mean |cos| = 0.9xx)` after ~2 s of driving. **If it says FAILED, the rotation convention is wrong in the real game: stop and tell me.**
   - every 30 s: `N decisions so far, network call X ms`.
6. Afterwards: close Rocket League.

**What can fail from China, and the fallback**

| Problem | Cause | Fallback |
|---|---|---|
| Botpack download fails | GitHub blocked | VPN on for that step, or skip it |
| `pip install` for `.venv5` fails (only if you rebuild it) | PyPI blocked | `.\rlbot_bot\.venv5\Scripts\python.exe -m pip install --pre rlbot==2.0.0b58 numpy -i https://pypi.tuna.tsinghua.edu.cn/simple` |
| Bot not in the list / "agent id" error | GUI did not find `bot.toml` | check the folder you chose; `agent_id` in `bot.toml` must equal the one in the last line of `bot.py` (`raul/bot-v3`) |
| `The policy process did not start` | wrong venv path, broken checkpoint | read `rlbot_bot\policy_server.log`; set `"python"` in `settings.json` |
| `PytorchStreamReader failed reading zip` in the log | half-written checkpoint | set `"checkpoint"` to an older folder |
| Python lib and `RLBotServer.exe` do not agree on message formats | the server (built 2026-12-11) and `rlbot 2.0.0b58` are both the newest I could find, but I cannot read the server's version | update both: `... pip install --pre -U rlbot` and update RLBot from its site |
| Car stands still | policy process died (log says so) or the match has more than 2 cars | the two logs |

**Quiz 5**
1. Which file makes the bot appear in the GUI, and which line in it starts the bot?
2. What should you do if the console prints `ORIENTATION CHECK FAILED`?

---

## Topic 6: What to expect

- The bot learned in RocketSim, a re-implementation of the game's physics. The real game differs slightly (ball bounces, boost, collisions), so expect it to play somewhat worse than in `evaluate.py`.
- Kickoff countdowns, goal replays and pauses did not exist in the simulator; the bot clears its memory whenever the phase is not countdown / kickoff / active.
- It trained against itself, not against Psyonix bots: expect surprises.
- Keep the Octane: the bot learned the Octane hitbox. I did not write a `loadout.toml`; the default car should be an Octane but I could not verify that, so check it in the match (or choose Octane in the GUI's loadout editor).

**Quiz 6**
1. Why can the bot play worse in the real game than in `evaluate.py`?

---

## Quiz answers

0. 1) Close it; start the game normally from Epic for online play. 2) The `-rlbot RLBot_ControllerURL=...` launch arguments.
1. 1) `RLBotServer.exe`; `run_command` in `bot.toml`. 2) Keeps the training venv unchanged (a version clash could break training).
2. 1) Orange is mirrored: x=-1000, y=-2000. 2) You cannot get the "training version" of the numbers out of the real game; the simulator gives both versions of the same moment.
3. 1) 15. 2) Same observation -> same top action -> same moves.
4. 1) The helper loaded checkpoint 504655282 and the network takes 112 inputs. 2) The check needs rlgym + RocketSim (training venv); the selftest needs `rlbot` (`.venv5`).
5. 1) `bot.toml`; `run_command`. 2) Stop and tell me: the Euler-angle convention in the real game differs from my assumption.
6. RocketSim is a copy of the physics, not the real thing (sim-to-real gap).
