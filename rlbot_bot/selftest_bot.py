"""Tests the bot WITHOUT the game, using the real RLBot v5 packet classes. Run from rl-bot:

    .\\rlbot_bot\\.venv5\\Scripts\\python.exe rlbot_bot\\selftest_bot.py

It checks: the toml files parse with RLBot's own loader, bot.py imports, the helper process
starts in the training venv and loads the checkpoint, a real flat.GamePacket goes through
the adapter, answers are valid controller inputs, and decisions come every 8 frames.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("RLBOT_AGENT_ID", "raul/bot-v3")
import numpy as np  # noqa: E402
from rlbot import flat  # noqa: E402
from rlbot.config import load_match_config, load_player_config  # noqa: E402

import bot as botmod  # noqa: E402
import obs_core as oc  # noqa: E402


def car(x, y, yaw, team):
    return flat.PlayerInfo(
        physics=flat.Physics(flat.Vector3(x, y, 17.0), flat.Rotator(0.0, yaw, 0.0), flat.Vector3(), flat.Vector3()),
        air_state=flat.AirState.OnGround, demolished_timeout=-1.0, boost=33.0, team=team)


def packet(frame, n_pads=34):
    return flat.GamePacket(
        players=[car(-2048, -2560, np.pi / 4, 0), car(2048, 2560, -3 * np.pi / 4, 1)],
        boost_pads=[flat.BoostPadState(True, 0.0) for _ in range(n_pads)],
        balls=[flat.BallInfo(physics=flat.Physics(flat.Vector3(0, 0, 93.15), flat.Rotator(), flat.Vector3(), flat.Vector3()))],
        match_info=flat.MatchInfo(seconds_elapsed=frame / 120.0, frame_num=frame, match_phase=flat.MatchPhase.Active))


def main():
    p = load_player_config(HERE / "bot.toml", 1)
    print("bot.toml parsed:", p.variety.name, "| run_command:", p.variety.run_command, "| agent_id:", p.variety.agent_id)
    m = load_match_config(HERE / "match.toml")
    print("match.toml parsed:", len(m.player_configurations), "players, launcher", m.launcher)

    rng = np.random.default_rng(0)
    order = rng.permutation(34)                           # pads in a shuffled order
    agent = botmod.RaulBotV3("raul/bot-v3")
    agent.index, agent.team = 1, 1                        # pretend to be the orange car
    agent.field_info = flat.FieldInfo(boost_pads=[flat.BoostPad(flat.Vector3(*oc.BOOST_LOCATIONS[i]), bool(oc.PAD_BIG[i])) for i in order])
    agent.initialize()
    print("Policy process:", agent.client.description)
    frames = []
    for frame in range(1, 200):
        out = agent.get_output(packet(frame))
        assert isinstance(out, flat.ControllerState)
        if agent.decision_frame == frame:
            frames.append(frame)
            if len(frames) <= 4:
                print("  frame", frame, [out.throttle, out.steer, out.pitch, out.yaw, out.roll, out.jump, out.boost, out.handbrake])
    gaps = set(np.diff(frames).tolist())
    print(f"{len(frames)} decisions in 199 frames, gaps: {sorted(gaps)} (expect [8])")
    print(f"average network call: {1000 * agent.client.latency_sum / agent.client.calls:.1f} ms")
    agent.retire()
    ok = gaps == {8} and len(frames) > 20
    print("SELFTEST", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
