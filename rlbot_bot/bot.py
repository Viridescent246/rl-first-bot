"""RLBot v5 connector for bot-v3. RLBot starts this file itself (see bot.toml: run_command).

Every packet RLBot calls get_output(packet). We
  1. turn the packet into a Snapshot and let obs_core.ObsTracker follow the match,
  2. every 8th tick build the 112-number observation and ask the policy process for an action,
  3. map the action number (0..89) to the 8 controller inputs and hold them for 8 ticks.
The neural network runs in policy_server.py, started with the TRAINING venv's python.exe.
"""
import json
import os
import subprocess
import struct
import sys
import threading
import time
from pathlib import Path

from rlbot import flat
from rlbot.managers import Bot

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import obs_core as oc  # noqa: E402

TICK_SKIP = 8                 # same as training: one decision per 8 physics ticks (15 per second)
START_TIMEOUT = 180           # seconds to wait for the network to load


class PolicyClient:
    """Starts policy_server.py in the training venv and exchanges observation <-> action."""

    def __init__(self, settings, logger):
        root = HERE.parent
        python = settings.get("python", "auto")
        if python == "auto":
            python = root / "venv" / "Scripts" / "python.exe"
        python = Path(python)
        if not python.is_file():
            raise RuntimeError(f"Training venv Python not found: {python}\n"
                               f"Edit 'python' in {HERE / 'settings.json'}")
        base = Path(settings.get("checkpoint_base", "data/checkpoints/bot-v3"))
        base = base if base.is_absolute() else root / base
        checkpoint = settings.get("checkpoint", "newest")
        if checkpoint != "newest" and not Path(checkpoint).is_absolute():
            checkpoint = str(root / checkpoint)
        cmd = [str(python), "-u", str(HERE / "policy_server.py"), "--base", str(base),
               "--checkpoint", checkpoint, "--device", str(settings.get("device", "cpu")),
               "--threads", str(settings.get("threads", 2))]
        if settings.get("deterministic", False):
            cmd.append("--deterministic")
        self.log_path = HERE / "policy_server.log"
        self.log_file = open(self.log_path, "w", encoding="utf-8")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        logger.info("Starting the policy process: " + " ".join(cmd))
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.log_file, cwd=str(root), creationflags=flags)
        ready = {}

        def wait_ready():
            ready["line"] = self.proc.stdout.readline()

        t = threading.Thread(target=wait_ready, daemon=True)
        t.start()
        t.join(START_TIMEOUT)
        line = ready.get("line", b"").decode("utf-8", "replace").strip()
        if not line.startswith("READY"):
            self.close()
            tail = ""
            try:
                tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
            except OSError:
                pass
            raise RuntimeError(f"The policy process did not start (got {line!r}). Log "
                               f"{self.log_path}:\n{tail}")
        self.description = line
        self.alive = True
        self.latency_sum = 0.0
        self.calls = 0

    def act(self, obs):
        """obs: float32 array of 112 numbers -> action index 0..89 (or None if the process died)."""
        if not self.alive:
            return None
        start = time.perf_counter()
        try:
            self.proc.stdin.write(obs.astype("<f4").tobytes())
            self.proc.stdin.flush()
            data = self.proc.stdout.read(2)
        except (OSError, ValueError):
            data = b""
        if len(data) < 2:
            self.alive = False
            return None
        self.latency_sum += time.perf_counter() - start
        self.calls += 1
        return struct.unpack("<h", data)[0]

    def close(self):
        try:
            self.proc.stdin.close()      # the policy process quits when its input closes
        except OSError:
            pass
        try:
            self.proc.wait(timeout=3)
        except Exception:                # noqa: BLE001
            self.proc.kill()
        self.log_file.close()


class RaulBotV3(Bot):
    """The v5 Bot base class connects to RLBotServer and calls get_output for every new packet."""

    def initialize(self):
        try:
            settings = json.loads((HERE / "settings.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            settings = {}
        locations = [(p.location.x, p.location.y, p.location.z) for p in self.field_info.boost_pads]
        self.tracker = oc.ObsTracker(self.index, oc.match_pads(locations))
        self.client = PolicyClient(settings, self.logger)
        self.logger.info(f"Policy ready: {self.client.description}")
        self.last_cmd = None             # the 8 numbers applied during the latest tick
        self.cmd = oc.ZERO_CMD.copy()    # the action row being held
        self.controls = flat.ControllerState()
        self.decision_frame = None
        self.last_frame = None
        self.was_playable = False
        self.decisions = 0
        self.last_report = time.time()
        self.orient_samples = []
        self.orient_reported = False
        self.warned_cars = False

    def retire(self):
        client = getattr(self, "client", None)
        if client is not None:
            client.close()

    # ------------------------------------------------------------------------------------
    def get_output(self, packet: flat.GamePacket) -> flat.ControllerState:
        frame = packet.match_info.frame_num
        if frame == self.last_frame:     # the same physics tick again: keep what we had
            return self.controls
        self.last_frame = frame

        me = packet.players[self.index]
        playable = oc.round_is_playable(packet) and me.demolished_timeout <= 0
        if not playable:
            if self.was_playable:
                self.tracker.reset()     # goal / replay / pause / demo: start the memory fresh
            self.was_playable = False
            self.last_cmd = None
            self.decision_frame = None
            self.controls = flat.ControllerState()
            return self.controls
        self.was_playable = True

        if len(packet.players) > 2 and not self.warned_cars:
            self.warned_cars = True
            self.logger.warning("This bot was trained for 1v1 only; with more cars it looks at "
                                "the first opponent and will play badly.")

        snap = oc.snapshot_from_packet(packet)
        self.tracker.update(snap, self.last_cmd)
        self._check_orientation(snap)

        if self.decision_frame is None or frame - self.decision_frame >= TICK_SKIP:
            action = self.client.act(self.tracker.build_obs(snap))
            if action is None:
                self.logger.error("The policy process stopped. Driving nowhere. Log: "
                                  + str(self.client.log_path))
                self.cmd = oc.ZERO_CMD.copy()
            else:
                self.cmd = oc.ACTION_TABLE[action]
            self.decision_frame = frame
            self.decisions += 1
            r = self.cmd
            self.controls = flat.ControllerState(
                throttle=float(r[0]), steer=float(r[1]), pitch=float(r[2]), yaw=float(r[3]),
                roll=float(r[4]), jump=bool(r[5]), boost=bool(r[6]), handbrake=bool(r[7]))
        self.last_cmd = self.cmd

        if time.time() - self.last_report > 30:
            self.last_report = time.time()
            c = self.client
            if c.calls:
                self.logger.info(f"{self.decisions} decisions so far, network call "
                                 f"{1000 * c.latency_sum / c.calls:.1f} ms on average")
        return self.controls

    def _check_orientation(self, snap):
        """Sanity test of the rotation convention: a car driving on the ground moves along its nose."""
        if self.orient_reported:
            return
        car = snap.cars[self.index]
        speed = float((car.vel ** 2).sum() ** 0.5)
        if car.has_wheel_contact and speed > 800:
            forward = oc.euler_to_axes(*car.euler)[0]
            self.orient_samples.append(abs(float(forward @ car.vel) / speed))
            if len(self.orient_samples) >= 120:
                mean = sum(self.orient_samples) / len(self.orient_samples)
                self.orient_reported = True
                if mean > 0.9:
                    self.logger.info(f"Orientation check OK: the car drives along its nose "
                                     f"(mean |cos| = {mean:.3f}).")
                else:
                    self.logger.error(f"ORIENTATION CHECK FAILED (mean |cos| = {mean:.3f}): the car "
                                      f"does not move along the direction the bot thinks it faces. "
                                      f"The Euler convention is probably wrong; the bot will play badly.")


if __name__ == "__main__":
    RaulBotV3("raul/bot-v3").run()
