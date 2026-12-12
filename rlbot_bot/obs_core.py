"""Turns an RLBot game packet into the SAME 112 numbers the bot saw in training.

Pure numpy, no rlbot / torch / rlgym imports, so it runs in the RLBot Python (numpy 2.x) and
in the training venv (numpy 1.x, used by check_obs.py to compare against the real thing).

The training observation (train.py build_env) = PadVisionObs(DefaultObs(zero_padding=1, ...)):

    [ 0: 3] ball position           / (4096, 6000, 2044)
    [ 3: 6] ball linear velocity    / 2300
    [ 6: 9] ball angular velocity   / 5.5
    [ 9:43] 34 boost pad timers     / 10     (seconds until the pad is back; 0 = available)
    [43:52] 9 "partially observable" numbers about OUR car (jump / flip state, handbrake...)
    [52:72] our car   (20 numbers: pos, forward, up, lin vel, ang vel, boost, demo timer, ...)
    [72:92] opponent  (same 20 numbers)
    [92:112] pad vision: the 4 nearest AVAILABLE pads: forward, right, distance, big, present

For the orange team RLGym "inverts" the world (x -> -x, y -> -y) so the bot always attacks the
same way: ball, cars and angular velocities are mirrored and the pad list is reversed.
Pad vision is NOT mirrored: it is measured in the car's own frame, so it is the same for both.

Everything RLBot gives us directly (position, rotation, velocity, boost, wheel contact, jumped
flags, pad active) is converted. What RLBot does NOT give (is the jump button held, handbrake
amount, is the car boosting, is it mid-flip, air time since the jump, demo timer, exact pad
timers) is tracked here by ObsTracker from the commands we sent. check_obs.py measures how
exactly that tracking matches the simulator.
"""
import math

import numpy as np

# ---------------------------------------------------------------------------
# Constants copied from rlgym.rocket_league.common_values / train.py
# ---------------------------------------------------------------------------
SIDE_WALL_X = 4096.0
BACK_NET_Y = 6000.0
CEILING_Z = 2044.0
CAR_MAX_SPEED = 2300.0
CAR_MAX_ANG_VEL = 5.5
POS_COEF = np.array([1 / SIDE_WALL_X, 1 / BACK_NET_Y, 1 / CEILING_Z])
LIN_VEL_COEF = 1 / CAR_MAX_SPEED
ANG_VEL_COEF = 1 / CAR_MAX_ANG_VEL
BOOST_COEF = 1 / 100.0
PAD_TIMER_COEF = 1 / 10.0
DIST_COEF = 1 / 2300.0           # pad vision (pad_vision_obs.py)
NEAREST_PADS = 4
FEATURES_PER_PAD = 5
OBS_SIZE = 112

DOUBLEJUMP_MAX_DELAY = 1.25
FLIP_TORQUE_TIME = 0.65
JUMP_MIN_TIME = 0.025
JUMP_MAX_TIME = 0.2
BOOST_MIN_TIME = 0.1
HANDBRAKE_UP = 5.0               # per second (measured in RocketSim: +1/24 per 120 Hz tick)
HANDBRAKE_DOWN = 2.0             # per second (-1/60 per tick)
DEMO_RESPAWN_SECONDS = 3.0
SMALL_PAD_SECONDS = 4.0
BIG_PAD_SECONDS = 10.0
TICK = 1 / 120
EXACT_BOOST_WINDOW = 0.0125     # with exact boost values a drop in this very tick = flame on
OPP_BOOST_WINDOW = 0.03          # an opponent counts as boosting if its boost dropped this recently

# RLGym's pad order (rlgym.rocket_league.common_values.BOOST_LOCATIONS): sorted by y, then x.
BOOST_LOCATIONS = np.array([
    (0.0, -4240.0, 70.0), (-1792.0, -4184.0, 70.0), (1792.0, -4184.0, 70.0),
    (-3072.0, -4096.0, 73.0), (3072.0, -4096.0, 73.0), (-940.0, -3308.0, 70.0),
    (940.0, -3308.0, 70.0), (0.0, -2816.0, 70.0), (-3584.0, -2484.0, 70.0),
    (3584.0, -2484.0, 70.0), (-1788.0, -2300.0, 70.0), (1788.0, -2300.0, 70.0),
    (-2048.0, -1036.0, 70.0), (0.0, -1024.0, 70.0), (2048.0, -1036.0, 70.0),
    (-3584.0, 0.0, 73.0), (-1024.0, 0.0, 70.0), (1024.0, 0.0, 70.0), (3584.0, 0.0, 73.0),
    (-2048.0, 1036.0, 70.0), (0.0, 1024.0, 70.0), (2048.0, 1036.0, 70.0),
    (-1788.0, 2300.0, 70.0), (1788.0, 2300.0, 70.0), (-3584.0, 2484.0, 70.0),
    (3584.0, 2484.0, 70.0), (0.0, 2816.0, 70.0), (-940.0, 3310.0, 70.0), (940.0, 3308.0, 70.0),
    (-3072.0, 4096.0, 73.0), (3072.0, 4096.0, 73.0), (-1792.0, 4184.0, 70.0),
    (1792.0, 4184.0, 70.0), (0.0, 4240.0, 70.0)], dtype=np.float64)
PAD_BIG = (BOOST_LOCATIONS[:, 2] > 72).astype(np.float64)
PAD_RECHARGE = np.where(PAD_BIG > 0, BIG_PAD_SECONDS, SMALL_PAD_SECONDS)
NUM_PADS = len(BOOST_LOCATIONS)

INV_VEC = np.array([-1.0, -1.0, 1.0])


# ---------------------------------------------------------------------------
# The 90 actions (LookupTableAction.make_lookup_table, copied; check_obs.py compares them)
# columns: throttle, steer, pitch, yaw, roll, jump, boost, handbrake
# ---------------------------------------------------------------------------
def make_action_table():
    actions = []
    for throttle in (-1, 0, 1):                        # ground
        for steer in (-1, 0, 1):
            for boost in (0, 1):
                for handbrake in (0, 1):
                    if boost == 1 and throttle != 1:
                        continue
                    actions.append([throttle or boost, steer, 0, steer, 0, 0, boost, handbrake])
    for pitch in (-1, 0, 1):                           # aerial
        for yaw in (-1, 0, 1):
            for roll in (-1, 0, 1):
                for jump in (0, 1):
                    for boost in (0, 1):
                        if jump == 1 and yaw != 0:
                            continue
                        if pitch == roll == jump == 0:
                            continue
                        handbrake = jump == 1 and (pitch != 0 or yaw != 0 or roll != 0)
                        actions.append([boost, yaw, pitch, yaw, roll, jump, boost, handbrake])
    return np.array(actions, dtype=np.float64)


ACTION_TABLE = make_action_table()
ZERO_CMD = np.zeros(8)

FEATURE_NAMES = (
    ["ball_pos_x", "ball_pos_y", "ball_pos_z", "ball_vel_x", "ball_vel_y", "ball_vel_z",
     "ball_angvel_x", "ball_angvel_y", "ball_angvel_z"]
    + [f"pad_timer_{i}" for i in range(NUM_PADS)]
    + ["is_holding_jump", "handbrake", "has_jumped", "is_jumping", "has_flipped", "is_flipping",
       "has_double_jumped", "can_flip", "air_time_since_jump"]
    + [f"{who}_{n}" for who in ("me", "opp") for n in
       ["pos_x", "pos_y", "pos_z", "fwd_x", "fwd_y", "fwd_z", "up_x", "up_y", "up_z",
        "vel_x", "vel_y", "vel_z", "angvel_x", "angvel_y", "angvel_z",
        "boost", "demo_timer", "on_ground", "is_boosting", "is_supersonic"]]
    + [f"padvis{s}_{n}" for s in range(NEAREST_PADS) for n in
       ["forward", "right", "dist", "big", "present"]]
)
assert len(FEATURE_NAMES) == OBS_SIZE


# ---------------------------------------------------------------------------
# Plain data containers (independent of ctypes / rlbot)
# ---------------------------------------------------------------------------
class CarSnap:
    """One car, in RLBot's conventions: Euler rotation (pitch, yaw, roll) in radians.

    The last four are optional extras that RLBot v5 provides (None = not known: the tracker then
    works it out itself from the commands it sent): dodged (flip used, as opposed to a plain
    double jump), air_jumping (the initial jump's force is still acting), dodge_elapsed (seconds
    since the flip started), demo_timer (seconds until respawn).
    """
    __slots__ = ("pos", "euler", "vel", "ang_vel", "boost", "has_wheel_contact", "is_super_sonic",
                 "jumped", "double_jumped", "demolished", "team",
                 "dodged", "air_jumping", "dodge_elapsed", "demo_timer")

    def __init__(self, pos, euler, vel, ang_vel, boost, has_wheel_contact, is_super_sonic,
                 jumped, double_jumped, demolished, team,
                 dodged=None, air_jumping=None, dodge_elapsed=None, demo_timer=None):
        self.pos = np.asarray(pos, dtype=np.float64)
        self.euler = np.asarray(euler, dtype=np.float64)
        self.vel = np.asarray(vel, dtype=np.float64)
        self.ang_vel = np.asarray(ang_vel, dtype=np.float64)
        self.boost = float(boost)
        self.has_wheel_contact = bool(has_wheel_contact)
        self.is_super_sonic = bool(is_super_sonic)
        self.jumped = bool(jumped)
        self.double_jumped = bool(double_jumped)
        self.demolished = bool(demolished)
        self.team = int(team)
        self.dodged = dodged
        self.air_jumping = air_jumping
        self.dodge_elapsed = dodge_elapsed
        self.demo_timer = demo_timer


class Snapshot:
    """The whole game at one physics tick. pads = list of (is_active, timer) in RLBot's order."""
    __slots__ = ("time", "frame", "ball_pos", "ball_vel", "ball_ang_vel", "cars", "pads")

    def __init__(self, time, frame, ball_pos, ball_vel, ball_ang_vel, cars, pads):
        self.time = float(time)
        self.frame = int(frame)
        self.ball_pos = np.asarray(ball_pos, dtype=np.float64)
        self.ball_vel = np.asarray(ball_vel, dtype=np.float64)
        self.ball_ang_vel = np.asarray(ball_ang_vel, dtype=np.float64)
        self.cars = cars
        self.pads = pads


AIR_ON_GROUND = 0     # rlbot AirState values: OnGround, Jumping, DoubleJumping, Dodging, InAir
AIR_JUMPING = 1
PHASE_COUNTDOWN, PHASE_KICKOFF, PHASE_ACTIVE = 1, 2, 3     # rlbot MatchPhase values we play in


def snapshot_from_packet(packet, use_extras=True):
    """RLBot v5 GamePacket (flat.GamePacket, or anything with the same attribute names) -> Snapshot.

    use_extras=False ignores the v5-only fields (testing the tracker's own model)."""
    def v3(v):
        return (v.x, v.y, v.z)

    cars = []
    for p in packet.players:
        ph = p.physics
        air = int(p.air_state)
        cars.append(CarSnap(
            v3(ph.location), (ph.rotation.pitch, ph.rotation.yaw, ph.rotation.roll),
            v3(ph.velocity), v3(ph.angular_velocity), p.boost, air == AIR_ON_GROUND,
            p.is_supersonic, p.has_jumped, p.has_double_jumped or p.has_dodged,
            p.demolished_timeout > 0, p.team,
            **(dict(dodged=bool(p.has_dodged), air_jumping=(air == AIR_JUMPING),
                   dodge_elapsed=float(p.dodge_elapsed), demo_timer=max(0.0, float(p.demolished_timeout)))
               if use_extras else {})))
    b = packet.balls[0].physics
    pads = [(bool(x.is_active), float(x.timer)) for x in packet.boost_pads]
    mi = packet.match_info
    return Snapshot(mi.seconds_elapsed, mi.frame_num, v3(b.location), v3(b.velocity),
                    v3(b.angular_velocity), cars, pads)


def round_is_playable(packet):
    """True during the kickoff countdown, kickoff and open play (not goal / replay / pause / end)."""
    return int(packet.match_info.match_phase) in (PHASE_COUNTDOWN, PHASE_KICKOFF, PHASE_ACTIVE)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
def euler_to_axes(pitch, yaw, roll):
    """RLBot Rotator (radians) -> (forward, right, up) unit vectors in world coordinates.

    This is the standard RLBot orientation formula (the same one RLU / Orientation uses).
    Naming trap: RLGym's "right" (column 1 of its rotation matrix, the +y axis of the car) is
    what RLBot calls "left". Everything here uses RLGym's naming, because that is what the bot
    was trained with (pad vision's "right" number is measured along that axis).
    """
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    forward = np.array([cp * cy, cp * sy, sp])
    left = np.array([cy * sp * sr - cr * sy, sy * sp * sr + cr * cy, -cp * sr])
    up = np.array([-cr * cy * sp - sr * sy, -cr * sy * sp + sr * cy, cp * cr])
    return forward, left, up


def axes_to_euler(forward, right, up):
    """Inverse of euler_to_axes (used by check_obs.py to fake RLBot packets from the simulator)."""
    pitch = math.asin(max(-1.0, min(1.0, float(forward[2]))))
    yaw = math.atan2(forward[1], forward[0])
    roll = math.atan2(-right[2], up[2])       # (RLBot) left.z = -cp*sr, up.z = cp*cr
    return pitch, yaw, roll


# ---------------------------------------------------------------------------
# The tracker + observation builder
# ---------------------------------------------------------------------------
class ObsTracker:
    """Follows one car (index `me`) through a match and builds its observation.

    Call update(snapshot, cmd) once for EVERY physics tick you get a new packet for (cmd = the
    8-number action row that was applied to produce that tick, or None if unknown), and
    build_obs(snapshot) whenever you need a decision (every 8 ticks).

    pad_map[i] = index in RLBot's pad list of RLGym's pad i (match them by location).
    """

    def __init__(self, me, pad_map=None, timer_is_elapsed=True):
        self.me = me
        self.pad_map = np.arange(NUM_PADS) if pad_map is None else np.asarray(pad_map, dtype=int)
        self.timer_is_elapsed = timer_is_elapsed
        self.reset()

    def reset(self):
        self.t = None
        self.cmd = ZERO_CMD.copy()          # command that produced the latest snapshot
        self.cmd_prev = ZERO_CMD.copy()     # ... and the one before (sim effects lag one tick)
        self.handbrake = 0.0
        self.boost_active_time = 0.0
        self.zero_boost_ticks = 0
        self.holding_jump = False
        self.is_jumping = False
        self.jump_time = 0.0
        self.air_time = 0.0
        self.flip_kind = None               # None / "flip" / "double"
        self.flip_time = 0.0
        self.prev_jumped = False
        self.prev_eff_jump = False
        self.prev_dj = False
        self.opp_boost_prev = None
        self.opp_drop_time = -10.0
        self.fractional_boost = False
        self.demo_start = {}
        self.pad_remaining = np.zeros(NUM_PADS)     # RLGym pad order
        self.pad_prev_active = np.ones(NUM_PADS, dtype=bool)
        self.pad_taken_at = np.full(NUM_PADS, -1e9)
        self.pad_seen = np.zeros(NUM_PADS, dtype=bool)
        self.timer_votes = [0, 0]           # [timer went up while inactive, went down]
        self.pad_last_timer = np.full(NUM_PADS, np.nan)

    # -- per tick --------------------------------------------------------------------------
    def update(self, snap, cmd=None):
        me = snap.cars[self.me]
        first = self.t is None
        dt = 0.0 if first else min(max(snap.time - self.t, 0.0), 0.25)
        self.t = snap.time
        cmd = ZERO_CMD.copy() if cmd is None else np.asarray(cmd, dtype=np.float64)
        self.cmd_prev, self.cmd = self.cmd, cmd
        eff = self.cmd_prev                 # the simulator shows a command's effect one tick late

        # handbrake ramps toward the pressed value
        target = 1.0 if eff[7] > 0 else 0.0
        if target > self.handbrake:
            self.handbrake = min(target, self.handbrake + HANDBRAKE_UP * dt)
        else:
            self.handbrake = max(target, self.handbrake - HANDBRAKE_DOWN * dt)

        # boost flame: on while boost is pressed with fuel, and for at least BOOST_MIN_TIME
        # RLBot's boost is a whole number: 0 can mean "0.4 left", so allow 2 ticks of grace.
        self.zero_boost_ticks = 0 if me.boost > 0 else self.zero_boost_ticks + 1
        has_fuel = me.boost > 0 or (self.boost_active_time > 0 and self.zero_boost_ticks <= 2)
        if has_fuel and (eff[6] > 0 or 0 < self.boost_active_time < BOOST_MIN_TIME - 1e-6):
            self.boost_active_time += dt
        else:
            self.boost_active_time = 0.0

        # jump / flip state
        self.holding_jump = eff[5] > 0       # RLGym shows the jump button one tick late too
        jumped, dj = me.jumped, me.double_jumped
        on_ground = me.has_wheel_contact
        jump_edge = eff[5] > 0 and not self.prev_eff_jump
        self.prev_eff_jump = eff[5] > 0
        if (jumped and not self.prev_jumped) or (on_ground and jump_edge and not dj):
            self.is_jumping, self.jump_time = True, 0.0
        elif self.is_jumping:
            self.jump_time += dt
            if self.jump_time >= JUMP_MAX_TIME or (not self.holding_jump and self.jump_time >= JUMP_MIN_TIME):
                self.is_jumping = False
        if not jumped:
            self.is_jumping = False
        if dj and not self.prev_dj:
            src = cmd if cmd[5] > 0 else self.cmd_prev
            direction = max(abs(src[2]), abs(src[3]), abs(src[4])) >= 0.5
            if me.dodged is not None:
                direction = me.dodged                  # RLBot v5 says which one it was
            self.flip_kind = "flip" if direction else "double"
            self.flip_time = dt
        elif dj:
            self.flip_time += dt
            if me.dodge_elapsed is not None and self.flip_kind == "flip":
                self.flip_time = me.dodge_elapsed
        else:
            self.flip_kind = None
            self.flip_time = 0.0
        if on_ground or not jumped or self.is_jumping:
            self.air_time = 0.0
        else:
            self.air_time += dt
        self.prev_jumped, self.prev_dj = jumped, dj

        # opponent boost flame (RLBot only gives whole-number boost: any drop = boosting)
        for j, c in enumerate(snap.cars):
            if j == self.me:
                continue
            if abs(c.boost - round(c.boost)) > 1e-3:
                self.fractional_boost = True       # RLBot v5 reports exact boost, v4 whole numbers
            if self.opp_boost_prev is not None and c.boost < self.opp_boost_prev - 0.01:
                self.opp_drop_time = snap.time
            self.opp_boost_prev = c.boost
            break

        # demolition timers
        for j, c in enumerate(snap.cars):
            if c.demolished:
                self.demo_start.setdefault(j, snap.time)
            else:
                self.demo_start.pop(j, None)

        self._update_pads(snap)

    def _update_pads(self, snap):
        for i in range(NUM_PADS):
            j = self.pad_map[i]
            if j >= len(snap.pads):
                continue
            active, timer = snap.pads[j]
            if active:
                self.pad_remaining[i] = 0.0
            else:
                if self.pad_prev_active[i] and self.pad_seen[i]:
                    self.pad_taken_at[i] = snap.time                       # just taken
                elif not self.pad_seen[i] or self.pad_taken_at[i] < -1e8:
                    elapsed = timer if self.timer_is_elapsed else PAD_RECHARGE[i] - timer
                    self.pad_taken_at[i] = snap.time - min(max(elapsed, 0.0), PAD_RECHARGE[i])
                self.pad_remaining[i] = max(0.0, PAD_RECHARGE[i] - (snap.time - self.pad_taken_at[i]))
                last = self.pad_last_timer[i]
                if not np.isnan(last) and abs(timer - last) > 1e-6:
                    rose = timer > last
                    if rose == self.timer_is_elapsed or abs(timer - last) < 0.5:
                        # keeps moving the way we think the timer runs: it tells us what the timer means
                        self.timer_votes[0 if rose else 1] += 1
                    else:
                        # the timer jumped the other way = the pad was taken AGAIN the moment it
                        # came back (we never saw it active): restart our own countdown
                        elapsed = timer if self.timer_is_elapsed else PAD_RECHARGE[i] - timer
                        self.pad_taken_at[i] = snap.time - min(max(elapsed, 0.0), PAD_RECHARGE[i])
                        self.pad_remaining[i] = max(0.0, PAD_RECHARGE[i] - (snap.time - self.pad_taken_at[i]))
            self.pad_last_timer[i] = timer if not active else np.nan
            self.pad_prev_active[i] = active
            self.pad_seen[i] = True
        votes_up, votes_down = self.timer_votes
        if votes_up + votes_down >= 30:      # enough evidence: trust it from now on
            self.timer_is_elapsed = votes_up >= votes_down

    # -- the observation -------------------------------------------------------------------
    def build_obs(self, snap):
        me = snap.cars[self.me]
        enemies = [c for j, c in enumerate(snap.cars) if c.team != me.team]
        opp = enemies[0] if enemies else None
        orange = me.team == 1
        inv = INV_VEC if orange else np.ones(3)

        obs = np.zeros(OBS_SIZE, dtype=np.float64)
        obs[0:3] = snap.ball_pos * inv * POS_COEF
        obs[3:6] = snap.ball_vel * inv * LIN_VEL_COEF
        obs[6:9] = snap.ball_ang_vel * inv * ANG_VEL_COEF
        timers = self.pad_remaining[::-1] if orange else self.pad_remaining
        obs[9:43] = timers * PAD_TIMER_COEF

        on_ground = self._on_ground(me, True)
        has_flip = self.flip_kind is None and self.air_time < DOUBLEJUMP_MAX_DELAY
        can_flip = (not on_ground) and (not self.holding_jump) and has_flip
        is_jumping = self.is_jumping if me.air_jumping is None else me.air_jumping
        obs[43:52] = (float(self.holding_jump), self.handbrake, float(me.jumped),
                      float(is_jumping), float(self.flip_kind == "flip" and True),
                      float(self.flip_kind == "flip" and self.flip_time < FLIP_TORQUE_TIME),
                      float(self.flip_kind == "double"), float(can_flip), self.air_time)

        obs[52:72] = self._car_obs(me, inv, own=True, snap=snap)
        if opp is not None:
            obs[72:92] = self._car_obs(opp, inv, own=False, snap=snap)

        # pad vision: world frame (not mirrored), car's own forward / right
        fwd, right, _ = euler_to_axes(*me.euler)
        avail = np.nonzero(self.pad_remaining == 0)[0]
        if len(avail):
            d = BOOST_LOCATIONS[avail] - me.pos
            dist = np.linalg.norm(d, axis=1)
            for slot, k in enumerate(np.argsort(dist, kind="stable")[:NEAREST_PADS]):
                b = 92 + slot * FEATURES_PER_PAD
                obs[b:b + FEATURES_PER_PAD] = (float(d[k] @ fwd) * DIST_COEF,
                                               float(d[k] @ right) * DIST_COEF,
                                               float(dist[k]) * DIST_COEF,
                                               PAD_BIG[avail[k]], 1.0)
        return obs.astype(np.float32)

    def _on_ground(self, car, own):
        """RLGym: 3+ wheels touching. RLBot v5's OnGround needs all wheels, and the first ~0.04 s of
        a jump still has the wheels down in the simulator, so count those ticks as ground too."""
        if car.has_wheel_contact:
            return True
        return bool(own and car.air_jumping and self.is_jumping and self.jump_time < 0.04)

    def _car_obs(self, car, inv, own, snap):
        fwd, _, up = euler_to_axes(*car.euler)
        if own:
            boosting = self.boost_active_time > 0
        else:
            boosting = (snap.time - self.opp_drop_time) < (EXACT_BOOST_WINDOW if self.fractional_boost else OPP_BOOST_WINDOW)
        if car.demo_timer is not None:
            demo = car.demo_timer
        elif car.demolished:
            demo = max(0.0, DEMO_RESPAWN_SECONDS - (snap.time - self.demo_start.get(
                snap.cars.index(car), snap.time)))
        else:
            demo = 0.0
        return np.concatenate([
            car.pos * inv * POS_COEF, fwd * inv, up * inv,
            car.vel * inv * LIN_VEL_COEF, car.ang_vel * inv * ANG_VEL_COEF,
            [car.boost * BOOST_COEF, demo, float(self._on_ground(car, own)), float(boosting),
             float(car.is_super_sonic)]])


def match_pads(rlbot_pad_locations):
    """pad_map for ObsTracker: for each RLGym pad, the index of the nearest RLBot pad (by x, y).

    rlbot_pad_locations: list of (x, y, z) in the order of packet.game_boosts / field info.
    """
    loc = np.asarray(rlbot_pad_locations, dtype=np.float64)
    pad_map = np.zeros(NUM_PADS, dtype=int)
    for i in range(NUM_PADS):
        d = np.linalg.norm(loc[:, :2] - BOOST_LOCATIONS[i, :2], axis=1)
        pad_map[i] = int(np.argmin(d))
        if d[pad_map[i]] > 30:
            raise ValueError(f"RLBot has no boost pad near {BOOST_LOCATIONS[i]} (nearest is "
                             f"{d[pad_map[i]]:.0f} uu away): is this the standard Soccar map?")
    if len(set(pad_map.tolist())) != NUM_PADS:
        raise ValueError("Two RLGym pads matched the same RLBot pad.")
    return pad_map
