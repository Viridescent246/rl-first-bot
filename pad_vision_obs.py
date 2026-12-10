"""Boost-pad vision: DefaultObs + where the nearest available boost pads are (added at ~258M).

DefaultObs only gives the bot the 34 pad respawn TIMERS (0 = available), never where any pad
is. To notice "a pad right next to me", the bot would have to memorise the position of all 34
numbered pads and compare them with its own position. In practice it drove straight past pads.

So this adds, for the NEAREST_PADS closest available pads (nearest first), 5 numbers each:
    forward   how far ahead of the car the pad is (negative = behind)      / 2300
    right     how far to the car's right it is (negative = to the left)   / 2300
    distance  straight-line distance                                        / 2300
    big       1 = big pad (100 boost), 0 = small pad (12 boost)
    present   1 = there is a pad in this slot, 0 = fewer pads available (slot is all zeros)

The numbers are measured from the car's own point of view, so they are identical for blue
and orange (no mirroring needed). The new numbers are added AFTER the 92 DefaultObs numbers:
a 92-input bot can still play by reading only the first 92 (evaluate.py does that), and
graft.py gives the existing bot zero weights for them so it starts out playing exactly the same.
"""
from typing import Any, Dict, List, Tuple

import numpy as np
from rlgym.api import AgentID, ObsBuilder
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import BOOST_LOCATIONS

NEAREST_PADS = 4
FEATURES_PER_PAD = 5
PAD_VISION_SIZE = NEAREST_PADS * FEATURES_PER_PAD   # 20 extra numbers
DIST_COEF = 1 / 2300

_PAD_POS = np.array(BOOST_LOCATIONS, dtype=np.float64)    # (34, 3), same order as boost_pad_timers
_PAD_BIG = (_PAD_POS[:, 2] > 72).astype(np.float64)       # big pads sit at z=73, small at z=70


class PadVisionObs(ObsBuilder[AgentID, np.ndarray, GameState, Tuple[str, int]]):
    def __init__(self, base: ObsBuilder):
        self.base = base

    def get_obs_space(self, agent: AgentID) -> Tuple[str, int]:
        kind, size = self.base.get_obs_space(agent)
        return kind, size + PAD_VISION_SIZE

    def reset(self, agents: List[AgentID], initial_state: GameState, shared_info: Dict[str, Any]) -> None:
        self.base.reset(agents, initial_state, shared_info)

    def build_obs(self, agents: List[AgentID], state: GameState,
                  shared_info: Dict[str, Any]) -> Dict[AgentID, np.ndarray]:
        obs = self.base.build_obs(agents, state, shared_info)
        available = np.asarray(state.boost_pad_timers) == 0
        for agent in agents:
            obs[agent] = np.concatenate([obs[agent], pad_vision(state.cars[agent], available)])
        return obs


def pad_vision(car, available: np.ndarray) -> np.ndarray:
    """The PAD_VISION_SIZE extra numbers for one car (see the module docstring)."""
    out = np.zeros(PAD_VISION_SIZE, dtype=np.float32)
    idx = np.nonzero(available)[0]
    if len(idx) == 0:
        return out
    d = _PAD_POS[idx] - car.physics.position                # car -> pad, world frame
    dist = np.linalg.norm(d, axis=1)
    order = np.argsort(dist)[:NEAREST_PADS]
    fwd, right = car.physics.forward, car.physics.right
    for slot, k in enumerate(order):
        base = slot * FEATURES_PER_PAD
        out[base:base + FEATURES_PER_PAD] = (float(d[k] @ fwd) * DIST_COEF,
                                             float(d[k] @ right) * DIST_COEF,
                                             float(dist[k]) * DIST_COEF,
                                             _PAD_BIG[idx[k]],
                                             1.0)
    return out
