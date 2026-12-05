"""Signal controllers. Each one only requests a phase; the safety layer decides.

Worker processes receive a controller as a plain dict (a "spec") and build it with
make_controller().
"""
from dataclasses import dataclass

import numpy as np

from traffic.safety import N_PHASES, SafetyLayer


@dataclass
class Observation:
    """Per-phase measurements (arrays of length 4) plus the signal state."""

    queue: np.ndarray          # halting vehicles on the lanes the phase serves
    wait_total: np.ndarray     # summed halting time of those lanes' vehicles, s
    wait_max: np.ndarray       # longest halting time among them, s
    approaching: np.ndarray    # moving vehicles on those lanes
    since_served: np.ndarray   # seconds since the phase was last green (0 if green now)
    current_phase: int
    green_elapsed: int


class Controller:
    uses_builtin_tls = False       # True: SUMO's own signal program runs the junction
    uses_observation = False       # True: request() needs an Observation

    def reset(self, scenario) -> None:
        pass

    def request(self, t: int, obs: Observation | None, safety: SafetyLayer) -> int | None:
        return None


class FixedTimeController(Controller):
    def __init__(self, greens: list[int]):
        if len(greens) != N_PHASES:
            raise ValueError(f"need {N_PHASES} green times, got {greens}")
        self.greens = [int(g) for g in greens]

    def request(self, t, obs, safety):
        if safety.green_elapsed >= self.greens[safety.current_phase]:
            return (safety.current_phase + 1) % N_PHASES
        return None


class ActuatedController(Controller):
    """SUMO's built-in actuated control on the same phases and min/max green (reference)."""

    uses_builtin_tls = True


# kind -> factory(spec) ; later modules register more kinds here
CONTROLLERS = {
    "fixed": lambda spec: FixedTimeController(spec["greens"]),
    "actuated": lambda spec: ActuatedController(),
}


def make_controller(spec: dict) -> Controller:
    try:
        factory = CONTROLLERS[spec["kind"]]
    except KeyError:
        raise ValueError(f"unknown controller spec {spec!r}") from None
    return factory(spec)
