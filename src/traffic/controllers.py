"""Signal controllers. Each one only requests a phase; the safety layer decides.

Worker processes receive a controller as a plain dict (a "spec") and build it with
make_controller().
"""
from dataclasses import dataclass

import numpy as np
from deap import gp

from traffic.gp_primitives import make_pset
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


class PlanSelectorController(FixedTimeController):
    """Fixed timing whose plan follows a schedule, one plan per segment (hour).

    A new plan takes effect only when a cycle starts, so no cycle is cut short.
    """

    def __init__(self, schedule: list, segment_s: int = 900, offset_s: int = 0):
        self.schedule = [[int(g) for g in plan] for plan in schedule]
        super().__init__(self.schedule[0])
        self.segment_s, self.offset_s = segment_s, offset_s
        self._last_phase = None

    def reset(self, scenario) -> None:
        self.greens = self.schedule[0]
        self._last_phase = None

    def request(self, t, obs, safety):
        if safety.current_phase == 0 and self._last_phase != 0:
            segment = max(0, (t - self.offset_s) // self.segment_s)
            self.greens = self.schedule[min(segment, len(self.schedule) - 1)]
        self._last_phase = safety.current_phase
        return super().request(t, obs, safety)


class ActuatedController(Controller):
    """SUMO's built-in actuated control on the same phases and min/max green (reference)."""

    uses_builtin_tls = True


_PSET = make_pset()


class GPController(Controller):
    """Scores each phase with an evolved expression and requests the best one."""

    uses_observation = True

    def __init__(self, expr: str, decision_interval_s: int = 5):
        self.expr = expr
        self.interval = decision_interval_s
        self._rule = gp.compile(expr, _PSET)
        self._last_decision = None
        self.last_eval = None       # (t, scores, chosen phase) of the latest decision

    def reset(self, scenario) -> None:
        self._last_decision = None
        self.last_eval = None

    def scores(self, obs: Observation) -> np.ndarray:
        """One score per phase; NaN and infinities become -inf (never chosen)."""
        is_green = (np.arange(N_PHASES) == obs.current_phase).astype(float)
        with np.errstate(all="ignore"):
            raw = self._rule(obs.queue, obs.wait_total, obs.wait_max, obs.approaching, obs.since_served,
                             is_green, is_green * obs.green_elapsed, obs.queue.sum() - obs.queue)
            values = np.broadcast_to(np.asarray(raw, dtype=float), (N_PHASES,))
        return np.where(np.isfinite(values), values, -np.inf)

    def request(self, t, obs, safety):
        if not (safety.can_switch or safety.must_switch):
            return None
        if not safety.must_switch and self._last_decision is not None and t - self._last_decision < self.interval:
            return None
        self._last_decision = t
        scores = self.scores(obs)
        chosen = self._choose(scores, safety)
        self.last_eval = (t, scores, chosen)
        return chosen

    @staticmethod
    def _choose(scores: np.ndarray, safety: SafetyLayer) -> int | None:
        current = safety.current_phase
        if safety.must_switch:
            scores = scores.copy()
            scores[current] = -np.inf
        if not np.isfinite(scores).any():
            return None
        best = int(np.argmax(scores))
        return current if scores[current] >= scores[best] else best


# kind -> factory(spec) ; later modules register more kinds here
CONTROLLERS = {
    "fixed": lambda spec: FixedTimeController(spec["greens"]),
    "actuated": lambda spec: ActuatedController(),
    "gp": lambda spec: GPController(spec["expr"], spec.get("decision_interval_s", 5)),
    "selector": lambda spec: PlanSelectorController(spec["schedule"], spec.get("segment_s", 900),
                                                    spec.get("offset_s", 0)),
}


def make_controller(spec: dict) -> Controller:
    try:
        factory = CONTROLLERS[spec["kind"]]
    except KeyError:
        raise ValueError(f"unknown controller spec {spec!r}") from None
    return factory(spec)
