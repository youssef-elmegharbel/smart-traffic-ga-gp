"""Signal safety layer. Controllers only request a phase; this decides what is shown."""
from typing import Literal, NamedTuple

N_PHASES = 4


class SignalState(NamedTuple):
    phase: int
    kind: Literal["green", "yellow", "allred"]


class SafetyLayer:
    """One call to step() per second.

    A green lasts at least `min_green` and at most `max_green` seconds, and every change
    of phase passes through `yellow` seconds of yellow and `all_red` seconds of all-red.
    """

    def __init__(self, yellow: int = 3, all_red: int = 2, min_green: int = 8, max_green: int = 60):
        self.yellow, self.all_red = yellow, all_red
        self.min_green, self.max_green = min_green, max_green
        self.current_phase = 0
        self.green_elapsed = 0
        self._target = None          # phase being changed to, None while green
        self._transition_s = 0

    @property
    def in_green(self) -> bool:
        return self._target is None

    @property
    def can_switch(self) -> bool:
        return self.in_green and self.green_elapsed >= self.min_green

    @property
    def must_switch(self) -> bool:
        return self.in_green and self.green_elapsed >= self.max_green

    def step(self, requested_phase: int | None) -> SignalState:
        if requested_phase is not None and requested_phase not in range(N_PHASES):
            raise ValueError(f"unknown phase {requested_phase!r}")

        if self.in_green:
            wants_other = requested_phase is not None and requested_phase != self.current_phase
            if not (self.must_switch or (self.can_switch and wants_other)):
                self.green_elapsed += 1
                return SignalState(self.current_phase, "green")
            self._target = int(requested_phase) if wants_other else (self.current_phase + 1) % N_PHASES
            self._transition_s = 0

        self._transition_s += 1
        if self._transition_s <= self.yellow:
            return SignalState(self.current_phase, "yellow")
        if self._transition_s <= self.yellow + self.all_red:
            return SignalState(self.current_phase, "allred")
        self.current_phase, self._target = self._target, None
        self.green_elapsed = 1
        return SignalState(self.current_phase, "green")
