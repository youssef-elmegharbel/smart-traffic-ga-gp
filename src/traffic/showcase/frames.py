"""Turn each simulated second of an episode into a small frame the page can draw.

Recording only reads from the simulation, so the episode and its metrics are unchanged.
"""
import math
import xml.etree.ElementTree as ET

from traffic.sim import FREE_FLOW_S, HALT_SPEED_MS, _LANES, EpisodeResult, ensure_network, run_episode


def junction_xy(settings) -> tuple[float, float]:
    root = ET.parse(ensure_network(settings)).getroot()
    junction = next(j for j in root.iter("junction") if j.get("id") == "C")
    return float(junction.get("x")), float(junction.get("y"))


def gp_entry(last_eval) -> dict:
    """Scores of the four phases at one GP decision; JSON has no infinities, so they become null."""
    _, scores, chosen = last_eval
    return {"s": [round(float(v), 3) if math.isfinite(v) else None for v in scores],
            "c": None if chosen is None else int(chosen)}


class FrameRecorder:
    """A run_episode observer that passes one frame per second to ``emit``.

    A frame holds the vehicles as a flat list [id, x, y, angle, waited, ...] with x and y
    in decimetres from the junction, the signal string, the number of halting vehicles on
    the incoming lanes, and the count and mean delay of the measured vehicles that have
    finished so far. ``waited`` is 0 while a vehicle moves.
    """

    def __init__(self, emit, centre: tuple[float, float]):
        self.emit = emit
        self.cx, self.cy = centre

    def start(self, sim, scheduled: dict, warmup: int, end: int) -> None:
        self.measured = {vid: depart for vid, depart in scheduled.items() if warmup <= depart < end}
        self.ids: dict[str, int] = {}
        self.counted: set[str] = set()
        self.delay_sum = 0.0

    def step(self, t: int, sim, controller, wait: dict, arrived: dict) -> None:
        cars = []
        vehicle = sim.vehicle
        for vid in vehicle.getIDList():
            x, y = vehicle.getPosition(vid)
            halted = vehicle.getSpeed(vid) < HALT_SPEED_MS
            cars += [self.ids.setdefault(vid, len(self.ids)),
                     round((x - self.cx) * 10), round((y - self.cy) * 10),
                     round(vehicle.getAngle(vid)), wait.get(vid, 0) if halted else 0]
        for vid in sim.simulation.getArrivedIDList():
            if vid in self.measured and vid not in self.counted:
                self.counted.add(vid)
                self.delay_sum += max(0.0, arrived[vid] - self.measured[vid] - FREE_FLOW_S)
        n = len(self.counted)
        frame = {"t": t, "c": cars, "s": sim.trafficlight.getRedYellowGreenState("C"),
                 "q": int(sum(sim.lane.getLastStepHaltingNumber(lane) for lane in _LANES)),
                 "n": n, "d": round(self.delay_sum / n, 2) if n else None}
        last = getattr(controller, "last_eval", None)
        if last is not None and last[0] == t:
            frame["gp"] = gp_entry(last)
        self.emit(frame)


def record_episode(sc, spec: dict, settings, emit) -> EpisodeResult:
    return run_episode(sc, spec, settings, observer=FrameRecorder(emit, junction_xy(settings)))
