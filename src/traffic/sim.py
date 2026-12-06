"""Run one SUMO episode with a controller and collect traffic metrics."""
import atexit
import os
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sumo

from traffic.controllers import Observation, make_controller
from traffic.network import (ARM_LENGTH_M, PHASE_LANES, SIGNAL_STATES, SPEED_MS, actuated_program,
                             build_network)
from traffic.safety import N_PHASES, SafetyLayer
from traffic.scenarios import Scenario, write_routes

FREE_FLOW_S = 2 * ARM_LENGTH_M / SPEED_MS
HALT_SPEED_MS = 0.1
YELLOW_CODE, ALLRED_CODE = -1, -2       # phase_series values other than a green phase
_LANES = tuple(lane for lanes in PHASE_LANES for lane in lanes)


@dataclass
class EpisodeResult:
    metrics: dict
    queue_series: np.ndarray    # halting vehicles on all incoming lanes, per measured second
    phase_series: np.ndarray    # green phase 0-3, -1 yellow, -2 all-red, per measured second


def ensure_network(settings) -> Path:
    net = settings.paths.net_dir / "intersection.net.xml"
    return net if net.exists() else build_network(settings.paths.net_dir)


def _scheduled_departures(route_file: Path) -> dict[str, float]:
    return {v.get("id"): float(v.get("depart")) for v in ET.parse(route_file).getroot().iter("vehicle")}


def _builtin_state(state: str) -> tuple[int, int]:
    """(phase code, phase) of a SUMO signal string; phase is -1 when it cannot be told."""
    if "G" in state or "g" in state:
        phase = next(p for p in range(N_PHASES) if SIGNAL_STATES[(p, "green")] == state)
        return phase, phase
    return (YELLOW_CODE if "y" in state else ALLRED_CODE), -1


class _Observer:
    """Keeps the halting time of every vehicle and turns lane contents into Observations."""

    def __init__(self, sim):
        self.sim = sim
        self.wait: dict[str, int] = {}
        self.last_served = [0] * N_PHASES

    def accumulate(self) -> None:
        vehicle = self.sim.vehicle
        for vid in vehicle.getIDList():
            if vehicle.getSpeed(vid) < HALT_SPEED_MS:
                self.wait[vid] = self.wait.get(vid, 0) + 1

    def observe(self, t: int, safety: SafetyLayer) -> Observation:
        values = np.zeros((5, N_PHASES))
        for p, lanes in enumerate(PHASE_LANES):
            for lane in lanes:
                for vid in self.sim.lane.getLastStepVehicleIDs(lane):
                    if self.sim.vehicle.getSpeed(vid) < HALT_SPEED_MS:
                        waited = self.wait.get(vid, 0)
                        values[0, p] += 1
                        values[1, p] += waited
                        values[2, p] = max(values[2, p], waited)
                    else:
                        values[3, p] += 1
            if safety.in_green and safety.current_phase == p:
                self.last_served[p] = t
            values[4, p] = t - self.last_served[p]
        return Observation(*values, current_phase=safety.current_phase, green_elapsed=safety.green_elapsed)


def run_episode(sc: Scenario, ctrl_spec: dict, settings, gui: bool = False, gui_args=(),
                additional=(), observer=None) -> EpisodeResult:
    """Simulate warm-up plus measured time and report metrics for the measured part.

    Only vehicles scheduled to depart in the measured window are counted. A vehicle's
    delay runs from its scheduled departure to its arrival, or to the end of the episode
    if it never arrives (including vehicles that never got into the network).
    ``gui_args`` are extra viewer options and ``additional`` extra SUMO additional files.
    ``observer`` may watch the episode: it gets ``start`` once and ``step`` every second.
    """
    if gui:
        import traci as sim
    else:
        import libsumo as sim

    net = ensure_network(settings)
    controller = make_controller(ctrl_spec)
    controller.reset(sc)
    warmup, end = settings.episode.warmup_s, settings.episode.warmup_s + sc.duration_s
    safety_cfg = settings.safety
    safety = SafetyLayer(safety_cfg.yellow, safety_cfg.all_red, safety_cfg.min_green, safety_cfg.max_green)

    queue_series = np.zeros(sc.duration_s, dtype=np.int32)
    phase_series = np.zeros(sc.duration_s, dtype=np.int8)
    departed, arrived = set(), {}
    n_switches = 0

    with tempfile.TemporaryDirectory(prefix="traffic_") as tmp:
        routes = write_routes(sc, net, tmp, warmup)
        scheduled = _scheduled_departures(routes)
        binary = Path(sumo.SUMO_HOME) / "bin" / ("sumo-gui" if gui else "sumo")
        cmd = [str(binary), "-n", str(net), "-r", str(routes), "--seed", str(sc.seed),
               "--step-length", str(settings.episode.step_s), "--no-step-log", "true",
               "--no-warnings", "true", "--time-to-teleport", "-1"]
        extras = [str(path) for path in additional]
        if controller.uses_builtin_tls:
            extra = Path(tmp) / "actuated.add.xml"
            extra.write_text(actuated_program(safety_cfg.min_green, safety_cfg.max_green), encoding="utf-8")
            extras.append(str(extra))
        if extras:
            cmd += ["-a", ",".join(extras)]
        if gui:
            cmd += [str(arg) for arg in gui_args]

        sim.start(cmd)
        try:
            if controller.uses_builtin_tls:
                sim.trafficlight.setProgram("C", "actuated")
            tracker = _Observer(sim)
            if observer is not None:
                observer.start(sim, scheduled, warmup, end)
            shown, previous_code = None, 0
            for t in range(end):
                if not controller.uses_builtin_tls:
                    obs = tracker.observe(t, safety) if controller.uses_observation else None
                    state = safety.step(controller.request(t, obs, safety))
                    code = state.phase if state.kind == "green" else (
                        YELLOW_CODE if state.kind == "yellow" else ALLRED_CODE)
                    signal = SIGNAL_STATES[(state.phase, state.kind)]
                    if signal != shown:
                        sim.trafficlight.setRedYellowGreenState("C", signal)
                        shown = signal
                sim.simulationStep()
                if controller.uses_builtin_tls:
                    code, _ = _builtin_state(sim.trafficlight.getRedYellowGreenState("C"))
                departed.update(sim.simulation.getDepartedIDList())
                now = sim.simulation.getTime()
                for vid in sim.simulation.getArrivedIDList():
                    arrived[vid] = now
                tracker.accumulate()
                if t >= warmup:
                    i = t - warmup
                    queue_series[i] = sum(sim.lane.getLastStepHaltingNumber(lane) for lane in _LANES)
                    phase_series[i] = code
                    if code == YELLOW_CODE and previous_code >= 0:
                        n_switches += 1
                previous_code = code
                if observer is not None:
                    observer.step(t, sim, controller, tracker.wait, arrived)
        finally:
            sim.close()

    measured = [vid for vid, depart in scheduled.items() if warmup <= depart < end]
    done = [vid for vid in measured if vid in arrived]
    inserted = [vid for vid in measured if vid in departed]
    delay = [max(0.0, arrived.get(vid, end) - scheduled[vid] - FREE_FLOW_S) for vid in measured]
    waits = np.array([tracker.wait.get(vid, 0) for vid in inserted], dtype=float)

    def mean(values) -> float:
        return float(np.mean(values)) if len(values) else 0.0

    metrics = {
        "mean_delay": mean(delay),
        "avg_wait": mean(waits),
        "avg_queue": float(queue_series.mean()),
        "max_queue": float(queue_series.max()),
        "throughput": float(len(done)),
        "avg_travel_time": mean([arrived[vid] - scheduled[vid] for vid in done]),
        "max_wait": float(waits.max()) if len(waits) else 0.0,
        "n_longwait": float((waits > settings.fitness.longwait_s).sum()),
        "n_switches": float(n_switches),
        "n_uninserted": float(len(measured) - len(inserted)),
        "n_unfinished": float(len(inserted) - len(done)),
        "n_vehicles": float(len(measured)),
    }
    return EpisodeResult(metrics, queue_series, phase_series)


# --- parallel runs ---------------------------------------------------------------

_pool: ProcessPoolExecutor | None = None
_pool_size = 0


def _run_job(job) -> EpisodeResult:
    return run_episode(*job)


def shutdown_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.shutdown()
        _pool = None


atexit.register(shutdown_pool)


def worker_count(settings, workers: int | None = None) -> int:
    return workers or settings.eval.workers or max(1, (os.cpu_count() or 2) - 1)


def run_many(pairs: list[tuple[Scenario, dict]], settings, workers: int | None = None) -> list[EpisodeResult]:
    """Run (scenario, controller spec) pairs in parallel processes, keeping their order."""
    ensure_network(settings)          # build once here, not racing in the workers
    jobs = [(sc, spec, settings) for sc, spec in pairs]
    n = worker_count(settings, workers)
    if n == 1 or len(jobs) <= 1:
        return [_run_job(job) for job in jobs]
    global _pool, _pool_size
    if _pool is None or _pool_size != n:
        shutdown_pool()
        _pool, _pool_size = ProcessPoolExecutor(max_workers=n), n
    return list(_pool.map(_run_job, jobs))
