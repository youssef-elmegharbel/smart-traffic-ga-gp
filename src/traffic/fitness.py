"""Fitness functions (minimised). The weights live in config/settings.yaml."""
from statistics import fmean


def ga_fitness(results, w) -> float:
    """Mean over episodes of mean delay plus a smaller term for the longest queue."""
    return fmean(r.metrics["mean_delay"] + w.w_queue * r.metrics["max_queue"] for r in results)


def gp_fitness(results, tree_size: int, w, measure_s: int = 900) -> float:
    """Delay, penalised for very long waits, frequent switching and a large tree."""
    minutes = measure_s / 60
    traffic_cost = fmean(
        r.metrics["mean_delay"]
        + w.w_longwait * r.metrics["n_longwait"]
        + w.w_switch * r.metrics["n_switches"] / minutes
        for r in results
    )
    return traffic_cost + w.w_size * tree_size
