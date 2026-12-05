"""The GP language: terminals and functions of a phase-scoring rule.

The functions work element-wise on numpy arrays, so one evaluation scores all phases.
"""
import random

import numpy as np
from deap import gp

TERMINALS = ("queue", "wait_total", "wait_max", "approaching", "since_served", "is_green",
             "green_elapsed", "others_queue")
CONSTANTS = (1, 5, 10)
PDIV_EPS = 1e-6


def add(a, b):
    return np.add(a, b)


def sub(a, b):
    return np.subtract(a, b)


def mul(a, b):
    return np.multiply(a, b)


def pdiv(a, b):
    """Protected division: 1 where the denominator is (almost) zero."""
    small = np.abs(b) < PDIV_EPS
    return np.where(small, 1.0, np.divide(a, np.where(small, 1.0, b)))


def minimum(a, b):
    return np.minimum(a, b)


def maximum(a, b):
    return np.maximum(a, b)


def if_gt(a, b, c, d):
    """c where a > b, else d."""
    return np.where(np.greater(a, b), c, d)


def random_constant():
    return round(random.uniform(-1.0, 1.0), 3)


def make_pset() -> gp.PrimitiveSet:
    pset = gp.PrimitiveSet("SCORE", len(TERMINALS))
    pset.renameArguments(**{f"ARG{i}": name for i, name in enumerate(TERMINALS)})
    for func, name, arity in ((add, "add", 2), (sub, "sub", 2), (mul, "mul", 2), (pdiv, "pdiv", 2),
                              (minimum, "min", 2), (maximum, "max", 2), (if_gt, "if_gt", 4)):
        pset.addPrimitive(func, arity, name=name)
    for value in CONSTANTS:
        pset.addTerminal(value)
    pset.addEphemeralConstant("traffic_const", random_constant)
    return pset
