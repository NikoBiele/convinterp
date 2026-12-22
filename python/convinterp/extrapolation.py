"""Extrapolation: the value of an interpolant at points outside its grid.

Each rule moves the points into the grid and evaluates the interpolant there. A rule is a function
of `evaluate` (the interpolant inside its grid: a list with one flat array of coordinates per axis
in, an array of values out), the coordinates `coords` in that form, and `grid`: the first knot, the
last knot, the spacing and the period of every axis.
"""

import numpy as np


def flat(evaluate, coords, grid):
    # the value at the nearest point of the grid
    return evaluate(_nearest(coords, grid))


def line(evaluate, coords, grid):
    # A straight line from the nearest point c of the grid to the point x outside it, with the
    # slope of the interpolant at c in that direction. The slope is taken between c and the point
    # c - tau*(x - c), one hundredth of a cell inside the grid.
    nearest = _nearest(coords, grid)
    values = evaluate(nearest)
    # how far outside every point is along each axis, in cells, so that the units don't matter
    cells = [np.abs(x - c) / h for x, c, (_, _, h, _) in zip(coords, nearest, grid)]
    # the largest of these over the axes: zero inside the grid
    farthest = np.maximum.reduce(cells)
    outside = np.flatnonzero(farthest != 0.0)
    if outside.size == 0:
        return values
    # an infinite coordinate has no straight line to it: its value becomes NaN, without a warning
    with np.errstate(invalid="ignore", divide="ignore"):
        tau = 1.0 / (100.0 * farthest[outside])
        inside = [c[outside] - tau * (x[outside] - c[outside]) for x, c in zip(coords, nearest)]
        end = values[outside]
        values[outside] = end + (end - evaluate(inside)) / tau
    return values


def periodic(evaluate, coords, grid):
    # the value at the point a whole number of periods away that lies in the grid
    return evaluate([_wrap(x, *axis) for x, axis in zip(coords, grid)])


def _nearest(coords, grid):
    # the nearest point of the grid
    return [np.clip(x, first, last) for x, (first, last, _, _) in zip(coords, grid)]


def _wrap(x, first, last, _, period):
    # coordinates outside the grid, moved into it by the smallest whole number of periods that
    # does; coordinates inside stay as they are
    # (an infinite coordinate has no such point: it becomes NaN, without a warning)
    with np.errstate(invalid="ignore"):
        x = np.where(x < first, x + np.ceil((first - x) / period) * period, x)
        x = np.where(x > last, x - np.ceil((x - last) / period) * period, x)
    # rounding can leave a moved point a little outside
    return np.clip(x, first, last)


# The rules by name. "throw" is the core's own error, and "natural" is "line" on a wider grid
RULES = {"throw": None, "flat": flat, "line": line, "natural": line, "periodic": periodic}
