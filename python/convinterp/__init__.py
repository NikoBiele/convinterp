"""convinterp: convolution interpolation with exact kernels, a Python interface to a Rust core."""

import numpy as np

from ._core import Interpolant1D, InterpolantND, evaluate_polynomial
from .extrapolation import RULES

__all__ = ["convolution_interpolation", "Interpolation", "evaluate_polynomial"]


class Interpolation:
    """A convolution interpolant. Call it with one coordinate per axis: numbers or arrays.

    Create one with `convolution_interpolation`.
    """

    def __init__(self, core, n_dims, extrap="throw"):
        # the compiled Rust interpolant that does the work, and its number of axes
        self._core = core
        self._n_dims = n_dims
        # the function for points outside the grid (None: an error), and the grid it works on
        self._rule = RULES[extrap]
        self._grid = core.grid

    def __call__(self, *coords):
        # one coordinate per axis
        if len(coords) != self._n_dims:
            raise TypeError(f"expected {self._n_dims} coordinates (one per axis), got {len(coords)}")
        # numbers, lists or arrays in float64, broadcast against each other to one common shape
        arrays = np.broadcast_arrays(*[_real_array(c, "coordinates") for c in coords])
        shape = arrays[0].shape
        points = [a.ravel() for a in arrays]
        if self._rule is None:
            values = self._evaluate(points)
        else:
            values = self._rule(self._evaluate, points, self._grid)
        # numbers in give a number out; arrays in give an array of the broadcast shape out
        return float(values[0]) if shape == () else values.reshape(shape)

    def _evaluate(self, points):
        # the interpolant inside its grid, at points given as one flat array per axis
        if self._n_dims == 1:
            # the 1D core takes a flat, contiguous array of points
            return self._core.evaluate(np.ascontiguousarray(points[0]))
        # the N-D core takes one row per point: shape (number of points, number of axes)
        return self._core.evaluate(np.column_stack(points))


def convolution_interpolation(knots, values, kernel="auto", bc="detect", derivative=0,
                              extrap="throw", period=None):
    """Interpolate data on a uniform grid in any number of dimensions, or differentiate or
    integrate it.

    Parameters
    ----------
    knots : array_like, or tuple of array_like
        For 1D data, the uniformly spaced, increasing knots. For N-D data, a tuple of N such
        arrays, one per axis of `values`.
    values : array_like
        The data at the knots: a 1D array, or an N-D array whose axis d runs along knots[d].
    kernel : str, default "auto"
        The interpolation kernel: "a0" (nearest neighbour), "a1" (linear), "a3", "a4", "a5",
        "a7", or the high-order kernels "b5", "b7", "b9", "b11", "b13". "auto" chooses by the
        number of dimensions N, as the Julia package does: "b7" for N ≤ 2, "b5" for N = 3, "a4"
        for N = 4 and 5, "a3" beyond (a stencil has (2·eqs)^N coefficients, so higher
        dimensions use narrower kernels).
    bc : str, (str, str), or sequence of (str, str), default "detect"
        Boundary conditions: one for every boundary, one (left, right) pair for every axis, or
        one (left, right) pair per axis. Each is "detect" (polynomial extrapolation where the data
        near the end are smooth, otherwise linear), "poly" (always polynomial; for "a4", "b5",
        "b9", "b11" and "b13" of a lower degree than "detect" uses, which for "a4" and "b5" gives
        a larger error at the ends), "linear", "quadratic", or "periodic" (the data repeat, see
        `period`; given for both ends of an axis).
    derivative : int or sequence of int, default 0
        Derivative order: one order for every axis, or one per axis. 0 is the interpolant
        itself, 1 its first derivative, and so on. A negative order −m is the m-fold integral
        along that axis, anchored at the axis's first knot: it is zero there, and so are all
        lower integrals. Orders can be mixed across axes, e.g. (-1, 1) integrates along the
        first axis and differentiates along the second. Derivatives are available up to order 1
        for "a3" to "a7", 3 for "b5" and 5 for "b7" to "b13";
        integrals up to order 2 for "a0" and "a1", 4 for "a3" to "a7", 6 for "b5" and 8 for
        "b7" to "b13". In N-D, integrals precompute tables of (Π_d (1 + m_d) − 1) times the size
        of the data, over the integral orders m_d; above 2 GiB a ValueError is raised.
    extrap : str, default "throw"
        What to return outside the grid: "throw" (a ValueError), "flat" (the value at the nearest
        point of the grid), "line" (a straight line from there, with the slope of the
        interpolant), "natural" (the data are first extended by the boundary condition, by one
        cell for "a3" and up to eight for "b13", and continued as with "line" beyond that; no
        integrals), or "periodic" (the data repeat, see `period`; no integrals). The rule doesn't
        change the interpolant inside the grid: for a result that is smooth where the periods
        meet, combine extrap="periodic" with bc="periodic".
    period : float, or sequence of (float or None), optional
        The length after which periodic data repeat, in the units of the knots, for bc="periodic"
        and extrap="periodic": one length for every axis, or one per axis, with None for an axis without one. By default
        the width of the data: they cover exactly one period, with the first value repeated as
        the last. A shorter period is for data that cover more than one period, not necessarily
        a whole number of them. It must be a whole number of grid spacings.

    Returns
    -------
    Interpolation
        Call it with one coordinate per axis: numbers, or arrays that broadcast against each
        other. Outside the data range `extrap` decides what it returns.

    Example
    -------
    >>> import numpy as np
    >>> from convinterp import convolution_interpolation
    >>> x = np.linspace(0.0, 2 * np.pi, 50)                            # uniform grid
    >>> itp = convolution_interpolation(x, np.sin(x))                  # interpolant of the data
    >>> round(itp(1.0), 6)                                             # sin(1)
    0.841471
    >>> d_itp = convolution_interpolation(x, np.sin(x), derivative=1)  # its first derivative
    >>> round(d_itp(1.0), 6)                                           # cos(1)
    0.540302
    >>> i_itp = convolution_interpolation(x, np.sin(x), derivative=-1) # its integral from x[0] = 0
    >>> round(i_itp(1.0), 6)                                           # 1 − cos(1)
    0.459698
    >>> y = np.linspace(0.0, 1.0, 30)                                  # a second axis
    >>> data = np.sin(x)[:, None] * np.exp(y)[None, :]                 # data on the 2D grid
    >>> itp2 = convolution_interpolation((x, y), data)                 # 2D interpolant
    >>> round(itp2(1.0, 0.5), 6)                                       # sin(1)·exp(0.5)
    1.387351
    >>> dxy = convolution_interpolation((x, y), data, derivative=(1, 1))  # ∂²/∂x∂y
    >>> round(dxy(1.0, 0.5), 6)                                        # cos(1)·exp(0.5)
    0.890808
    >>> ixy = convolution_interpolation((x, y), data, derivative=(-1, -1))  # ∫∫ from (0, 0)
    >>> round(ixy(1.0, 0.5), 6)                                        # (1 − cos(1))·(exp(0.5) − 1)
    0.298216
    """
    # the data as a float64 array; its number of axes decides 1D or N-D
    hint = " (interpolate the real and the imaginary part separately)"
    values = np.ascontiguousarray(_real_array(values, "values", hint))
    n_dims = values.ndim
    if n_dims == 0:
        raise ValueError("values must have at least one axis")
    # a tuple holding a single knot array is accepted for 1D data too
    if n_dims == 1 and isinstance(knots, tuple) and len(knots) == 1:
        knots = knots[0]

    kernel = _default_kernel(n_dims) if kernel == "auto" else kernel
    if not isinstance(kernel, str):
        raise ValueError("one kernel name for all axes is supported (a kernel per axis: not yet)")
    bcs = _per_axis_bcs(bc, n_dims)
    periods = _per_axis_periods(period, bcs, extrap)
    orders = _per_axis_orders(derivative, n_dims)
    _check_extrapolation(extrap, orders)

    # one contiguous float64 knot array per axis
    if n_dims == 1:
        knots = (knots,)
    elif not isinstance(knots, (tuple, list)) or len(knots) != n_dims:
        raise ValueError(f"{n_dims}-dimensional data need a tuple of {n_dims} knot arrays")
    axes = [_knots_and_precision(k) for k in knots]

    core = _build_core(axes, values, kernel, bcs, orders, periods)
    if extrap == "natural":
        # the extended data become data themselves, on a grid that is wider by the ghost values,
        # with straight lines beyond its ends
        extended = core.coefficients
        axes = [_extended_axis(first, h, n, n_extended)
                for (first, _, h, _), n, n_extended in zip(core.grid, values.shape,
                                                           extended.shape)]
        linear = [("linear", "linear")] * n_dims
        core = _build_core(axes, extended, kernel, linear, orders, [None] * n_dims)
    return Interpolation(core, n_dims, extrap)


def _build_core(axes, values, kernel, bcs, orders, periods):
    # the compiled interpolant; `axes` holds the knots of every axis and their precision
    if values.ndim == 1:
        # the 1D core, with its own specialized evaluator
        (x, precision), = axes
        (bc_left, bc_right), = bcs
        return Interpolant1D(x, values, kernel, bc_left, bc_right, orders[0], precision,
                             periods[0])
    knots = [x for x, _ in axes]
    precisions = [precision for _, precision in axes]
    return InterpolantND(knots, values, kernel, bcs, orders, precisions, periods)


def _extended_axis(first, h, n, n_extended):
    # the knots of an axis with n knots, continued to n_extended knots, the same number on each
    # side, and their precision
    ghosts = (n_extended - n) // 2
    return first + h * np.arange(-ghosts, n + ghosts), float(np.finfo(np.float64).eps)


def _real_array(data, name, hint=""):
    # the data as a float64 array; complex data are refused, since converting them would drop the
    # imaginary part
    data = np.asarray(data)
    if np.iscomplexobj(data):
        raise TypeError(f"{name} must be real, got complex numbers{hint}")
    return data.astype(np.float64, copy=False)


def _knots_and_precision(knots):
    # the knots of one axis as a contiguous float64 array, and the relative rounding of the type
    # they were given in: knots in single precision are uniform only up to that rounding
    knots = np.asarray(knots)
    precision = np.finfo(np.float64).eps
    if np.issubdtype(knots.dtype, np.floating):
        precision = max(precision, np.finfo(knots.dtype).eps)
    return np.ascontiguousarray(_real_array(knots, "knots")), float(precision)


def _default_kernel(n_dims):
    # the Julia package's default by dimension: narrower kernels in higher dimensions
    if n_dims <= 2:
        return "b7"
    if n_dims == 3:
        return "b5"
    if n_dims <= 5:
        return "a4"
    return "a3"


def _per_axis_bcs(bc, n_dims):
    # one name for every boundary
    if isinstance(bc, str):
        return [(bc, bc)] * n_dims
    bc = tuple(bc)
    # one (left, right) pair of names for every axis
    if len(bc) == 2 and all(isinstance(b, str) for b in bc):
        return [bc] * n_dims
    # one (left, right) pair per axis
    if len(bc) == n_dims and all(len(pair) == 2 for pair in bc):
        return [tuple(pair) for pair in bc]
    raise ValueError(f"bc must be a name, a (left, right) pair, or {n_dims} such pairs")


def _check_extrapolation(extrap, orders):
    # a known rule, and one that integrals allow
    if extrap not in RULES:
        names = ", ".join(f'"{name}"' for name in RULES)
        raise ValueError(f"unknown extrapolation {extrap!r} (expected one of {names})")
    if any(order < 0 for order in orders):
        if extrap == "periodic":
            raise ValueError('integrals are not supported with extrap="periodic": an integral '
                             'does not repeat. Inside the grid it can use bc="periodic"')
        if extrap == "natural":
            raise ValueError('integrals are not supported with extrap="natural": it extends the '
                             'grid, and the integral would start at the end of the extended grid '
                             'instead of at the first knot. Use extrap="line"')


def _per_axis_periods(period, bcs, extrap):
    # one period or None for every axis, or one per axis
    n_dims = len(bcs)
    if period is None or np.ndim(period) == 0:
        periods = [period] * n_dims
    else:
        periods = list(period)
        if len(periods) != n_dims:
            raise ValueError(f"period must be one length, or {n_dims} (one per axis, or None)")
    # a period needs something periodic to read it: the boundary or the extrapolation
    for axis, (length, pair) in enumerate(zip(periods, bcs)):
        if length is not None and "periodic" not in pair and extrap != "periodic":
            raise ValueError(f"a period is given for axis {axis}, which is not periodic: set "
                             'bc="periodic" there, or extrap="periodic"')
    return [None if length is None else float(length) for length in periods]


def _per_axis_orders(derivative, n_dims):
    # one order for every axis
    if isinstance(derivative, (int, np.integer)):
        return [int(derivative)] * n_dims
    # one order per axis
    orders = [int(d) for d in derivative]
    if len(orders) != n_dims:
        raise ValueError(f"derivative must be one order, or {n_dims} orders (one per axis)")
    return orders