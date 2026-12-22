import numpy as np
import pytest

from convinterp import convolution_interpolation

# Every kernel
KERNELS = ["a0", "a1", "a3", "a4", "a5", "a7", "b5", "b7", "b9", "b11", "b13"]


def test_single_precision_knots():
    # knots rounded to single precision are uniform only up to that rounding: accepted, in 1D and
    # on one axis of 2D data, and as accurate as the rounding of the knots allows
    x = np.linspace(1.0, 3.0, 1001, dtype=np.float32)
    y = np.linspace(0.0, 1.0, 21)
    points = np.linspace(1.0, 3.0, 57)
    itp = convolution_interpolation(x, np.sin(x.astype(np.float64)))
    np.testing.assert_allclose(itp(points), np.sin(points), rtol=0, atol=1e-6)
    data = np.sin(x.astype(np.float64))[:, None] * np.exp(y)[None, :]
    itp2 = convolution_interpolation((x, y), data)
    np.testing.assert_allclose(itp2(points, 0.3), np.sin(points) * np.exp(0.3), rtol=0, atol=1e-6)


def test_nonuniform_knots_are_refused():
    # one knot moved by a thousandth of the spacing, in both precisions
    for dtype in [np.float32, np.float64]:
        x = np.linspace(0.0, 1.0, 21, dtype=dtype)
        x[7] += 5e-5
        with pytest.raises(ValueError, match="uniformly spaced"):
            convolution_interpolation(x, np.zeros(21))
        with pytest.raises(ValueError, match="axis 1: knots must be uniformly spaced"):
            convolution_interpolation((np.arange(5.0), x), np.zeros((5, 21)))


def test_spacing_below_the_precision_is_refused():
    # near 1e6 single precision cannot tell knots 0.1 apart from each other reliably
    x = (1e6 + 0.1 * np.arange(21)).astype(np.float32)
    with pytest.raises(ValueError, match="too close together"):
        convolution_interpolation(x, np.zeros(21))
    # double precision can
    itp = convolution_interpolation(1e6 + 0.1 * np.arange(21), np.arange(21.0))
    assert itp(1e6 + 1.0) == pytest.approx(10.0)


def test_points_outside_by_rounding():
    # one rounding outside either end counts as inside, for every kernel and for integrals
    x = np.linspace(0.1, 0.7, 25)
    below, above = np.nextafter(x[0], 0.0), np.nextafter(x[-1], 1.0)
    for kernel in KERNELS:
        for order in [0, -1]:
            itp = convolution_interpolation(x, np.cos(x), kernel=kernel, derivative=order)
            assert itp(below) == pytest.approx(itp(x[0]), abs=1e-12)
            assert itp(above) == pytest.approx(itp(x[-1]), abs=1e-12)
    # the same on an axis of 2D data
    itp = convolution_interpolation((x, x), np.cos(x)[:, None] * np.cos(x)[None, :])
    assert itp(below, above) == pytest.approx(itp(x[0], x[-1]), abs=1e-12)


def test_points_outside_single_precision_knots():
    # the first knot, 0.1 in single precision, is slightly larger than 0.1: both are accepted
    x = np.linspace(0.1, 0.7, 25, dtype=np.float32)
    assert float(x[0]) > 0.1
    itp = convolution_interpolation(x, np.cos(x.astype(np.float64)))
    assert itp(0.1) == pytest.approx(np.cos(0.1), abs=1e-6)


def test_points_outside_are_refused():
    # further out than rounding explains
    x = np.linspace(0.1, 0.7, 25)
    itp = convolution_interpolation(x, np.cos(x))
    itp2 = convolution_interpolation((x, x), np.zeros((25, 25)))
    for point in [0.1 - 1e-13, 0.7 + 1e-13]:
        with pytest.raises(ValueError, match="outside the data range"):
            itp(point)
        with pytest.raises(ValueError, match="on axis 1 lies outside the data range"):
            itp2(0.3, point)


def test_checks_do_not_depend_on_the_units():
    # scaling the knots by a power of two changes only exponents, so the values are identical
    x = np.linspace(0.1, 0.7, 25)
    itp = convolution_interpolation(x, np.cos(x))
    for scale in [2.0**-60, 2.0**-30, 2.0**40]:
        scaled = convolution_interpolation(scale * x, np.cos(x))
        for point in [0.1, 0.123, 0.5, np.nextafter(0.7, 1.0)]:
            assert scaled(scale * point) == itp(point)


def test_number_of_values():
    # as many values as knots, with both numbers in the message
    with pytest.raises(ValueError, match="4 knots for 3 values"):
        convolution_interpolation(np.arange(4.0), np.zeros(3))
