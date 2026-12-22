import numpy as np
import pytest

from convinterp import convolution_interpolation
from convinterp._core import extended_coefficients, extended_coefficients_nd   # internal functions

# Every kernel with ghost values
GHOST_KERNELS = ["a3", "a4", "a5", "a7", "b5", "b7", "b9", "b11", "b13"]


def bump(x):
    # a smooth function of period 2*pi, with a narrow peak at every multiple of 2*pi
    return 1.0 / (1.0 + 25.0 * np.sin(x / 2.0) ** 2)


def periodic_values(seed, n, period):
    # n values that repeat exactly after `period` positions: one period of unrelated numbers,
    # continued
    table = np.random.default_rng(seed).uniform(size=period)
    return table[np.arange(n) % period]


def test_ghost_values_are_copies_1d():
    # every coefficient, ghost or data, is the value of its place in the period: with the width of
    # the data as the period, with shorter periods, and with fewer values than ghost values
    for kernel in GHOST_KERNELS:
        for n, period in [(41, 40), (41, 16), (41, 7), (12, 3), (3, 2), (2, 1)]:
            values = periodic_values(n + period, n, period)
            c = extended_coefficients(values, kernel, "periodic", "periodic", period)
            ghosts = (len(c) - n) // 2
            np.testing.assert_array_equal(c, values[:period][(np.arange(len(c)) - ghosts) % period])


def test_ghost_values_are_copies_2d():
    # the same on the faces and in the corners of 2D data, with a different period on each axis
    table = np.random.default_rng(3).uniform(size=(10, 16))
    values = table[np.ix_(np.arange(11) % 10, np.arange(17) % 16)]
    c = extended_coefficients_nd(values, "b5", [("periodic", "periodic")] * 2)
    ghosts = (c.shape[0] - 11) // 2
    expected = table[np.ix_((np.arange(c.shape[0]) - ghosts) % 10,
                            (np.arange(c.shape[1]) - ghosts) % 16)]
    np.testing.assert_array_equal(c, expected)


def test_accuracy_up_to_the_ends():
    # one, two, and two and a half periods of data, all with the peak at the first knot
    for periods, n in [(1.0, 401), (2.0, 801), (2.5, 1001)]:
        x = np.linspace(0.0, periods * 2.0 * np.pi, n)
        period = None if periods == 1.0 else 2.0 * np.pi
        itp = convolution_interpolation(x, bump(x), kernel="b5", bc="periodic", period=period)
        points = np.linspace(x[0], x[-1], 4001)
        np.testing.assert_allclose(itp(points), bump(points), rtol=0, atol=1e-8)


def test_repeats_inside_the_data():
    # one period apart, on data that repeat exactly: values and derivatives are the same
    x = np.linspace(0.0, 2.0, 161)
    points = np.linspace(0.0, 1.0, 301)
    for derivative, tolerance in [(0, 1e-12), (1, 1e-9)]:
        itp = convolution_interpolation(x, periodic_values(4, 161, 80), bc="periodic", period=1.0,
                                        derivative=derivative)
        np.testing.assert_allclose(itp(points), itp(points + 1.0), rtol=0, atol=tolerance)


def test_periodic_axis_beside_another():
    # periodic along the first axis only, with a period shorter than the data
    x = np.linspace(0.0, 4.0 * np.pi, 401)
    y = np.linspace(-1.0, 1.0, 41)
    itp = convolution_interpolation((x, y), bump(x)[:, None] * np.exp(y)[None, :], kernel="b5",
                                    bc=[("periodic", "periodic"), ("poly", "poly")],
                                    period=(2.0 * np.pi, None))
    px, py = np.linspace(x[0], x[-1], 501), np.linspace(-1.0, 1.0, 501)
    np.testing.assert_allclose(itp(px, py), bump(px) * np.exp(py), rtol=0, atol=1e-6)


def test_integral_over_one_period():
    # the integral of the bump over one period is 2*pi/sqrt(26), the same in both periods
    x = np.linspace(0.0, 4.0 * np.pi, 801)
    integral = convolution_interpolation(x, bump(x), kernel="b5", bc="periodic",
                                         period=2.0 * np.pi, derivative=-1)
    first, both = integral(2.0 * np.pi), integral(4.0 * np.pi)
    assert first == pytest.approx(2.0 * np.pi / np.sqrt(26.0), abs=1e-8)
    assert both - first == pytest.approx(first, abs=1e-10)


def test_period_with_single_precision_knots():
    # knots rounded to single precision, and the exact period
    x = np.linspace(0.0, 4.0 * np.pi, 801, dtype=np.float32)
    itp = convolution_interpolation(x, bump(x.astype(np.float64)), bc="periodic",
                                    period=2.0 * np.pi)
    assert itp(0.01) == pytest.approx(bump(0.01), abs=1e-5)


def test_input_that_is_refused():
    x = np.linspace(0.0, 4.0 * np.pi, 801)
    y = bump(x)
    # periodic at one end only
    for bc in [("periodic", "poly"), ("linear", "periodic")]:
        with pytest.raises(ValueError, match="both ends"):
            convolution_interpolation(x, y, bc=bc)
    # a period that is not a positive length, longer than the data, or between two knots
    for period, message in [(0.0, "positive"), (-1.0, "positive"), (np.inf, "positive"),
                            (np.nan, "positive"), (6.0 * np.pi, "longer than the data"),
                            (1.0, "whole number"), (1e-9, "whole number")]:
        with pytest.raises(ValueError, match=message):
            convolution_interpolation(x, y, bc="periodic", period=period)
        # the message names the axis of N-D data
        with pytest.raises(ValueError, match=f"axis 1: .*{message}"):
            convolution_interpolation((np.arange(4.0), x), np.zeros((4, 801)),
                                      bc=[("linear", "linear"), ("periodic", "periodic")],
                                      period=(None, period))
    # a period without a periodic axis, and a wrong number of periods
    with pytest.raises(ValueError, match="axis 0, which is not periodic"):
        convolution_interpolation(x, y, period=2.0 * np.pi)
    with pytest.raises(ValueError, match="one per axis"):
        convolution_interpolation(x, y, bc="periodic", period=(2.0 * np.pi, 2.0 * np.pi))


@pytest.fixture(scope="module")
def julia_periodic():
    # Skipped automatically when juliacall isn't installed
    pytest.importorskip("juliacall")
    from juliacall import Main as jl
    jl.seval("import ConvolutionInterpolations")
    # The Julia package's periodic interpolant of 1D data, at the given points
    return jl.seval("""
        (x, y, kernel, period, d, points) -> begin
            itp = ConvolutionInterpolations.convolution_interpolation(
                collect(x), collect(y); kernel=Symbol(kernel), bc=:periodic, period=period,
                derivative=d)
            [itp(p) for p in points]
        end""")


def test_matches_julia(julia_periodic):
    # every kernel, with the width of the data and with a shorter period, for values, a first
    # derivative and an integral
    x = np.linspace(0.0, 2.0, 41)
    h = x[1] - x[0]
    points = np.sort(np.random.default_rng(5).uniform(0.0, 2.0, 200))
    for kernel in GHOST_KERNELS:
        for spacings, period in [(40, None), (16, 0.8)]:
            values = periodic_values(6, 41, spacings)
            for d in [-1, 0, 1]:
                itp = convolution_interpolation(x, values, kernel=kernel, bc="periodic",
                                                period=period, derivative=d)
                expected = np.asarray(julia_periodic(x, values, kernel, period, d, points))
                np.testing.assert_allclose(itp(points), expected, rtol=0,
                                           atol=1e-10 * max(1.0, 1.0 / h**d),
                                           err_msg=f"kernel {kernel}, period {period}, order {d}")
