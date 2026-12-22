import numpy as np
import pytest

from convinterp import convolution_interpolation

# Every kernel, and every rule that returns a value outside the grid
KERNELS = ["a0", "a1", "a3", "a4", "a5", "a7", "b5", "b7", "b9", "b11", "b13"]
RULES = ["flat", "line", "natural", "periodic"]
X = np.linspace(0.5, 2.0, 41)                 # a uniform grid that does not start at zero
Y = np.linspace(-1.0, 1.0, 31)                # a second axis
DATA = np.sin(X)[:, None] * np.exp(Y)[None, :]


def test_nothing_changes_inside_the_grid():
    # inside, "flat", "line" and "periodic" return exactly the values without extrapolation, and
    # "natural" the same up to rounding, since it evaluates on a wider grid
    points = np.linspace(X[0], X[-1], 101)
    py = np.linspace(Y[0], Y[-1], 101)
    for kernel in KERNELS:
        inside = convolution_interpolation(X, np.sin(X), kernel=kernel)(points)
        inside2 = convolution_interpolation((X, Y), DATA, kernel=kernel)(points, py)
        for rule in ["flat", "line", "periodic"]:
            itp = convolution_interpolation(X, np.sin(X), kernel=kernel, extrap=rule)
            np.testing.assert_array_equal(itp(points), inside)
            itp2 = convolution_interpolation((X, Y), DATA, kernel=kernel, extrap=rule)
            np.testing.assert_array_equal(itp2(points, py), inside2)
        if kernel != "a0":
            # ("a0" jumps halfway between two knots, where rounding decides the side)
            itp = convolution_interpolation(X, np.sin(X), kernel=kernel, extrap="natural")
            np.testing.assert_allclose(itp(points), inside, rtol=0, atol=1e-12)


def test_flat():
    # the value at the nearest point of the grid, in 1D and in every direction of 2D
    itp = convolution_interpolation(X, np.sin(X), extrap="flat")
    np.testing.assert_array_equal(itp([-10.0, 0.4, 2.1, np.inf]),
                                  itp([X[0], X[0], X[-1], X[-1]]))
    itp2 = convolution_interpolation((X, Y), DATA, extrap="flat")
    assert itp2(5.0, 0.3) == itp2(X[-1], 0.3)
    assert itp2(5.0, -3.0) == itp2(X[-1], Y[0])


def test_line_on_straight_data():
    # straight-line data are continued exactly, up to rounding, far from the grid too (not by "a0",
    # which is flat next to a knot); the polynomial ghost values of "natural" amplify the rounding
    outside = np.array([-20.0, 0.49, 2.01, 30.0])
    plane = 1.0 + 2.0 * X[:, None] - 3.0 * Y[None, :]
    for kernel in KERNELS[1:]:
        for rule, tolerance in [("line", 1e-8), ("natural", 1e-6)]:
            itp = convolution_interpolation(X, 2.0 * X + 1.0, kernel=kernel, extrap=rule)
            np.testing.assert_allclose(itp(outside), 2.0 * outside + 1.0, rtol=0, atol=tolerance)
            itp2 = convolution_interpolation((X, Y), plane, kernel=kernel, extrap=rule)
            # outside along both axes, and along one of them
            np.testing.assert_allclose(itp2(outside, 7.0), 2.0 * outside - 20.0, rtol=0,
                                       atol=tolerance)
            np.testing.assert_allclose(itp2(outside, 0.1), 2.0 * outside + 0.7, rtol=0,
                                       atol=tolerance)


def test_line_has_the_slope_at_the_end():
    # the tangent of the data at the end of the grid
    itp = convolution_interpolation(X, np.sin(X), extrap="line")
    assert itp(2.5) == pytest.approx(np.sin(2.0) + 0.5 * np.cos(2.0), abs=1e-3)
    assert itp(0.0) == pytest.approx(np.sin(0.5) - 0.5 * np.cos(0.5), abs=1e-3)


def test_rules_do_not_depend_on_the_units():
    # scaling the knots by powers of two changes only exponents, so the values are identical
    px, py = np.array([0.1, 1.0, 2.4, 9.0]), np.array([0.3, -1.2, 1.7, 0.0])
    s, t = 2.0**-60, 2.0**20
    for rule in RULES:
        itp = convolution_interpolation((X, Y), DATA, extrap=rule)
        scaled = convolution_interpolation((s * X, t * Y), DATA, extrap=rule)
        np.testing.assert_array_equal(scaled(s * px, t * py), itp(px, py))


def test_natural_continues_the_curve():
    # for one ghost layer outside the grid "natural" follows the function, "line" does not
    itp = convolution_interpolation(X, np.sin(X), extrap="natural")
    line = convolution_interpolation(X, np.sin(X), extrap="line")
    point = X[-1] + 3.0 * (X[1] - X[0])
    assert abs(itp(point) - np.sin(point)) < 1e-6 < abs(line(point) - np.sin(point))


def test_periodic():
    # periodic data with their width as the period, and with a shorter one, far from the grid
    points = np.linspace(-40.0, 40.0, 2001)
    for periods, period in [(1.0, None), (2.5, 2.0 * np.pi)]:
        x = np.linspace(0.0, periods * 2.0 * np.pi, 501)
        itp = convolution_interpolation(x, np.sin(x + 0.3), bc="periodic", extrap="periodic",
                                        period=period)
        np.testing.assert_allclose(itp(points), np.sin(points + 0.3), rtol=0, atol=1e-10)
    # a different period on each axis of 2D data
    x, y = np.linspace(0.0, 2.0 * np.pi, 101), np.linspace(0.0, 2.0 * np.pi, 201)
    data = np.sin(x + 0.3)[:, None] * np.cos(2.0 * y)[None, :]
    itp = convolution_interpolation((x, y), data, bc="periodic", extrap="periodic",
                                    period=(None, np.pi))
    np.testing.assert_allclose(itp(points, 0.7 * points),
                               np.sin(points + 0.3) * np.cos(1.4 * points), rtol=0, atol=1e-7)


def test_period_without_periodic_boundaries():
    # extrap="periodic" alone reads the period too: a point outside takes the value of the point a
    # whole number of periods away
    x = np.linspace(0.0, 4.0, 81)
    itp = convolution_interpolation(x, np.sin(np.pi * x), extrap="periodic", period=2.0)
    assert itp(4.3) == pytest.approx(itp(2.3), abs=1e-12)
    assert itp(-0.3) == pytest.approx(itp(1.7), abs=1e-12)
    assert itp(-6.3) == pytest.approx(itp(1.7), abs=1e-12)


def test_derivatives_and_integrals():
    # the rule applies to what the interpolant returns: "flat" holds the derivative, and an
    # integral starts at zero at the first knot and continues with the last value of the data
    slope = convolution_interpolation(X, np.sin(X), derivative=1, extrap="flat")
    assert slope(9.0) == pytest.approx(np.cos(2.0), abs=1e-6)
    integral = convolution_interpolation(X, np.cos(X), derivative=-1, extrap="line")
    assert integral(0.5) == pytest.approx(0.0, abs=1e-14)
    whole = np.sin(2.0) - np.sin(0.5)
    assert integral(2.3) == pytest.approx(whole + 0.3 * np.cos(2.0), abs=1e-3)


def test_shapes_and_special_values():
    # numbers, broadcasting, no points at all, and NaN and infinity without warnings
    for rule in RULES:
        itp = convolution_interpolation((X, Y), DATA, extrap=rule)
        assert isinstance(itp(3.0, 0.1), float)
        assert itp(np.zeros((4, 1)), np.zeros(3)).shape == (4, 3)
        assert itp(np.zeros(0), np.zeros(0)).shape == (0,)
        assert np.isnan(itp(np.nan, 0.1))
        if rule != "flat":
            assert np.isnan(itp(np.inf, 0.1))


def test_refused():
    # the default outside the grid, an unknown rule, and integrals that have no meaning outside
    with pytest.raises(ValueError, match="outside the data range"):
        convolution_interpolation(X, np.sin(X))(2.5)
    with pytest.raises(ValueError, match="unknown extrapolation 'cubic'"):
        convolution_interpolation(X, np.sin(X), extrap="cubic")
    with pytest.raises(ValueError, match="does not repeat"):
        convolution_interpolation(X, np.sin(X), derivative=-1, extrap="periodic")
    with pytest.raises(ValueError, match="first knot"):
        convolution_interpolation((X, Y), DATA, derivative=(0, -1), extrap="natural")


@pytest.fixture(scope="module")
def julia_extrapolation():
    # Skipped automatically when juliacall isn't installed
    pytest.importorskip("juliacall")
    from juliacall import Main as jl
    jl.seval("import ConvolutionInterpolations")
    # The Julia package's interpolant with an extrapolation rule, in 1D and in 2D
    one = jl.seval("""
        (x, y, kernel, rule, d, px) -> begin
            itp = ConvolutionInterpolations.convolution_interpolation(
                collect(x), collect(y); kernel=Symbol(kernel), extrap=Symbol(rule),
                derivative=d)
            [itp(p) for p in px]
        end""")
    two = jl.seval("""
        (x, y, z, kernel, rule, px, py) -> begin
            itp = ConvolutionInterpolations.convolution_interpolation(
                (collect(x), collect(y)), collect(z); kernel=Symbol(kernel),
                extrap=Symbol(rule))
            [itp(p, q) for (p, q) in zip(px, py)]
        end""")
    return one, two


def test_matches_julia(julia_extrapolation):
    # every rule and kernel, at points inside the grid and up to one width outside it
    one, two = julia_extrapolation
    rng = np.random.default_rng(8)
    px, py = rng.uniform(-1.0, 3.5, 200), rng.uniform(-3.0, 3.0, 200)
    y = np.sin(3.0 * X)
    for rule in RULES:
        for kernel in KERNELS:
            itp = convolution_interpolation(X, y, kernel=kernel, extrap=rule)
            np.testing.assert_allclose(itp(px), np.asarray(one(X, y, kernel, rule, 0, px)),
                                       rtol=0, atol=1e-9, err_msg=f"1D, {rule}, {kernel}")
            itp = convolution_interpolation((X, Y), DATA, kernel=kernel, extrap=rule)
            np.testing.assert_allclose(itp(px, py),
                                       np.asarray(two(X, Y, DATA, kernel, rule, px, py)),
                                       rtol=0, atol=1e-9, err_msg=f"2D, {rule}, {kernel}")
        # a derivative, and an integral with the rules that allow one
        for d in [1, -1] if rule in ("flat", "line") else [1]:
            itp = convolution_interpolation(X, y, kernel="b5", extrap=rule, derivative=d)
            np.testing.assert_allclose(itp(px), np.asarray(one(X, y, "b5", rule, d, px)),
                                       rtol=0, atol=1e-7, err_msg=f"1D, {rule}, order {d}")
