import numpy as np
import pytest

from convinterp._core import extended_coefficients   # internal function, tested directly

# Kernels with ghost values, and every boundary condition
GHOST_KERNELS = ["a3", "a4", "a5", "a7", "b5", "b7", "b9", "b11", "b13"]
BOUNDARIES = ["poly", "linear", "quadratic", "detect"]


def test_no_ghosts_for_a0_a1():
    # :a0 and :a1 use the data values unchanged
    values = np.array([1.0, 3.0, 2.0, 5.0])
    for kernel in ["a0", "a1"]:
        np.testing.assert_array_equal(extended_coefficients(values, kernel, "detect", "detect"), values)


def test_poly_reproduces_polynomials():
    # :poly extrapolates polynomials of the kernel's degree exactly: cubic data for :a3,
    # which has one ghost value per side (eqs − 1 with eqs = 2)
    x = np.arange(-1.0, 11.0)                     # one ghost position per side, and the data
    cubic = 0.5 * x**3 - x**2 + 2.0 * x - 1.0
    c = extended_coefficients(cubic[1:-1], "a3", "poly", "poly")
    np.testing.assert_allclose(c, cubic, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("kernel, narrow, wide", [
    ("a3", 4, 4), ("a4", 4, 6), ("a5", 4, 4), ("a7", 4, 4), ("b5", 6, 8),
    ("b7", 8, 8), ("b9", 8, 9), ("b11", 8, 9), ("b13", 8, 9),
])
def test_poly_and_detect_widths(kernel, narrow, wide):
    # The ghost values of "poly" read `narrow` data values and those of "detect" read `wide`, so
    # they are exact for polynomials up to degree narrow − 1 and wide − 1, and not for the next one.
    # The coordinate has its zero at the first data value and is scaled to stay near one.
    n = 12
    data = np.arange(n) / n
    n_ghost = (len(extended_coefficients(data, kernel, "poly", "poly")) - n) // 2
    t = np.arange(-n_ghost, n + n_ghost) / n                        # the positions with the ghosts
    for bc, width in [("poly", narrow), ("detect", wide)]:
        exact = extended_coefficients(data**(width - 1), kernel, bc, bc) - t**(width - 1)
        assert np.max(np.abs(exact)) < 1e-9, f"{bc}, degree {width - 1}"
        not_exact = extended_coefficients(data**width, kernel, bc, bc) - t**width
        assert np.max(np.abs(not_exact)) > 1e-9, f"{bc}, degree {width}"


def test_detect_with_too_few_values_for_the_wide_matrix():
    # "b5" reads 6 or 8 values, and its test 7: with 7 values "detect" uses the matrix of "poly",
    # and with 6 the test cannot be made, so it is linear
    x = np.linspace(0.0, 1.0, 7)
    np.testing.assert_array_equal(
        extended_coefficients(np.sin(x), "b5", "detect", "detect"),
        extended_coefficients(np.sin(x), "b5", "poly", "poly"))
    np.testing.assert_array_equal(
        extended_coefficients(np.sin(x[:6]), "b5", "detect", "detect"),
        extended_coefficients(np.sin(x[:6]), "b5", "linear", "linear"))


@pytest.fixture(scope="module")
def julia_coefficients():
    # Skipped automatically when juliacall isn't installed
    pytest.importorskip("juliacall")
    from juliacall import Main as jl
    jl.seval("import ConvolutionInterpolations")
    # The package's own 1D construction (grid spacing 1; it doesn't affect the ghost values)
    return jl.seval(
        "(values, kernel, bl, br) -> ConvolutionInterpolations.create_convolutional_coefs("
        "collect(values), (1.0,), "
        "(ConvolutionInterpolations.get_equations_for_degree(Symbol(kernel)),), "
        "((Symbol(bl), Symbol(br)),), (Symbol(kernel),), Val(false))"
    )


def test_matches_julia_on_short_data(julia_coefficients):
    # Few data values, where "detect" goes from linear over the narrow to the wide matrix
    for n in range(3, 13):
        values = np.sin(np.linspace(0.0, 1.0, n))
        for kernel in GHOST_KERNELS:
            for bc in BOUNDARIES:
                expected = np.asarray(julia_coefficients(values, kernel, bc, bc))
                np.testing.assert_array_equal(
                    extended_coefficients(values, kernel, bc, bc), expected,
                    err_msg=f"{n} values, kernel {kernel}, boundary {bc}",
                )


def test_matches_julia(julia_coefficients):
    # Smooth data (where :detect accepts :poly) and rough data (where it falls back to :linear).
    # Both sides compute every ghost value with the same compensated sum, in the same order,
    # so they agree bit for bit.
    x = np.linspace(0.0, 3.0, 40)
    datasets = [np.sin(x) + 0.3 * x, np.where(x < 0.1, 5.0, 0.0) + np.cos(7.0 * x)]
    for values in datasets:
        for kernel in GHOST_KERNELS:
            for left in BOUNDARIES:
                for right in BOUNDARIES:
                    expected = np.asarray(julia_coefficients(values, kernel, left, right))
                    np.testing.assert_array_equal(
                        extended_coefficients(values, kernel, left, right), expected,
                        err_msg=f"kernel {kernel}, boundaries {left}/{right}",
                    )