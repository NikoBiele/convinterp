# convinterp

High-order convolution interpolation on uniform grids in any number of dimensions, with
derivatives and integrals, for Python. The core is written in Rust; the kernels are exact
polynomials.

convinterp is a port of the Julia package
[ConvolutionInterpolations.jl](https://github.com/NikoBiele/ConvolutionInterpolations.jl), by the
same author, and is tested against it.

**Documentation: [convinterp.org](https://convinterp.org)**, with a page for each capability and
accuracy and speed comparisons with SciPy.

**Status: alpha.** Interpolation, derivatives and integrals on uniform grids work in any
dimension. The [feature matrix](https://convinterp.org/features.html) compares the port with the
Julia package.

## Installation

```
pip install convinterp
```

## Example

```python
import numpy as np
from convinterp import convolution_interpolation

# 1D: data on a uniform grid
x = np.linspace(0.0, 2 * np.pi, 50)                     # 50 uniformly spaced knots
itp = convolution_interpolation(x, np.sin(x))           # the interpolant of sin(x)
print(itp(1.0))                                         # ≈ sin(1) = 0.841471

# derivatives: one order for the whole interpolant
d_itp = convolution_interpolation(x, np.sin(x), derivative=1)
print(d_itp(1.0))                                       # ≈ cos(1) = 0.540302

# integrals: a negative order, zero at the first knot x[0] = 0
i_itp = convolution_interpolation(x, np.sin(x), derivative=-1)
print(i_itp(1.0))                                       # ≈ 1 − cos(1) = 0.459698

# 2D: one knot array per axis, and data whose axis d runs along knots[d]
y = np.linspace(0.0, 1.0, 30)                           # knots of the second axis
data = np.sin(x)[:, None] * np.exp(y)[None, :]          # sin(x)·exp(y) on the 50 × 30 grid
itp2 = convolution_interpolation((x, y), data)          # the 2D interpolant
print(itp2(1.0, 0.5))                                   # ≈ sin(1)·exp(0.5) = 1.387351

# a mixed derivative, with an order per axis: ∂²/∂x∂y
dxy = convolution_interpolation((x, y), data, derivative=(1, 1))
print(dxy(1.0, 0.5))                                    # ≈ cos(1)·exp(0.5) = 0.890808

# arrays of points broadcast like NumPy arrays: here a 3 × 4 table of values
xs = np.array([[0.5], [1.0], [1.5]])                    # a column of x coordinates
ys = np.array([[0.1, 0.2, 0.3, 0.4]])                   # a row of y coordinates
print(itp2(xs, ys).shape)                               # (3, 4)
```

## Kernels

`kernel="auto"` (the default) chooses by the number of dimensions: `"b7"` in 1D and 2D, `"b5"` in
3D, and narrower kernels beyond. You can choose any of:

| kernel | order of accuracy | highest derivative | highest integral |
|---|---|---|---|
| `"a0"` (nearest neighbour) | 1 | none | 2 |
| `"a1"` (linear) | 2 | none | 2 |
| `"a3"`, `"a5"`, `"a7"` | 3 | 1 | 4 |
| `"a4"` | 4 | 1 | 4 |
| `"b5"` | 6 | 3 | 6 |
| `"b7"`, `"b9"`, `"b11"`, `"b13"` | 7 | 5 | 8 |

## Boundary conditions

The data are extended beyond each boundary by extrapolation: `bc="detect"` (the default) uses
polynomial extrapolation where the data near the boundary allow it and linear otherwise. For smooth
data this keeps the kernel's order of accuracy up to the ends, though the error there can be larger
than in the interior. You can also choose `"poly"`, `"linear"` or `"quadratic"`, separately for each
side and each axis.

For periodic data, `bc="periodic"` keeps the kernel's full accuracy up to the ends. The data then
cover one period, with the first value repeated as the last. If they cover more than one period,
give its length as `period`.

## Outside the grid

By default a point outside the grid is an error. `extrap` chooses another rule:

| `extrap` | outside the grid |
|---|---|
| `"throw"` | a `ValueError` (the default) |
| `"flat"` | the value at the nearest point of the grid |
| `"line"` | a straight line, with the slope at the end of the grid |
| `"natural"` | the polynomial extension of the data for a few cells, then a straight line |
| `"periodic"` | the data repeat; combine it with `bc="periodic"` for a smooth result |

Integrals work with `"throw"`, `"flat"` and `"line"`.

## Citing

If you use convinterp in your work, please cite it:
[doi.org/10.5281/zenodo.22972816](https://doi.org/10.5281/zenodo.22972816) (always the latest
version). A BibTeX entry is on the [About page](https://convinterp.org/about.html).

## Declaration of AI Assistance

The Rust core and much of the Python code of convinterp were written with substantial assistance
from Claude (Anthropic). The mathematical methods, the kernels and the reference implementation
come from the author's Julia package
[ConvolutionInterpolations.jl](https://github.com/NikoBiele/ConvolutionInterpolations.jl), and the
port is validated against it: the test suite compares convinterp with the Julia package across
kernels, boundary conditions, derivative and integral orders and dimensions, with the boundary
coefficients agreeing bit for bit. The author has reviewed and is responsible for all code.

## License

MIT