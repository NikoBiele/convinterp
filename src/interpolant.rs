//! A 1D convolution interpolant on a uniform grid, as in ConvolutionInterpolations.jl
//! (the eager 1D evaluator), for values, derivatives and integrals of any order.

use numpy::ndarray::ArrayView1;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use wide::f64x4;

use crate::coefficients::{self, Boundary};
use crate::grid::UniformGrid;
use crate::integral::IntegralAxis;
use crate::kernels::{self, ColumnTable};

/// A 1D interpolant. `#[pyclass]` makes it a Python class; its fields stay private to Rust.
#[pyclass]
pub struct Interpolant1D {
    /// The data values extended by eqs − 1 ghost values beyond each boundary
    coefs: Vec<f64>,
    /// The grid of the data; points outside it are rejected
    grid: UniformGrid,
    /// Position of the first extended knot
    x0: f64,
    /// Stencil half-width of the kernel
    eqs: usize,
    /// Nearest neighbour (:a0), which needs no weight tables
    nearest: bool,
    /// Number of stencil columns K of the kernel (2·eqs)
    columns: usize,
    /// Values and derivatives: the column table of the requested order, as 4-wide vectors padded
    /// with zero columns to a multiple of four, each row B = ⌈K/4⌉ consecutive vectors (empty
    /// for :a0 and for integrals, whose tables live in `integral`)
    padded_rows: Vec<f64x4>,
    /// Factor applied to every result: (−1/h)^derivative for values and derivatives (exactly 1 for
    /// values), h^m for integrals of order m
    scale: f64,
    /// Integrals only: the tables and anchoring data of the integral axis (None otherwise)
    integral: Option<IntegralAxis>,
    /// Integrals only: the left tail, one row of m values per extended coefficient l, holding the
    /// coefficients of t^0 … t^(m−1) of the contribution of all coefficients up to l, for a point
    /// in the cell whose stencil starts just right of l
    tails: Vec<f64>,
}

#[pymethods]
impl Interpolant1D {
    /// Construct from uniform knots `x`, data `values`, a kernel name, the two boundary conditions
    /// and the derivative order: 0 for values, positive for derivatives, −m for the m-fold integral
    /// (anchored at zero, with all lower integrals, at the first knot). `precision` is the relative
    /// rounding of the type the knots were given in, double precision if left out. `period` is the
    /// length after which periodic data repeat, the width of the data if left out. `#[new]` makes
    /// this the Python constructor.
    #[new]
    #[pyo3(signature = (
        x, values, kernel, bc_left, bc_right, derivative, precision=f64::EPSILON, period=None
    ))]
    fn new(
        x: PyReadonlyArray1<'_, f64>,
        values: PyReadonlyArray1<'_, f64>,
        kernel: &str,
        bc_left: &str,
        bc_right: &str,
        derivative: i32,
        precision: f64,
        period: Option<f64>,
    ) -> PyResult<Self> {
        let x = x.as_slice()?;
        let values = values.as_slice()?;
        if values.len() != x.len() {
            return Err(PyValueError::new_err(format!(
                "{} knots for {} values",
                x.len(),
                values.len()
            )));
        }
        // The grid, after checking that the knots are finite, increasing and uniform, and that the
        // period fits them
        let grid = UniformGrid::new(x, precision, period).map_err(|e| PyValueError::new_err(e))?;
        let h = grid.h;

        // The order must be one the kernel provides: derivatives up to max_order, integrals up
        // to max_integral
        let max_order = kernels::max_derivative(kernel)
            .ok_or_else(|| PyValueError::new_err(format!("unknown kernel {kernel:?}")))?;
        let max_integral = kernels::max_integral(kernel)
            .ok_or_else(|| PyValueError::new_err(format!("unknown kernel {kernel:?}")))?;
        if derivative > max_order {
            return Err(PyValueError::new_err(format!(
                "kernel {kernel:?} supports derivatives up to order {max_order}, got {derivative}"
            )));
        }
        if -derivative > max_integral {
            return Err(PyValueError::new_err(format!(
                "kernel {kernel:?} supports integrals up to order {max_integral} \
                 (derivative = -{max_integral}), got derivative = {derivative}"
            )));
        }
        // the integral order m, or 0 for values and derivatives
        let integral_order = if derivative < 0 { (-derivative) as usize } else { 0 };

        // The kernel: nearest neighbour, or the column table of the requested order (its column
        // count K for every order; its padded rows only for values and derivatives)
        let (nearest, columns, padded_rows) = if kernel == "a0" {
            (true, 2, Vec::new())
        } else {
            let table = kernels::column_table(kernel, derivative).ok_or_else(|| {
                PyValueError::new_err(format!("no table for kernel {kernel:?}, order {derivative}"))
            })?;
            let padded_rows = if integral_order > 0 { Vec::new() } else { pad_rows(table) };
            (false, table.columns, padded_rows)
        };

        // The extended coefficients
        let (left, right) = Boundary::parse_pair(bc_left, bc_right, grid.period)
            .map_err(|e| PyValueError::new_err(e))?;
        let coefs = coefficients::extended_coefficients(values, kernel, left, right)
            .map_err(|e| PyValueError::new_err(e))?;
        let eqs = coefficients::stencil_half_width(kernel).map_err(|e| PyValueError::new_err(e))?;

        // Integrals: the integral axis, and the left tail built once along it (one value per
        // coefficient, a stride of 1); nothing for values and derivatives
        let (integral, tails) = if integral_order > 0 {
            let axis = IntegralAxis::new(kernel, integral_order).map_err(|e| PyValueError::new_err(e))?;
            let tails = axis.extend_tails(&coefs, 1, coefs.len(), 1);
            (Some(axis), tails)
        } else {
            (None, Vec::new())
        };

        Ok(Interpolant1D {
            coefs,
            grid,
            x0: grid.first - (eqs - 1) as f64 * h,
            eqs,
            nearest,
            columns,
            padded_rows,
            // integrals: ∫ dx = h·∫ du, once per order; derivatives: d/dx = (1/h)·d/du, and the
            // columns are functions of tau = 1 − t, hence (−1/h)^d
            scale: if integral_order > 0 {
                h.powi(integral_order as i32)
            } else {
                (-1.0 / h).powi(derivative)
            },
            integral,
            tails,
        })
    }

    /// The grid, as a list with one (first knot, last knot, spacing, period) for its only axis.
    /// `#[getter]` makes this a Python property.
    #[getter]
    fn grid(&self) -> Vec<(f64, f64, f64, f64)> {
        vec![self.grid.summary()]
    }

    /// The data values extended by the ghost values beyond each boundary, as a new NumPy array
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, &self.coefs)
    }

    /// Evaluate at every point of the NumPy array `points`
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        points: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let points = points.as_array();
        // Choose the specialized evaluator once per call: one compiled copy per column count K,
        // with B = ⌈K/4⌉ vectors per table row
        let values = if self.integral.is_some() {
            // integrals of any order, every kernel (including :a0, with K = 2)
            match self.columns {
                2 => self.evaluate_integral::<2, 1>(points)?,
                4 => self.evaluate_integral::<4, 1>(points)?,
                6 => self.evaluate_integral::<6, 2>(points)?,
                8 => self.evaluate_integral::<8, 2>(points)?,
                10 => self.evaluate_integral::<10, 3>(points)?,
                12 => self.evaluate_integral::<12, 3>(points)?,
                14 => self.evaluate_integral::<14, 4>(points)?,
                16 => self.evaluate_integral::<16, 4>(points)?,
                18 => self.evaluate_integral::<18, 5>(points)?,
                20 => self.evaluate_integral::<20, 5>(points)?,
                k => {
                    return Err(PyValueError::new_err(format!(
                        "no evaluator for a kernel with {k} columns"
                    )))
                }
            }
        } else if self.nearest {
            self.evaluate_nearest(points)?
        } else {
            match self.columns {
                2 => self.evaluate_columns::<2, 1>(points)?,
                4 => self.evaluate_columns::<4, 1>(points)?,
                6 => self.evaluate_columns::<6, 2>(points)?,
                8 => self.evaluate_columns::<8, 2>(points)?,
                10 => self.evaluate_columns::<10, 3>(points)?,
                12 => self.evaluate_columns::<12, 3>(points)?,
                14 => self.evaluate_columns::<14, 4>(points)?,
                16 => self.evaluate_columns::<16, 4>(points)?,
                18 => self.evaluate_columns::<18, 5>(points)?,
                20 => self.evaluate_columns::<20, 5>(points)?,
                k => {
                    return Err(PyValueError::new_err(format!(
                        "no evaluator for a kernel with {k} columns"
                    )))
                }
            }
        };
        Ok(values.into_pyarray(py))
    }
}

// Methods only Rust can call: a separate `impl` block without #[pymethods]
impl Interpolant1D {
    /// Evaluate a kernel with K stencil columns, stored as B 4-wide vectors per table row, at
    /// every point. K and B are compile-time constants: one specialized copy per kernel size.
    fn evaluate_columns<const K: usize, const B: usize>(
        &self,
        points: ArrayView1<'_, f64>,
    ) -> PyResult<Vec<f64>> {
        // The padded table rows, as arrays of B vectors each
        let (rows, _) = self.padded_rows.as_chunks::<B>();
        let mut out: Vec<f64> = Vec::with_capacity(points.len());
        for &x in points.iter() {
            self.check_range(x)?;
            let (start, t) = self.locate(x);
            // the weights at tau = 1 − t, as B vectors of four
            let w = horner_weights::<B>(rows, 1.0 - t);
            // unpacked into 4·B plain numbers, of which the first K are the stencil's weights
            let lanes: [[f64; 4]; B] = w.map(|v| v.to_array());
            let weights = lanes.as_flattened();
            // the K coefficients of the stencil, as a fixed-size array (one bounds check)
            let c: &[f64; K] = self.coefs[start..start + K].try_into().unwrap();
            let mut sum = 0.0_f64;
            for k in 0..K {
                sum = c[k].mul_add(weights[k], sum);
            }
            // (−1/h)^d for derivatives; exactly 1 for values
            out.push(sum * self.scale);
        }
        Ok(out)
    }

    /// Evaluate the m-fold integral at every point, for a kernel with K stencil columns stored as
    /// B 4-wide vectors per table row, as Julia's generic integral evaluator does in 1D:
    ///   in the stencil       — the anchored weights of the integral axis
    ///   left of the stencil  — the precomputed tail, a polynomial in t
    ///   right of the stencil — exactly zero
    /// scaled by h^m.
    fn evaluate_integral<const K: usize, const B: usize>(
        &self,
        points: ArrayView1<'_, f64>,
    ) -> PyResult<Vec<f64>> {
        let Some(axis) = self.integral.as_ref() else {
            return Err(PyValueError::new_err("integral evaluator called without integral data"));
        };
        let m = axis.order;
        let mut out: Vec<f64> = Vec::with_capacity(points.len());
        for &x in points.iter() {
            self.check_range(x)?;
            let (start, t) = self.locate(x);
            // the anchored weights of the K stencil coefficients
            let weights = axis.weights::<K, B>(start, t);
            // the K coefficients of the stencil, as a fixed-size array (one bounds check)
            let c: &[f64; K] = self.coefs[start..start + K].try_into().unwrap();
            let mut sum = 0.0_f64;
            for k in 0..K {
                sum = c[k].mul_add(weights[k], sum);
            }
            // every coefficient left of the stencil: the tail of the coefficient just left of it,
            // a polynomial in t evaluated by Horner's scheme (none when the stencil starts at 0)
            if start >= 1 {
                let tail = &self.tails[(start - 1) * m..start * m];
                let mut acc = 0.0_f64;
                for k in (0..m).rev() {
                    acc = acc.mul_add(t, tail[k]);
                }
                sum += acc;
            }
            // h^m
            out.push(sum * self.scale);
        }
        Ok(out)
    }

    /// Evaluate the nearest-neighbour kernel (:a0) at every point
    fn evaluate_nearest(&self, points: ArrayView1<'_, f64>) -> PyResult<Vec<f64>> {
        let mut out: Vec<f64> = Vec::with_capacity(points.len());
        for &x in points.iter() {
            self.check_range(x)?;
            let (start, t) = self.locate(x);
            // the left coefficient for t < ½, the right one otherwise (as in Julia)
            out.push(if t < 0.5 { self.coefs[start] } else { self.coefs[start + 1] });
        }
        Ok(out)
    }

    /// Reject points outside the data range, like Julia's default `Throw` extrapolation
    #[inline]
    fn check_range(&self, x: f64) -> PyResult<()> {
        if self.grid.is_outside(x) {
            return Err(PyValueError::new_err(format!(
                "point {x} lies outside the data range [{}, {}]",
                self.grid.first, self.grid.last
            )));
        }
        Ok(())
    }

    /// The first stencil coefficient of the cell containing x, and x's position t in that cell
    #[inline]
    fn locate(&self, x: f64) -> (usize, f64) {
        let n_coefs = self.coefs.len();
        // position in index units; cell i (0-based), clamped so the stencil stays inside
        let u = (x - self.x0) / self.grid.h;
        let lowest = (self.eqs - 1) as isize;
        let highest = (n_coefs - self.eqs - 1) as isize;
        let i = (u.floor() as isize).clamp(lowest, highest) as usize;
        (i + 1 - self.eqs, u - i as f64)
    }
}

/// The rows of a column table as 4-wide vectors, padded with zero columns to a multiple of four
pub(crate) fn pad_rows(table: &ColumnTable) -> Vec<f64x4> {
    pad_values(table.rows, table.columns)
}

/// Rows of `k` values each (highest power of tau first) as 4-wide vectors, padded with zero
/// columns to a multiple of four
pub(crate) fn pad_values(rows: &[f64], k: usize) -> Vec<f64x4> {
    let blocks = (k + 3) / 4;
    let mut padded = Vec::with_capacity(rows.len() / k * blocks);
    for row in rows.chunks_exact(k) {
        for b in 0..blocks {
            // four consecutive columns of this row; zero beyond the last column
            let lanes: [f64; 4] =
                std::array::from_fn(|l| row.get(4 * b + l).copied().unwrap_or(0.0));
            padded.push(f64x4::new(lanes));
        }
    }
    padded
}

/// The weights at tau as B vectors of four: Horner's scheme over the rows, where every step is
/// one explicit 4-wide fused multiply-add per vector, whatever the kernel size
#[inline]
pub(crate) fn horner_weights<const B: usize>(rows: &[[f64x4; B]], tau: f64) -> [f64x4; B] {
    let tau = f64x4::splat(tau);
    let mut w = [f64x4::splat(0.0); B];
    for row in rows {
        for b in 0..B {
            // w ← w·tau + row, four columns at once
            w[b] = w[b].mul_add(tau, row[b]);
        }
    }
    w
}