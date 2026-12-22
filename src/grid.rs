//! The grid along one axis: the checks on its knots, and the range in which points are accepted.
//! Shared by the 1D and the N-D interpolant.

/// How many roundings of the largest knot are allowed for, as in the Julia package: in the
/// position of a knot, and in a point just outside the grid
const ROUNDINGS: f64 = 8.0;

/// A uniform grid along one axis
#[derive(Clone, Copy, Debug)]
pub struct UniformGrid {
    /// The first and the last knot
    pub first: f64,
    pub last: f64,
    /// The spacing of the knots, and the number of spacings from the first knot to the last
    pub h: f64,
    pub spacings: usize,
    /// Points up to this distance outside the grid count as inside: they are there by rounding
    margin: f64,
}

impl UniformGrid {
    /// The grid with the given knots, after checking that there are at least two, and that they
    /// are finite, increasing and uniformly spaced. `precision` is the relative rounding of the
    /// type the knots were given in (f64::EPSILON for double precision): knots that were rounded
    /// to single precision are uniform only up to that rounding. Returns an error message if a
    /// check fails.
    pub fn new(knots: &[f64], precision: f64) -> Result<UniformGrid, String> {
        let n = knots.len();
        if n < 2 {
            return Err("need at least 2 knots".to_string());
        }
        // every knot must be a finite number: a NaN would slip through the checks below, since
        // every comparison with NaN is false
        if knots.iter().any(|x| !x.is_finite()) {
            return Err("knots must be finite numbers (no NaN or infinity)".to_string());
        }

        // the spacing, from the full span
        let (first, last) = (knots[0], knots[n - 1]);
        let h = (last - first) / (n - 1) as f64;
        if !(h > 0.0) {
            return Err("knots must be increasing".to_string());
        }

        // the distance from its exact position that rounding explains for a knot; it follows the
        // largest knot, so the checks do not depend on the units of the grid
        let margin = ROUNDINGS * precision * first.abs().max(last.abs());
        let tolerance = 1e-8 * h + margin;
        // a knot may not be able to reach halfway to its neighbour by rounding
        if h <= 2.0 * tolerance {
            return Err(
                "knots are too close together for the precision they are given in".to_string(),
            );
        }
        for (k, &x) in knots.iter().enumerate() {
            if (x - (first + k as f64 * h)).abs() > tolerance {
                return Err("knots must be uniformly spaced".to_string());
            }
        }
        Ok(UniformGrid { first, last, h, spacings: n - 1, margin })
    }

    /// The period of the data as a number of grid spacings: `period` is its length in the units of
    /// the knots, or None for the width of the data. Returns an error message unless it is a
    /// whole number of spacings, to within rounding, and at most the width of the data.
    pub fn period_in_spacings(&self, period: Option<f64>) -> Result<usize, String> {
        let Some(period) = period else {
            return Ok(self.spacings);
        };
        if !(period.is_finite() && period > 0.0) {
            return Err(format!("the period must be a positive length, got {period}"));
        }
        // what rounding explains: of both end knots, and of the period itself, which is at most
        // twice the largest knot
        let tolerance = 1e-8 * self.h + 4.0 * self.margin;
        let width = self.last - self.first;
        if period > width + tolerance {
            return Err(format!(
                "the period {period} is longer than the data, which span {width}: the data must \
                 cover at least one period"
            ));
        }
        let count = (period / self.h).round();
        if count < 1.0 || (period - count * self.h).abs() > tolerance {
            return Err(format!(
                "the period {period} is not a whole number of grid spacings: the spacing is {}, \
                 so period / spacing = {}",
                self.h,
                period / self.h
            ));
        }
        Ok(count as usize)
    }

    /// Whether the point x lies outside the grid by more than rounding. False for NaN, so that a
    /// NaN coordinate gives a NaN value.
    #[inline]
    pub fn is_outside(&self, x: f64) -> bool {
        x < self.first - self.margin || x > self.last + self.margin
    }
}
