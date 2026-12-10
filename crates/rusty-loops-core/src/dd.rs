//! Compensated double-double (`Dd`, ~106-bit significand) arithmetic for
//! zero-cancellation Prony telescoping adjoints and 2D sums.

/// Unevaluated sum `hi + lo` with `|lo| <= 0.5 * ulp(hi)`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Dd {
    pub hi: f64,
    pub lo: f64,
}

impl Dd {
    pub const ZERO: Self = Self { hi: 0.0, lo: 0.0 };

    #[inline]
    pub const fn from_f64(x: f64) -> Self {
        Self { hi: x, lo: 0.0 }
    }

    #[inline]
    pub fn to_f64(self) -> f64 {
        self.hi + self.lo
    }

    /// Knuth's error-free `TwoSum`: returns `(s, e)` with `s + e == a + b` exactly.
    #[inline]
    pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let s = a + b;
        let bb = s - a;
        let e = (a - (s - bb)) + (b - bb);
        (s, e)
    }

    /// Error-free `QuickTwoSum` assuming `|a| >= |b|`.
    #[inline]
    pub fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
        let s = a + b;
        let e = b - (s - a);
        (s, e)
    }

    #[inline]
    pub fn add_f64(self, b: f64) -> Self {
        let (s1, s2) = Self::two_sum(self.hi, b);
        let (hi, lo) = Self::quick_two_sum(s1, s2 + self.lo);
        Self { hi, lo }
    }

    #[inline]
    pub fn sub_f64(self, b: f64) -> Self {
        self.add_f64(-b)
    }

    #[inline]
    pub fn add_dd(self, rhs: Self) -> Self {
        let (s1, s2) = Self::two_sum(self.hi, rhs.hi);
        let (t1, t2) = Self::two_sum(self.lo, rhs.lo);
        let c = s2 + t1;
        let (vh, vl) = Self::quick_two_sum(s1, c);
        let (hi, lo) = Self::quick_two_sum(vh, t2 + vl);
        Self { hi, lo }
    }

    #[inline]
    pub fn sub_dd(self, rhs: Self) -> Self {
        self.add_dd(Self {
            hi: -rhs.hi,
            lo: -rhs.lo,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Dd;

    #[test]
    fn dd_eliminates_large_cancellation() {
        // 1e16 + 1.0 - 1e16 loses 1.0 completely in f64, but stays exact in Dd.
        let mut acc = Dd::ZERO;
        acc = acc.add_f64(1e16);
        acc = acc.add_f64(1.25);
        acc = acc.sub_f64(1e16);
        assert!((acc.to_f64() - 1.25).abs() < 1e-15);
    }
}
