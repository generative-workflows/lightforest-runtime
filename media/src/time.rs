use std::cmp::Ordering;
use std::num::NonZeroU32;

/// A signed number of ticks on a clock with a positive frequency.
/// Comparisons are exact, even for different clocks.
#[derive(Clone, Copy, Debug)]
pub struct RationalTime {
    ticks: i64,
    ticks_per_second: NonZeroU32,
}

impl RationalTime {
    pub const ZERO: Self = Self::from_secs(0);

    pub const fn new(ticks: i64, ticks_per_second: NonZeroU32) -> Self {
        Self {
            ticks,
            ticks_per_second,
        }
    }

    pub const fn from_secs(seconds: i64) -> Self {
        Self::new(seconds, NonZeroU32::MIN)
    }

    pub const fn from_millis(ms: i64) -> Self {
        Self::new(ms, NonZeroU32::new(1000).expect("1000 is nonzero"))
    }

    pub const fn ticks(self) -> i64 {
        self.ticks
    }
    pub const fn ticks_per_second(self) -> u32 {
        self.ticks_per_second.get()
    }
    pub fn as_secs_f64(self) -> f64 {
        self.ticks as f64 / self.ticks_per_second() as f64
    }

    /// Return the exact sum if its reduced ticks and frequency both fit.
    pub fn checked_add(self, other: Self) -> Option<Self> {
        self.combine(other, 1)
    }

    /// Return the exact difference if its reduced ticks and frequency both fit.
    pub fn checked_sub(self, other: Self) -> Option<Self> {
        self.combine(other, -1)
    }

    fn combine(self, other: Self, sign: i128) -> Option<Self> {
        let a = i128::from(self.ticks_per_second());
        let b = i128::from(other.ticks_per_second());
        let numerator = i128::from(self.ticks) * b + sign * i128::from(other.ticks) * a;
        let denominator = a * b;
        let mut divisor = denominator;
        let mut remainder = numerator.abs();
        while remainder != 0 {
            (divisor, remainder) = (remainder, divisor % remainder);
        }
        let ticks = (numerator / divisor).try_into().ok()?;
        let frequency = NonZeroU32::new((denominator / divisor).try_into().ok()?)?;
        Some(Self::new(ticks, frequency))
    }
}

impl Ord for RationalTime {
    fn cmp(&self, other: &Self) -> Ordering {
        (i128::from(self.ticks) * i128::from(other.ticks_per_second()))
            .cmp(&(i128::from(other.ticks) * i128::from(self.ticks_per_second())))
    }
}
impl PartialOrd for RationalTime {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Eq for RationalTime {}
impl PartialEq for RationalTime {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
