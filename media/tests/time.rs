use lightforest_media::RationalTime;
use std::num::NonZeroU32;

#[test]
fn mixed_clocks_preserve_fractional_frames() {
    let video = RationalTime::new(1001, NonZeroU32::new(30_000).unwrap());
    let audio = RationalTime::new(1, NonZeroU32::new(44_100).unwrap());
    let sum = video.checked_add(audio).unwrap();
    assert_eq!(sum.checked_sub(video).unwrap(), audio);
    assert!(sum > video);
    assert_eq!(
        RationalTime::new(-1, NonZeroU32::new(2).unwrap()),
        RationalTime::from_millis(-500)
    );
    assert_eq!(
        RationalTime::new(441, NonZeroU32::new(44_100).unwrap()),
        RationalTime::from_millis(10)
    );
}

#[test]
fn time_is_checked_at_the_bounds() {
    let last = RationalTime::from_secs(i64::MAX);
    assert!(last.checked_add(RationalTime::from_secs(1)).is_none());
    assert_eq!(last.checked_sub(last).unwrap(), RationalTime::ZERO);
    assert!(RationalTime::from_secs(i64::MIN) < last);
}

#[test]
fn checked_arithmetic_requires_a_representable_frequency() {
    const ONE: RationalTime = RationalTime::new(1, NonZeroU32::MIN);
    assert_eq!(ONE, RationalTime::from_secs(1));
    let a = RationalTime::new(1, NonZeroU32::new(65_537).unwrap());
    let b = RationalTime::new(1, NonZeroU32::new(65_536).unwrap());
    assert_eq!(a.checked_add(b), None);
    assert_eq!(b.checked_sub(a), None);
    assert_eq!(a.checked_sub(a), Some(RationalTime::ZERO));
    assert_eq!(RationalTime::from_secs(i64::MIN).checked_sub(ONE), None);
}
