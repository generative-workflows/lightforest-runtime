use std::fs::File;
use std::num::NonZeroU32;

use lightforest_media::{RationalTime, VideoFile};

// FFV1 at 10 fps for one second, with an 8 kHz PCM tone from 250 to 750 ms.
// Matroska leaves both stream durations unspecified.
fn movie() -> VideoFile {
    VideoFile::open(File::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/delayed.mkv")).unwrap())
        .unwrap()
}

fn ms(n: i64) -> RationalTime {
    RationalTime::from_millis(n)
}

#[test]
fn tracks_share_a_clock_and_seek_independently() {
    let file = movie();
    let audio = file.metadata().audio.unwrap();
    assert_eq!(audio.start, ms(250));
    assert_eq!(audio.format.sample_rate, 8000);
    let mut sound = file.audio().unwrap().unwrap();
    let mut picture = file.video().unwrap();
    assert_eq!(picture.next().unwrap().unwrap().timestamp, ms(0));
    assert_eq!(sound.next().unwrap().unwrap().timestamp, ms(250));
    sound.seek(ms(405)).unwrap();
    assert_eq!(sound.next().unwrap().unwrap().timestamp, ms(405));
    assert_eq!(picture.next().unwrap().unwrap().timestamp, ms(100));
    sound.seek(ms(0)).unwrap();
    assert_eq!(sound.next().unwrap().unwrap().timestamp, ms(250));
}

#[test]
fn partial_tracks_are_clipped_and_rebased() {
    let file = movie();
    assert!(file.read_range(ms(0)..ms(250)).unwrap().audio().is_none());
    assert!(file.read_range(ms(750)..ms(950)).unwrap().audio().is_none());

    let clip = file.read_range(ms(100)..ms(900)).unwrap();
    let audio = clip.audio().unwrap();
    assert_eq!(clip.duration(), ms(800));
    assert_eq!(clip.frames()[0].timestamp, ms(0));
    assert_eq!(audio.timestamp, ms(150));
    assert_eq!(audio.audio.samples_per_channel(), 4000);

    let inner = clip.slice(ms(200)..ms(450)).unwrap();
    let exact = file.read_range(ms(300)..ms(550)).unwrap();
    let audio = inner.audio().unwrap();
    assert_eq!(audio.timestamp, ms(0));
    assert_eq!(audio.audio.samples_per_channel(), 2000);
    assert_eq!(audio.audio.plane(0), exact.audio().unwrap().audio.plane(0));
    assert_eq!(
        audio.audio.plane(0).unwrap(),
        &clip.audio().unwrap().audio.plane(0).unwrap()[800..4800]
    );

    assert!(clip.slice(ms(0)..ms(150)).unwrap().audio().is_none());
    assert!(clip.slice(ms(650)..ms(800)).unwrap().audio().is_none());
    let prefix = clip.slice(ms(100)..ms(200)).unwrap();
    let audio = prefix.audio().unwrap();
    assert_eq!(audio.timestamp, ms(50));
    assert_eq!(audio.audio.samples_per_channel(), 400);
}

#[test]
fn slicing_between_samples_keeps_the_fractional_offset() {
    let file = movie();
    let start = RationalTime::new(4001, NonZeroU32::new(16000).unwrap());
    let clip = file.read_range(start..ms(251)).unwrap();
    let audio = clip.audio().unwrap();
    assert_eq!(
        audio.timestamp,
        RationalTime::new(1, NonZeroU32::new(16000).unwrap())
    );
    assert_eq!(audio.audio.samples_per_channel(), 7);
}

#[test]
fn a_soundtrack_can_begin_before_the_first_picture() {
    let file = VideoFile::open(
        File::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/early.mkv")).unwrap(),
    )
    .unwrap();
    assert_eq!(file.metadata().audio.unwrap().start, ms(-200));
    assert_eq!(file.metadata().duration, Some(ms(1000)));
    let mut sound = file.audio().unwrap().unwrap();
    assert_eq!(sound.next().unwrap().unwrap().timestamp, ms(-200));
    sound.seek(ms(-100)).unwrap();
    assert_eq!(sound.next().unwrap().unwrap().timestamp, ms(-100));
    let clip = file.read_range(ms(0)..ms(400)).unwrap();
    let track = clip.audio().unwrap();
    assert_eq!(track.timestamp, ms(0));
    assert_eq!(track.audio.duration(), ms(300));
}
