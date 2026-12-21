use lightforest_media::{
    AudioBuffer, AudioFile, AudioFrame, AudioWriter, RationalTime, SampleFormat,
};
use std::fs::File;
use std::num::NonZeroU32;

fn ms(n: i64) -> RationalTime {
    RationalTime::from_millis(n)
}

fn recording() -> (File, Vec<f32>) {
    let samples: Vec<_> = (0..96_000).map(|n| (n as f32) / 96_000.0).collect();
    let mut file = tempfile::tempfile().unwrap();
    let mut writer = AudioWriter::new(&mut file).unwrap();
    for block in samples.chunks(4000) {
        let buffer = AudioBuffer::from_interleaved(block, 48_000, 2).unwrap();
        writer.write(&buffer).unwrap();
    }
    writer.finish().unwrap();
    (file, samples)
}

#[test]
fn reads_exactly_the_requested_samples() {
    let (file, samples) = recording();
    let audio = AudioFile::open(file).unwrap();
    assert_eq!(audio.metadata().format.sample_rate, 48_000);
    assert_eq!(audio.metadata().format.channels, 2);
    assert_eq!(audio.metadata().duration, Some(ms(1000)));
    let mut reader = audio.reader().unwrap();
    let start = reader.read_range(ms(0)..ms(10)).unwrap();
    assert_eq!(start.samples_per_channel(), 480);
    assert_eq!(start.as_interleaved().unwrap(), &samples[..960]);
    let AudioFrame { audio, timestamp } = reader.next().unwrap().unwrap();
    assert_eq!(timestamp, ms(10));
    assert_eq!(audio.as_interleaved().unwrap()[0], samples[960]);
    let middle = reader.read_range(ms(103)..ms(447)).unwrap();
    assert_eq!(
        middle.as_interleaved().unwrap(),
        &samples[103 * 96..447 * 96]
    );
    assert_eq!(middle.duration(), ms(344));
    assert!(reader.read_range(ms(920)..ms(1001)).is_err());
}

#[test]
fn planar_samples_retain_their_native_layout() {
    let samples = [0.25, -0.25, 0.5, -0.5];
    let audio = AudioBuffer::from_interleaved(&samples, 44_100, 2).unwrap();
    assert_eq!(audio.plane_count(), 1);
    assert_eq!(audio.plane(0).unwrap().len(), 16);
    assert!(audio.plane(1).is_none());
    let planar = audio.convert(SampleFormat::F32_PLANAR).unwrap();
    assert_eq!(planar.plane_count(), 2);
    assert_eq!(planar.plane(0).unwrap().len(), 8);
    assert_eq!(planar.plane(1).unwrap().len(), 8);
    assert!(planar.plane(2).is_none());
    assert_eq!(
        planar
            .convert(SampleFormat::F32)
            .unwrap()
            .as_interleaved()
            .unwrap(),
        samples
    );
    assert!(AudioBuffer::from_interleaved(&samples[..3], 44_100, 2).is_err());
}

#[test]
fn seeking_trims_the_first_timed_block() {
    let (file, samples) = recording();
    let file = AudioFile::open(file).unwrap();
    let mut reader = file.reader().unwrap();
    let time = RationalTime::new(201, NonZeroU32::new(96_000).unwrap());
    reader.seek(time).unwrap();
    let block = reader.next().unwrap().unwrap();
    assert_eq!(
        block.timestamp,
        RationalTime::new(101, NonZeroU32::new(48_000).unwrap())
    );
    assert_eq!(
        block.audio.as_interleaved().unwrap()[..2],
        samples[202..204]
    );
}
