#![cfg(feature = "ffmpeg")]

use lightforest_media::{AudioReader, audio};
use std::io::Cursor;

#[test]
fn partial_reads_keep_remaining_samples_and_offset() {
    let source = include_bytes!("delayed.mkv");
    let whole = audio::decode(Cursor::new(source)).unwrap();
    assert_eq!(
        (whole.sample_rate(), whole.channels(), whole.len()),
        (8000, 1, 4000)
    );
    let mut stream = AudioReader::stream(&source[..]).unwrap();
    assert_eq!(stream.read(7).unwrap().samples(), &whole.samples()[..7]);
    assert_eq!(stream.timestamp(), Some(0.25));
    assert_eq!(
        stream.read_to_end().unwrap().samples(),
        &whole.samples()[7..]
    );
    assert!(stream.read(1).unwrap().is_empty());
    let mut reader = AudioReader::new(Cursor::new(source)).unwrap();
    reader.seek_frame(81).unwrap();
    assert_eq!(reader.read(5).unwrap().samples(), &whole.samples()[81..86]);
    reader.seek(0.405).unwrap();
    assert_eq!(
        reader.read(100).unwrap().samples(),
        &whole.samples()[1240..1340]
    );
    assert_eq!(reader.timestamp(), Some(0.405));
}

#[test]
fn wav_round_trip_keeps_sample_frames_and_channel_order() {
    use lightforest_media::{Audio, AudioFormat, AudioWriter};
    let samples: Vec<f32> = (0..192_000).map(|n| (n % 101) as f32 / 100.).collect();
    let mut writer = AudioWriter::new(Cursor::new(Vec::new()), AudioFormat::Wav).unwrap();
    for part in samples.chunks(2100) {
        writer
            .write(&Audio::new(part.to_vec(), 48000, 2).unwrap())
            .unwrap();
    }
    let bytes = writer.finish().unwrap().into_inner();
    let mut reader = AudioReader::new(Cursor::new(&bytes)).unwrap();
    reader.seek_frame(59321).unwrap();
    assert_eq!(reader.read(10).unwrap().samples(), &samples[118642..118662]);
    assert_eq!(
        audio::decode(Cursor::new(&bytes)).unwrap().samples(),
        samples
    );
}
