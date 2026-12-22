#![cfg(feature = "ffmpeg")]

use std::io::Cursor;

use lightforest_media::{
    Audio, AudioFormat, AudioWriter, ColorInfo, ErrorKind, Image, ImageBuffer, VideoFormat,
    VideoReader, VideoWriter, audio,
};

#[test]
fn available_video_encoders_round_trip_through_memory() {
    for format in [
        VideoFormat::Ffv1,
        VideoFormat::H264,
        VideoFormat::H265,
        VideoFormat::Vp9,
        VideoFormat::Av1,
        VideoFormat::ProRes,
    ] {
        let mut writer = match VideoWriter::new(Cursor::new(Vec::new()), format, 24.0) {
            Err(err) if err.kind() == ErrorKind::Unsupported => {
                eprintln!("encoder unavailable for {format:?}");
                continue;
            }
            result => result.unwrap(),
        };
        for value in [16, 64, 128, 224] {
            let frame =
                ImageBuffer::new(128, 128, vec![[value; 3]; 128 * 128], ColorInfo::SRGB).unwrap();
            writer
                .write(&Image::Rgb8(frame))
                .unwrap_or_else(|err| panic!("{format:?} write failed: {err}"));
        }
        let bytes = writer.finish().unwrap().into_inner();
        let mut reader = VideoReader::new(Cursor::new(bytes)).unwrap();
        let frames = reader.by_ref().collect::<Result<Vec<_>, _>>().unwrap();
        assert_eq!(frames.len(), 4, "{format:?}");
        reader.seek(0.05).unwrap();
        assert_eq!(
            reader.read().unwrap().as_ref(),
            Some(&frames[1]),
            "{format:?}"
        );
        reader.seek(0.0).unwrap();
        assert_eq!(
            reader.read().unwrap().as_ref(),
            Some(&frames[0]),
            "{format:?}"
        );
        let mut indexed = reader.into_indexed().unwrap();
        assert_eq!(indexed.len(), 4, "{format:?}");
        assert_eq!(indexed.frame(3).unwrap(), frames[3], "{format:?}");
        assert_eq!(indexed.frame(1).unwrap(), frames[1], "{format:?}");
    }
}

#[test]
fn available_audio_encoders_accept_partial_blocks() {
    for format in [
        AudioFormat::Wav,
        AudioFormat::Flac,
        AudioFormat::Mp3,
        AudioFormat::Aac,
        AudioFormat::Opus,
    ] {
        let mut writer = match AudioWriter::new(Cursor::new(Vec::new()), format) {
            Err(err) if err.kind() == ErrorKind::Unsupported => {
                eprintln!("encoder unavailable for {format:?}");
                continue;
            }
            result => result.unwrap(),
        };
        let block = Audio::new(
            (0..997).map(|i| (i as f32 * 0.1).sin() * 0.5).collect(),
            48000,
            1,
        )
        .unwrap();
        for _ in 0..8 {
            writer
                .write(&block)
                .unwrap_or_else(|err| panic!("{format:?} write failed: {err}"));
        }
        let bytes = writer.finish().unwrap().into_inner();
        let decoded = audio::decode(Cursor::new(bytes)).unwrap();
        assert_eq!((decoded.sample_rate(), decoded.channels()), (48000, 1));
        assert!(
            decoded.samples().iter().any(|sample| sample.abs() > 0.1),
            "{format:?}"
        );
        assert!(decoded.len() >= 7 * 997, "{format:?}");
    }
}
