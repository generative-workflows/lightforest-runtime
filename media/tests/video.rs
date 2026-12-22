#![cfg(feature = "ffmpeg")]

use lightforest_media::{ErrorKind, VideoReader, video};
use std::io::Cursor;

const MOVIE: &[u8] = include_bytes!("delayed.mkv");

#[test]
fn streaming_and_scrubbing_produce_the_same_images() {
    let mut stream = VideoReader::stream(MOVIE).unwrap();
    assert_eq!(stream.timestamp(), None);
    let frames = stream.by_ref().collect::<Result<Vec<_>, _>>().unwrap();
    assert_eq!(frames.len(), 10);
    assert_eq!(stream.timestamp(), Some(0.9));
    assert_eq!(frames, video::decode(Cursor::new(MOVIE)).unwrap());
    let mut player = VideoReader::new(Cursor::new(MOVIE)).unwrap();
    assert_eq!((player.width(), player.height()), (16, 16));
    player.seek(0.455).unwrap();
    assert_eq!(player.timestamp(), None);
    assert_eq!(player.read().unwrap().unwrap(), frames[4]);
    assert_eq!(player.timestamp(), Some(0.4));
    assert_eq!(player.next().unwrap().unwrap(), frames[5]);
    player.seek(0.1).unwrap();
    assert_eq!(player.read().unwrap().unwrap(), frames[1]);
    assert_eq!(player.timestamp(), Some(0.1));
    assert_eq!(player.seek(1.0).unwrap_err().kind(), ErrorKind::OutOfRange);
    assert!(player.seek(f64::NAN).is_err());
}

#[test]
fn index_covers_whole_movie_after_partial_read() {
    let frames = video::decode(Cursor::new(MOVIE)).unwrap();
    let mut reader = VideoReader::new(Cursor::new(MOVIE)).unwrap();
    reader.read().unwrap();
    let mut indexed = reader.into_indexed().unwrap();
    assert_eq!(indexed.len(), 10);
    let times = indexed.timestamps().unwrap();
    assert_eq!(times[3], 0.3..0.4);
    assert_eq!(times[9], 0.9..1.);
    let batch = indexed.batch([8, 2, 8, 0]).unwrap();
    assert_eq!(
        batch,
        [&frames[8], &frames[2], &frames[8], &frames[0]].map(Clone::clone)
    );
    assert_eq!(indexed.frame(10).unwrap_err().kind(), ErrorKind::OutOfRange);
    assert_eq!(indexed.batch(1..4).unwrap(), frames[1..4]);
    assert_eq!(
        indexed.into_reader().read().unwrap(),
        Some(frames[4].clone())
    );
}

#[test]
fn lossless_variable_rate_video_keeps_pixels_and_color() {
    use lightforest_media::{
        ColorInfo, ColorPrimaries, ColorTransfer, Image, ImageBuffer, VideoFormat, VideoWriter,
    };
    let color = ColorInfo {
        primaries: ColorPrimaries::Bt2020,
        transfer: ColorTransfer::Pq,
    };
    let frame =
        |n| Image::Rgb16(ImageBuffer::new(96, 64, vec![[n, 53, 65535]; 96 * 64], color).unwrap());
    let mut writer = VideoWriter::new(Cursor::new(Vec::new()), VideoFormat::Ffv1, 25.).unwrap();
    for (n, interval) in [
        (400, 0.04),
        (500, 0.12),
        (600, 0.04),
        (700, 0.16),
        (800, 0.04),
    ] {
        writer.write_for(&frame(n), interval).unwrap();
    }
    let bytes = writer.finish().unwrap().into_inner();
    let mut reader = VideoReader::new(Cursor::new(bytes)).unwrap();
    reader.seek(0.15).unwrap();
    assert_eq!(reader.read().unwrap(), Some(frame(500)));
    let mut index = reader.into_indexed().unwrap();
    assert_eq!(index.timestamps().unwrap()[1], 0.04..0.16);
    assert_eq!(
        index.batch([3, 1, 1]).unwrap(),
        [frame(700), frame(500), frame(500)]
    );
}

#[test]
fn a_finished_output_is_a_seekable_source() {
    use lightforest_media::{VideoFormat, VideoWriter, image};

    let picture = image::decode(Cursor::new(MOVIE)).unwrap();
    let mut writer = VideoWriter::new(Cursor::new(Vec::new()), VideoFormat::Ffv1, 10.0).unwrap();
    writer.write(&picture).unwrap();
    let source = writer.finish().unwrap();
    assert_eq!(video::decode(source).unwrap(), vec![picture]);
}
