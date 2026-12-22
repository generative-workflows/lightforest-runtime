#![cfg(feature = "ffmpeg")]

use lightforest_media::{AudioReader, VideoReader};
use std::io::Cursor;

#[test]
fn independent_readers_keep_early_and_delayed_soundtracks() {
    for (bytes, offset) in [
        (include_bytes!("early.mkv").as_slice(), -0.2),
        (include_bytes!("delayed.mkv").as_slice(), 0.25),
    ] {
        let mut picture = VideoReader::new(Cursor::new(bytes)).unwrap();
        let mut sound = AudioReader::new(Cursor::new(bytes)).unwrap();
        picture.read().unwrap().unwrap();
        sound.read(50).unwrap();
        assert_eq!(picture.timestamp(), Some(0.0));
        assert_eq!(sound.timestamp(), Some(offset));
        sound.seek(0.0).unwrap();
        sound.read(1).unwrap();
        assert_eq!(sound.timestamp(), Some(offset.max(0.0)));
        picture.read().unwrap().unwrap();
        assert_eq!(picture.timestamp(), Some(0.1));
    }
}
