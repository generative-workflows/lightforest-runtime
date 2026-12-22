use std::io::{Read, Seek};

use crate::{Image, Result, VideoReader, error};

/// Decode a still image or the first picture of a movie.
pub fn decode(source: impl Read + Seek) -> Result<Image> {
    VideoReader::new(source)?
        .read()?
        .ok_or(error::invalid_data("empty image"))
}
