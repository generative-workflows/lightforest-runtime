use std::io::{Seek, Write};

use super::VideoFrame;
use crate::ffmpeg::Encoder;
use crate::{Error, ImageFormat, error, image};

#[derive(Debug, Clone, Copy)]
pub enum VideoCodec {
    /// Lossless video in Matroska.
    Ffv1,
    /// H.264 in MP4, when available in the linked FFmpeg.
    H264,
}

/// Encodes frames in their supplied format and presentation order.
pub struct VideoWriter<'a> {
    encoder: Encoder<'a>,
    format: Option<(u32, u32, ImageFormat)>,
}

impl<'a> VideoWriter<'a> {
    pub fn new(target: impl Write + Seek + 'a, codec: VideoCodec) -> Result<Self, Error> {
        Ok(Self {
            encoder: Encoder::video(target, codec)?,
            format: None,
        })
    }

    pub fn write(&mut self, frame: &VideoFrame) -> Result<(), Error> {
        let image = &frame.image;
        let format = (image.width(), image.height(), image.format());
        if self.format.is_some_and(|prev| prev != format) {
            return Err(error::invalid_input("video format changed while writing"));
        }
        self.format = Some(format);
        self.encoder.write(
            image::frame(image).try_clone()?,
            frame.timestamp,
            frame.duration,
        )
    }

    /// Drain delayed frames and write the container trailer.
    pub fn finish(self) -> Result<(), Error> {
        self.encoder.finish()
    }
}
