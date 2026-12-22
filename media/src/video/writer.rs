use std::io::{Seek, Write};

use crate::ffmpeg::Encoder;
use crate::{Image, Result, error};

/// Video encoding and its output container. Availability depends on FFmpeg.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum VideoFormat {
    /// H.264 in MP4.
    H264,
    /// HEVC in MP4.
    H265,
    /// VP9 in WebM.
    Vp9,
    /// AV1 in WebM.
    Av1,
    /// ProRes in QuickTime.
    ProRes,
    /// Lossless FFV1 in Matroska.
    Ffv1,
}

/// Encodes pictures in the order supplied. Call `finish` to flush delayed frames.
///
/// FFV1 preserves alpha on integer RGBA images. Other output presets convert
/// to YUV and discard alpha. They do not perform HDR tone mapping.
pub struct VideoWriter<W> {
    encoder: Encoder<W>,
    fps: f64,
    elapsed: f64,
}

impl<W: Write + Seek> VideoWriter<W> {
    pub fn new(output: W, format: VideoFormat, fps: f64) -> Result<Self> {
        if !fps.is_finite() || fps <= 0.0 {
            return Err(error::invalid_input("expected a positive frame rate"));
        }
        Ok(Self {
            encoder: Encoder::video(output, format, fps)?,
            fps,
            elapsed: 0.0,
        })
    }

    /// Append one picture at the default frame rate.
    pub fn write(&mut self, image: &Image) -> Result<()> {
        self.write_for(image, self.fps.recip())
    }

    /// Append one picture for the given duration in seconds.
    pub fn write_for(&mut self, image: &Image, seconds: f64) -> Result<()> {
        let end = self.elapsed + seconds;
        if !end.is_finite() || seconds <= 0.0 {
            return Err(error::invalid_input("expected a positive frame duration"));
        }
        self.encoder.write_image(image, self.elapsed, end)?;
        self.elapsed = end;
        Ok(())
    }

    /// Write the container trailer and return the output at its current position.
    pub fn finish(self) -> Result<W> {
        self.encoder.finish()
    }
}
