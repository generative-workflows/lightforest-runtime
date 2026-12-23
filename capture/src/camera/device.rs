use super::{VideoStream, nokhwa};
use crate::{DeviceInfo, Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoFormat {
    pub width: u32,
    pub height: u32,
    pub fps: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct VideoRequest {
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub fps: Option<u32>,
}

impl VideoRequest {
    /// Prefer the default, then the first complete matching mode.
    pub fn select(self, formats: &[VideoFormat], default: VideoFormat) -> Result<VideoFormat> {
        formats
            .iter()
            .copied()
            .filter(|f| {
                self.width.is_none_or(|w| w == f.width)
                    && self.height.is_none_or(|h| h == f.height)
                    && self.fps.is_none_or(|rate| rate == f.fps)
            })
            .min_by_key(|f| *f != default)
            .ok_or(Error::UnsupportedFormat)
    }
}

/// A snapshot of a device and the formats it advertised during discovery.
pub struct Camera(nokhwa::Device);

pub async fn cameras() -> Result<Vec<Camera>> {
    Ok(nokhwa::discover().await?.into_iter().map(Camera).collect())
}

impl Camera {
    pub fn info(&self) -> &DeviceInfo {
        &self.0.info
    }

    pub fn formats(&self) -> &[VideoFormat] {
        &self.0.formats
    }

    pub fn default_format(&self) -> VideoFormat {
        self.0.default
    }

    pub async fn open(&self, request: VideoRequest) -> Result<VideoStream> {
        let selected = request.select(self.formats(), self.default_format())?;
        self.0.input.open(selected).await
    }
}
