use super::{AudioStream, cpal};
use crate::{DeviceInfo, Error, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioFormat {
    pub sample_rate: u32,
    pub channels: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioRange {
    pub channels: u16,
    pub min_sample_rate: u32,
    pub max_sample_rate: u32,
}

impl AudioRange {
    pub fn supports(self, format: AudioFormat) -> bool {
        self.channels == format.channels
            && (self.min_sample_rate..=self.max_sample_rate).contains(&format.sample_rate)
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct AudioRequest {
    pub sample_rate: Option<u32>,
    pub channels: Option<u16>,
}

impl AudioRequest {
    pub fn select(self, formats: &[AudioRange], default: AudioFormat) -> Result<AudioFormat> {
        formats
            .iter()
            .filter(|r| {
                r.channels > 0 && r.min_sample_rate > 0 && r.min_sample_rate <= r.max_sample_rate
            })
            .filter_map(|range| {
                let format = AudioFormat {
                    sample_rate: self.sample_rate.unwrap_or_else(|| {
                        default
                            .sample_rate
                            .clamp(range.min_sample_rate, range.max_sample_rate)
                    }),
                    channels: self.channels.unwrap_or(range.channels),
                };
                range.supports(format).then_some(format)
            })
            .min_by_key(|format| {
                (
                    format.channels != default.channels,
                    format.sample_rate.abs_diff(default.sample_rate),
                )
            })
            .ok_or(Error::UnsupportedFormat)
    }
}

/// A snapshot of a device and the formats it advertised during discovery.
pub struct Microphone(cpal::Device);

pub async fn microphones() -> Result<Vec<Microphone>> {
    Ok(cpal::discover()
        .await?
        .into_iter()
        .map(Microphone)
        .collect())
}

impl Microphone {
    pub fn info(&self) -> &DeviceInfo {
        &self.0.info
    }

    pub fn formats(&self) -> &[AudioRange] {
        &self.0.formats
    }

    pub fn default_format(&self) -> AudioFormat {
        self.0.default
    }

    pub async fn open(&self, request: AudioRequest) -> Result<AudioStream> {
        let selected = request.select(self.formats(), self.default_format())?;
        self.0.input.open(selected).await
    }
}
