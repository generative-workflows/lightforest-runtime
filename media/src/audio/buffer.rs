use std::slice::{ChunksExact, ChunksExactMut};

use crate::{Result, error};

/// Interleaved samples. Each frame contains one sample for each channel.
#[derive(Clone, Debug, PartialEq)]
pub struct Audio {
    samples: Vec<f32>,
    sample_rate: u32,
    channels: u16,
}

impl Audio {
    pub fn new(samples: Vec<f32>, sample_rate: u32, channels: u16) -> Result<Self> {
        if sample_rate == 0 || channels == 0 || !samples.len().is_multiple_of(usize::from(channels))
        {
            return Err(error::invalid_input("invalid interleaved audio"));
        }
        Ok(Self {
            samples,
            sample_rate,
            channels,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> u16 {
        self.channels
    }

    /// Number of sample frames, independent of channel count.
    pub fn len(&self) -> usize {
        self.samples.len() / usize::from(self.channels)
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn duration(&self) -> f64 {
        self.len() as f64 / f64::from(self.sample_rate)
    }

    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    pub fn samples_mut(&mut self) -> &mut [f32] {
        &mut self.samples
    }

    pub fn into_samples(self) -> Vec<f32> {
        self.samples
    }

    pub fn frames(&self) -> ChunksExact<'_, f32> {
        self.samples.chunks_exact(usize::from(self.channels))
    }

    pub fn frames_mut(&mut self) -> ChunksExactMut<'_, f32> {
        self.samples.chunks_exact_mut(usize::from(self.channels))
    }
}
