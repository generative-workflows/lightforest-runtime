use std::io::{Seek, Write};

use crate::ffmpeg::Encoder;
use crate::{Audio, Result, error};

/// Audio encoding and container. Availability depends on the linked FFmpeg.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum AudioFormat {
    /// Interleaved 32-bit floating-point WAV.
    Wav,
    /// Integer PCM encoded as FLAC.
    Flac,
    Mp3,
    /// AAC in M4A.
    Aac,
    /// Opus in Ogg.
    Opus,
}

/// Encodes successive blocks of interleaved audio at a fixed rate and channel count.
pub struct AudioWriter<W> {
    encoder: Encoder<W>,
    format: Option<(u32, u16)>,
    block_size: usize,
    pending: Vec<f32>,
}

impl<W: Write + Seek> AudioWriter<W> {
    pub fn new(output: W, format: AudioFormat) -> Result<Self> {
        Ok(Self {
            encoder: Encoder::audio(output, format)?,
            format: None,
            block_size: 0,
            pending: Vec::new(),
        })
    }

    /// Accept arbitrary block sizes. Keep only the last incomplete codec block.
    pub fn write(&mut self, audio: &Audio) -> Result<()> {
        let format = (audio.sample_rate(), audio.channels());
        if let Some(previous) = self.format {
            if previous != format {
                return Err(error::invalid_input("audio format changed while writing"));
            }
        } else if !audio.is_empty() {
            self.block_size = self.encoder.start_audio(format.0, format.1)?;
            self.format = Some(format);
        } else {
            return Ok(());
        }

        let mut samples = audio.samples();
        if !self.pending.is_empty() {
            let take = (self.block_size - self.pending.len()).min(samples.len());
            self.pending.extend_from_slice(&samples[..take]);
            samples = &samples[take..];
            if self.pending.len() == self.block_size {
                self.encoder.write_samples(&self.pending)?;
                self.pending.clear();
            }
        }

        let mut blocks = samples.chunks_exact(self.block_size);
        for block in &mut blocks {
            self.encoder.write_samples(block)?;
        }
        self.pending.extend_from_slice(blocks.remainder());
        Ok(())
    }

    /// Submit the final short block, drain the encoder and return the output.
    pub fn finish(mut self) -> Result<W> {
        if !self.pending.is_empty() {
            self.encoder.write_samples(&self.pending)?;
        }
        self.encoder.finish()
    }
}
