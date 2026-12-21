use std::fs::File;
use std::io::{Seek, Write};
use std::num::NonZeroU32;
use std::ops::Range;

use crate::ffmpeg::{Decoder, Encoder, Input, Samples, Track};
use crate::{AudioFormat, Error, RationalTime, SampleFormat, error};

/// A contiguous block of decoded audio in its native sample format.
pub struct AudioBuffer {
    samples: Samples,
}

impl AudioBuffer {
    pub fn from_interleaved(
        samples: &[f32],
        sample_rate: u32,
        channels: u16,
    ) -> Result<Self, Error> {
        Ok(Self {
            samples: Samples::from_interleaved(samples, sample_rate, channels)?,
        })
    }

    pub fn format(&self) -> AudioFormat {
        self.samples.format()
    }
    pub fn samples_per_channel(&self) -> usize {
        self.samples.len()
    }

    pub fn duration(&self) -> RationalTime {
        self.sample_time(self.samples.len())
    }

    fn sample_time(&self, index: usize) -> RationalTime {
        let rate = NonZeroU32::new(self.format().sample_rate)
            .expect("audio buffers have a positive sample rate");
        RationalTime::new(index as i64, rate)
    }

    /// Packed formats have one plane. Planar formats have one per channel.
    pub fn plane_count(&self) -> usize {
        self.format().plane_count()
    }

    pub fn plane(&self, index: usize) -> Option<&[u8]> {
        self.samples.plane(index)
    }

    /// Borrows the samples if the buffer already contains packed native f32.
    pub fn as_interleaved(&self) -> Option<&[f32]> {
        self.samples.as_interleaved()
    }

    pub fn try_clone(&self) -> Result<Self, Error> {
        Ok(Self {
            samples: self.samples.try_clone()?,
        })
    }

    pub fn convert(&self, format: SampleFormat) -> Result<Self, Error> {
        Ok(Self {
            samples: self.samples.convert(format)?,
        })
    }
}

/// A decoded block and the time of its first sample.
pub struct AudioFrame {
    pub audio: AudioBuffer,
    pub timestamp: RationalTime,
}

impl AudioFrame {
    pub fn try_clone(&self) -> Result<Self, Error> {
        Ok(Self {
            audio: self.audio.try_clone()?,
            timestamp: self.timestamp,
        })
    }

    fn tail(self, skip: usize) -> Result<Self, Error> {
        if skip == 0 {
            return Ok(self);
        }
        self.subrange(skip..self.audio.samples_per_channel())
    }

    fn subrange(&self, range: Range<usize>) -> Result<Self, Error> {
        if range.is_empty() || range.end > self.audio.samples_per_channel() {
            return Err(error::OUT_OF_RANGE);
        }
        if range.start == 0 {
            let mut block = self.try_clone()?;
            block.audio.samples.truncate(range.end)?;
            return Ok(block);
        }
        let mut samples = self.audio.samples.silence(range.len())?;
        samples.copy_from(0, &self.audio.samples, range.start, range.len())?;
        let offset = self.audio.sample_time(range.start);
        Ok(Self {
            audio: AudioBuffer { samples },
            timestamp: self
                .timestamp
                .checked_add(offset)
                .ok_or(error::OUT_OF_RANGE)?,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AudioMetadata {
    pub format: AudioFormat,
    /// Time of the first sample relative to the movie, or zero for an audio file.
    pub start: RationalTime,
    pub duration: Option<RationalTime>,
}

pub struct AudioFile {
    file: File,
    metadata: AudioMetadata,
}

impl AudioFile {
    pub fn open(file: File) -> Result<Self, Error> {
        let metadata = {
            let input = Input::open(&file, Track::Audio)?;
            AudioMetadata {
                format: input.audio_format()?,
                start: RationalTime::ZERO,
                duration: input.duration()?,
            }
        };
        Ok(Self { file, metadata })
    }

    pub fn metadata(&self) -> &AudioMetadata {
        &self.metadata
    }
    pub fn into_inner(self) -> File {
        self.file
    }

    pub fn reader(&self) -> Result<AudioReader<'_>, Error> {
        open(&self.file, self.metadata)
    }
}

pub fn soundtrack(video: Input<'_>) -> Result<Option<AudioMetadata>, Error> {
    let origin = video.start_time()?;
    let Some(audio) = video.into_audio()? else {
        return Ok(None);
    };
    let start = match (origin, audio.start_time()?) {
        (Some(video), Some(audio)) => audio.checked_sub(video).ok_or(error::OUT_OF_RANGE)?,
        _ => RationalTime::ZERO,
    };
    Ok(Some(AudioMetadata {
        format: audio.audio_format()?,
        start,
        // The container can outlast the soundtrack.
        duration: audio.stream_duration()?,
    }))
}

pub fn open(file: &File, metadata: AudioMetadata) -> Result<AudioReader<'_>, Error> {
    Ok(AudioReader {
        decoder: Decoder::open(file, Track::Audio)?,
        start: metadata.start,
        end: metadata
            .duration
            .map(|d| metadata.start.checked_add(d).ok_or(error::OUT_OF_RANGE))
            .transpose()?,
        pending: None,
    })
}

pub struct AudioReader<'a> {
    decoder: Decoder<'a>,
    start: RationalTime,
    end: Option<RationalTime>,
    pending: Option<AudioFrame>,
}

impl AudioReader<'_> {
    fn next_frame(&mut self) -> Result<Option<AudioFrame>, Error> {
        if let Some(frame) = self.pending.take() {
            return Ok(Some(frame));
        }
        let Some(decoded) = self.decoder.next()? else {
            return Ok(None);
        };
        let time = decoded
            .timestamp
            .ok_or(error::invalid_data("missing audio timestamp"))?;
        Ok(Some(AudioFrame {
            audio: AudioBuffer {
                samples: Samples::from_frame(decoded.frame)?,
            },
            timestamp: self.start.checked_add(time).ok_or(error::OUT_OF_RANGE)?,
        }))
    }

    /// Position the reader at the first sample at or after the given time.
    pub fn seek(&mut self, time: RationalTime) -> Result<(), Error> {
        if time < self.start.min(RationalTime::ZERO) || self.end.is_some_and(|end| time >= end) {
            return Err(error::OUT_OF_RANGE);
        }
        let frame = self.first_at(time)?.ok_or(error::OUT_OF_RANGE)?;
        self.pending = Some(frame);
        Ok(())
    }

    fn first_at(&mut self, time: RationalTime) -> Result<Option<AudioFrame>, Error> {
        self.pending = None;
        self.decoder.seek(
            time.max(self.start)
                .checked_sub(self.start)
                .ok_or(error::OUT_OF_RANGE)?,
        )?;
        while let Some(block) = self.next_frame()? {
            let offset = time
                .max(block.timestamp)
                .checked_sub(block.timestamp)
                .ok_or(error::OUT_OF_RANGE)?;
            let skip = sample_index(offset, block.audio.format().sample_rate)?;
            if skip < block.audio.samples_per_channel() {
                return block.tail(skip).map(Some);
            }
        }
        Ok(None)
    }

    /// Read a half-open range. Leave the next unconsumed sample in the reader.
    pub fn read_range(&mut self, range: Range<RationalTime>) -> Result<AudioBuffer, Error> {
        if range.is_empty()
            || range.start < self.start.min(RationalTime::ZERO)
            || self.end.is_some_and(|end| range.end > end)
        {
            return Err(error::OUT_OF_RANGE);
        }
        let frame = self
            .read_overlap(range.clone())?
            .ok_or(error::OUT_OF_RANGE)?;
        if frame
            .timestamp
            .checked_add(frame.audio.duration())
            .ok_or(error::OUT_OF_RANGE)?
            < range.end
        {
            return Err(error::OUT_OF_RANGE);
        }
        Ok(frame.audio)
    }

    fn read_overlap(&mut self, range: Range<RationalTime>) -> Result<Option<AudioFrame>, Error> {
        if range.end <= self.start || self.end.is_some_and(|end| range.start >= end) {
            return Ok(None);
        }
        let Some(mut block) = self.first_at(range.start)? else {
            return Ok(None);
        };
        let timestamp = block.timestamp;
        let end = self.end.map_or(range.end, |end| end.min(range.end));
        if timestamp >= end {
            self.pending = Some(block);
            return Ok(None);
        }
        let count = sample_index(
            end.checked_sub(timestamp).ok_or(error::OUT_OF_RANGE)?,
            block.audio.format().sample_rate,
        )?;
        if count == block.audio.samples_per_channel() {
            return Ok(Some(block));
        }
        let mut samples = block.audio.samples.silence(count)?;
        let mut copied = 0;
        loop {
            let n = (count - copied).min(block.audio.samples_per_channel());
            samples.copy_from(copied, &block.audio.samples, 0, n)?;
            copied += n;
            if copied == count {
                if n < block.audio.samples_per_channel() {
                    self.pending = Some(block.tail(n)?);
                }
                break;
            }
            let Some(next) = self.next_frame()? else {
                samples.truncate(copied)?;
                break;
            };
            block = next;
        }
        Ok(Some(AudioFrame {
            audio: AudioBuffer { samples },
            timestamp,
        }))
    }
}

pub fn read_clip(
    reader: &mut AudioReader<'_>,
    range: Range<RationalTime>,
) -> Result<Option<AudioFrame>, Error> {
    let start = range.start;
    let Some(mut frame) = reader.read_overlap(range)? else {
        return Ok(None);
    };
    frame.timestamp = frame
        .timestamp
        .checked_sub(start)
        .ok_or(error::OUT_OF_RANGE)?;
    Ok(Some(frame))
}

/// Keep samples whose start lies inside the range, preserving sub-sample offsets.
pub fn slice(frame: &AudioFrame, range: Range<RationalTime>) -> Result<Option<AudioFrame>, Error> {
    if range.end <= frame.timestamp {
        return Ok(None);
    }
    let rate = frame.audio.format().sample_rate;
    let len = frame.audio.samples_per_channel();
    let start = sample_index(
        range
            .start
            .max(frame.timestamp)
            .checked_sub(frame.timestamp)
            .ok_or(error::OUT_OF_RANGE)?,
        rate,
    )?;
    let end = sample_index(
        range
            .end
            .checked_sub(frame.timestamp)
            .ok_or(error::OUT_OF_RANGE)?,
        rate,
    )?
    .min(len);
    if start >= end {
        return Ok(None);
    }
    let mut clipped = frame.subrange(start..end)?;
    clipped.timestamp = clipped
        .timestamp
        .checked_sub(range.start)
        .ok_or(error::OUT_OF_RANGE)?;
    Ok(Some(clipped))
}

impl Iterator for AudioReader<'_> {
    type Item = Result<AudioFrame, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_frame().transpose()
    }
}

fn sample_index(time: RationalTime, rate: u32) -> Result<usize, Error> {
    let ticks = u128::try_from(time.ticks()).map_err(|_| error::OUT_OF_RANGE)?;
    let samples = (ticks * u128::from(rate)).div_ceil(time.ticks_per_second().into());
    samples.try_into().map_err(|_| error::OUT_OF_RANGE)
}

/// A continuous 32-bit floating-point WAV recording.
pub struct AudioWriter<'a> {
    encoder: Encoder<'a>,
    format: Option<AudioFormat>,
    position: RationalTime,
}

impl<'a> AudioWriter<'a> {
    pub fn new(target: impl Write + Seek + 'a) -> Result<Self, Error> {
        Ok(Self {
            encoder: Encoder::audio(target)?,
            format: None,
            position: RationalTime::ZERO,
        })
    }

    /// Append a block directly after the preceding samples.
    pub fn write(&mut self, buffer: &AudioBuffer) -> Result<(), Error> {
        let samples = buffer.samples.convert(SampleFormat::F32)?;
        if self.format.is_some_and(|prev| prev != samples.format()) {
            return Err(error::invalid_input(
                "audio rate or layout changed while writing",
            ));
        }
        self.format = Some(samples.format());
        let duration = buffer.duration();
        let end = self
            .position
            .checked_add(duration)
            .ok_or(error::OUT_OF_RANGE)?;
        self.encoder
            .write(samples.into_frame(), self.position, Some(duration))?;
        self.position = end;
        Ok(())
    }

    pub fn finish(self) -> Result<(), Error> {
        self.encoder.finish()
    }
}
