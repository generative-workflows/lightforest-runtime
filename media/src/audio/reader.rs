use std::io::{Read, Seek};

use crate::ffmpeg::{Decoder, Io, Track, interleaved};
use crate::{Audio, Result, error};

/// Decode the default audio track into a single interleaved buffer.
pub fn decode(source: impl Read + Seek) -> Result<Audio> {
    AudioReader::new(source)?.read_to_end()
}

/// A cursor over interleaved audio. Counts are in sample frames.
pub struct AudioReader<R> {
    decoder: Decoder<R>,
    rate: u32,
    channels: u16,
    start: f64,
    timestamp: Option<f64>,
    block: Vec<f32>,
    offset: usize,
    position: u64,
}

impl<R: Read> AudioReader<R> {
    /// Decode a forward-only source.
    pub fn stream(source: R) -> Result<AudioReader<impl Read>> {
        Self::open(Io::stream(source)?)
    }

    fn open(source: Io<R>) -> Result<Self> {
        let decoder = Decoder::open(source, Track::Audio)?;
        let params = decoder.input().parameters();
        let rate = u32::try_from(params.sample_rate).unwrap_or(0);
        let channels = u16::try_from(params.ch_layout.nb_channels).unwrap_or(0);
        if rate == 0 || channels == 0 {
            return Err(error::invalid_data("invalid audio format"));
        }
        let input = decoder.input();
        let start = input.seconds(input.start()) - input.origin();
        Ok(Self {
            decoder,
            rate,
            channels,
            start,
            timestamp: None,
            block: Vec::new(),
            offset: 0,
            position: 0,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        self.rate
    }

    pub fn channels(&self) -> u16 {
        self.channels
    }

    pub fn duration(&self) -> Option<f64> {
        self.decoder.input().duration()
    }

    /// Time of the first sample of the last nonempty read. A soundtrack
    /// can begin before or after the first picture.
    pub fn timestamp(&self) -> Option<f64> {
        self.timestamp
    }

    fn refill(&mut self) -> Result<bool> {
        let Some(frame) = self.decoder.next()? else {
            return Ok(false);
        };
        self.block = interleaved(frame, self.rate, self.channels)?;
        self.offset = 0;
        Ok(true)
    }

    /// Return up to `frames` sample frames. A short read indicates EOF.
    pub fn read(&mut self, frames: usize) -> Result<Audio> {
        let channels = usize::from(self.channels);
        let mut data = Vec::new();
        let mut remaining = frames;
        while remaining > 0 {
            if self.offset == self.block.len() && !self.refill()? {
                break;
            }
            let take = remaining.min((self.block.len() - self.offset) / channels);
            let end = self.offset + take * channels;
            data.extend_from_slice(&self.block[self.offset..end]);
            self.offset = end;
            remaining -= take;
        }
        if !data.is_empty() {
            self.timestamp = Some(self.start + self.position as f64 / f64::from(self.rate));
            self.position = self
                .position
                .checked_add((frames - remaining) as u64)
                .ok_or(error::OUT_OF_RANGE)?;
        }
        Audio::new(data, self.rate, self.channels)
    }

    /// Read all remaining samples, including any partially consumed block.
    pub fn read_to_end(&mut self) -> Result<Audio> {
        self.read(usize::MAX)
    }
}

impl<R: Read + Seek> AudioReader<R> {
    pub fn new(source: R) -> Result<Self> {
        Self::open(Io::reader(source)?)
    }

    /// Seek on the media clock, to the first sample at or after `seconds`.
    pub fn seek(&mut self, seconds: f64) -> Result<()> {
        if !seconds.is_finite() || seconds < self.start.min(0.0) {
            return Err(error::OUT_OF_RANGE);
        }
        let exact = (seconds - self.start).max(0.) * f64::from(self.rate);
        let mut frame = exact.floor() as u64;
        if self.start + frame as f64 / f64::from(self.rate) < seconds {
            frame = frame.checked_add(1).ok_or(error::OUT_OF_RANGE)?;
        }
        self.seek_frame(frame)
    }

    /// Seek by sample frame relative to the first sample of this track.
    pub fn seek_frame(&mut self, frame: u64) -> Result<()> {
        let rate = f64::from(self.rate);
        let time = frame as f64 / rate;
        if self.duration().is_some_and(|end| time >= end) {
            return Err(error::OUT_OF_RANGE);
        }
        // Decode a little before the target for codecs with preroll.
        let ticks = self.decoder.input().target((time - 1.0).max(0.0))?;
        self.decoder.seek(ticks)?;
        self.block.clear();
        self.offset = 0;
        self.timestamp = None;
        let mut position = None;
        while let Some(block) = self.decoder.next()? {
            let first = match position {
                Some(start) => start,
                None => match block.timestamp() {
                    Some(ticks) => (self.decoder.input().relative(ticks) * rate).round() as u64,
                    None if ticks == self.decoder.input().start() => 0,
                    None => return Err(error::unsupported("audio has no seek timestamps")),
                },
            };
            let end = first
                .checked_add(block.raw().nb_samples as u64)
                .ok_or(error::OUT_OF_RANGE)?;
            if frame < end {
                let skip = frame.checked_sub(first).ok_or(error::OUT_OF_RANGE)?;
                self.block = interleaved(block, self.rate, self.channels)?;
                self.offset = skip as usize * usize::from(self.channels);
                self.position = frame;
                return Ok(());
            }
            position = Some(end);
        }
        Err(error::OUT_OF_RANGE)
    }
}
