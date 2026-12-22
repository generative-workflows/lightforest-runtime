use std::collections::VecDeque;
use std::io::{Read, Seek};

use super::{IndexedVideo, indexed};
use crate::ffmpeg::{Decoder, Frame, Io, Track, decode_image};
use crate::{Image, Result, Video, error};

/// Decode all pictures in presentation order.
pub fn decode(source: impl Read + Seek) -> Result<Video> {
    VideoReader::new(source)?.collect()
}

/// A sequential decoder. Reading and time-based seeking do not build a frame index.
pub struct VideoReader<R> {
    decoder: Decoder<R>,
    // Seeking between frames reads one picture ahead.
    pending: VecDeque<Frame>,
    timestamp: Option<f64>,
}

pub fn from_decoder<R>(decoder: Decoder<R>) -> VideoReader<R> {
    VideoReader {
        decoder,
        pending: VecDeque::new(),
        timestamp: None,
    }
}

impl<R: Read> VideoReader<R> {
    /// Decode a forward-only source. The container must support streaming.
    pub fn stream(source: R) -> Result<VideoReader<impl Read>> {
        Self::open(Io::stream(source)?)
    }

    fn open(source: Io<R>) -> Result<Self> {
        let decoder = Decoder::open(source, Track::Video)?;
        let params = decoder.input().parameters();
        if params.width <= 0 || params.height <= 0 {
            return Err(error::invalid_data("missing video dimensions"));
        }
        Ok(from_decoder(decoder))
    }

    pub fn width(&self) -> u32 {
        self.decoder.input().parameters().width as u32
    }

    pub fn height(&self) -> u32 {
        self.decoder.input().parameters().height as u32
    }

    pub fn duration(&self) -> Option<f64> {
        self.decoder.input().duration()
    }

    pub fn avg_fps(&self) -> Option<f64> {
        self.decoder.input().avg_fps()
    }

    /// Start of the last image returned, in seconds from the first picture.
    /// Cleared on seek. May be absent for untimed sources.
    pub fn timestamp(&self) -> Option<f64> {
        self.timestamp
    }

    /// Read the next image, or None at end of stream.
    pub fn read(&mut self) -> Result<Option<Image>> {
        let frame = match self.pending.pop_front() {
            Some(frame) => frame,
            None => match self.decoder.next()? {
                Some(frame) => frame,
                None => return Ok(None),
            },
        };
        let timestamp = frame
            .timestamp()
            .map(|ticks| self.decoder.input().relative(ticks));
        let image = decode_image(frame)?;
        self.timestamp = timestamp;
        Ok(Some(image))
    }
}

impl<R: Read> Iterator for VideoReader<R> {
    type Item = Result<Image>;
    fn next(&mut self) -> Option<Self::Item> {
        self.read().transpose()
    }
}

impl<R: Read + Seek> VideoReader<R> {
    /// Open a seekable source at the start of its contents.
    pub fn new(source: R) -> Result<Self> {
        Self::open(Io::reader(source)?)
    }

    /// Scan the whole stream once to enable random access by frame number.
    pub fn into_indexed(self) -> Result<IndexedVideo<R>> {
        indexed::build(self.decoder)
    }

    /// Position the next read on the picture visible at this time in seconds.
    pub fn seek(&mut self, seconds: f64) -> Result<()> {
        if self.duration().is_some_and(|end| seconds >= end) {
            return Err(error::OUT_OF_RANGE);
        }
        let ticks = self.decoder.input().target(seconds)?;
        self.pending.clear();
        self.timestamp = None;
        self.decoder.seek(ticks)?;
        let mut current = self.decoder.next()?.ok_or(error::OUT_OF_RANGE)?;
        loop {
            let start = current
                .timestamp()
                .ok_or(error::unsupported("video has no timestamps"))?;
            let time = self.decoder.input().relative(start);
            if time > seconds {
                return Err(error::OUT_OF_RANGE);
            }
            if time == seconds {
                break;
            }
            let Some(next) = self.decoder.next()? else {
                let duration = current.raw().duration;
                if self.duration().is_none()
                    && duration > 0
                    && seconds >= time + self.decoder.input().seconds(duration)
                {
                    return Err(error::OUT_OF_RANGE);
                }
                break;
            };
            let next_start = next
                .timestamp()
                .ok_or(error::unsupported("video has no timestamps"))?;
            if self.decoder.input().relative(next_start) > seconds {
                self.pending.push_back(next);
                break;
            }
            current = next;
        }
        self.pending.push_front(current);
        Ok(())
    }
}
