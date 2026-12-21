use std::collections::VecDeque;
use std::fs::File;
use std::ops::Range;

use super::buffer::{self, VideoBuffer, VideoFrame};
use crate::ffmpeg::{Decoder, Track};
use crate::{Error, RationalTime, error, image};

/// An independent cursor over native frames in presentation order.
pub struct VideoReader<'a> {
    decoder: Decoder<'a>,
    // Seeking between timestamps needs the visible frame and its successor.
    buffered: VecDeque<VideoFrame>,
    duration: Option<RationalTime>,
}

pub fn open(file: &File, duration: Option<RationalTime>) -> Result<VideoReader<'_>, Error> {
    Ok(VideoReader {
        decoder: Decoder::open(file, Track::Video)?,
        buffered: VecDeque::with_capacity(2),
        duration,
    })
}

impl VideoReader<'_> {
    fn peek(&mut self, index: usize) -> Result<Option<&VideoFrame>, Error> {
        while self.buffered.len() <= index {
            let Some(decoded) = self.decoder.next()? else {
                return Ok(None);
            };
            self.buffered.push_back(VideoFrame {
                image: image::from_frame(decoded.frame)?,
                timestamp: decoded
                    .timestamp
                    .ok_or(error::invalid_data("missing video timestamp"))?,
                duration: decoded.duration,
            });
        }
        Ok(self.buffered.get(index))
    }

    /// Position the reader on the frame visible at the requested time.
    pub fn seek(&mut self, time: RationalTime) -> Result<(), Error> {
        if time < RationalTime::ZERO || self.duration.is_some_and(|end| time >= end) {
            return Err(error::OUT_OF_RANGE);
        }
        self.buffered.clear();
        self.decoder.seek(time)?;
        loop {
            let frame = self.peek(0)?.ok_or(error::OUT_OF_RANGE)?;
            if frame.timestamp > time {
                return Err(error::OUT_OF_RANGE);
            }
            if frame.timestamp == time {
                return Ok(());
            }
            let (start, length) = (frame.timestamp, frame.duration);
            match self.peek(1)? {
                Some(next) if next.timestamp <= time => {
                    self.buffered.pop_front();
                }
                Some(_) => return Ok(()),
                None => {
                    if self.duration.is_none()
                        && let Some(length) = length
                        && time >= start.checked_add(length).ok_or(error::OUT_OF_RANGE)?
                    {
                        return Err(error::OUT_OF_RANGE);
                    }
                    return Ok(());
                }
            }
        }
    }

    /// Decode the frames visible in a half-open range, starting the clip at zero.
    pub fn read_range(&mut self, range: Range<RationalTime>) -> Result<VideoBuffer, Error> {
        if range.is_empty() || self.duration.is_some_and(|end| range.end > end) {
            return Err(error::OUT_OF_RANGE);
        }
        self.seek(range.start)?;
        let mut frames = Vec::new();
        while self
            .peek(0)?
            .is_some_and(|frame| frame.timestamp < range.end)
        {
            frames.push(
                self.buffered
                    .pop_front()
                    .expect("peek found the front frame"),
            );
        }
        buffer::clip(frames, range)
    }

    fn next_frame(&mut self) -> Result<Option<VideoFrame>, Error> {
        let Some(frame) = self.peek(0)? else {
            return Ok(None);
        };
        let mut duration = frame.duration;
        if duration.is_none() {
            let start = frame.timestamp;
            let end = self.peek(1)?.map(|f| f.timestamp).or(self.duration);
            if let Some(end) = end.filter(|&end| end > start) {
                duration = Some(end.checked_sub(start).ok_or(error::OUT_OF_RANGE)?);
            }
        }
        let mut frame = self
            .buffered
            .pop_front()
            .expect("peek found the front frame");
        frame.duration = duration;
        Ok(Some(frame))
    }
}

impl Iterator for VideoReader<'_> {
    type Item = Result<VideoFrame, Error>;
    fn next(&mut self) -> Option<Self::Item> {
        self.next_frame().transpose()
    }
}
