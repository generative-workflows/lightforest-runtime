use std::ops::Range;

use crate::{AudioFrame, Error, Image, RationalTime, audio, error};

/// A decoded image and its timing on the presentation timeline.
pub struct VideoFrame {
    pub image: Image,
    pub timestamp: RationalTime,
    pub duration: Option<RationalTime>,
}

impl VideoFrame {
    pub fn try_clone(&self) -> Result<Self, Error> {
        Ok(Self {
            image: self.image.try_clone()?,
            timestamp: self.timestamp,
            duration: self.duration,
        })
    }
}

/// The frame timestamps and duration do not describe a valid video timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct InvalidTimeline(&'static str);

/// Presentation order. A frame remains on screen until its successor or the end.
pub struct VideoBuffer {
    frames: Vec<VideoFrame>,
    audio: Option<AudioFrame>,
    duration: RationalTime,
}

impl VideoBuffer {
    pub fn new(frames: Vec<VideoFrame>, duration: RationalTime) -> Result<Self, InvalidTimeline> {
        if frames.is_empty() {
            if duration != RationalTime::ZERO {
                return Err(InvalidTimeline("empty video with nonzero duration"));
            }
        } else {
            if frames[0].timestamp != RationalTime::ZERO {
                return Err(InvalidTimeline("first frame must start at zero"));
            }
            if frames
                .windows(2)
                .any(|pair| pair[0].timestamp >= pair[1].timestamp)
            {
                return Err(InvalidTimeline("timestamps must be strictly increasing"));
            }
            if frames[frames.len() - 1].timestamp >= duration {
                return Err(InvalidTimeline("last frame must start before the end"));
            }
        }
        Ok(Self {
            frames,
            audio: None,
            duration,
        })
    }

    pub fn frames(&self) -> &[VideoFrame] {
        &self.frames
    }

    /// The first audio sample can start later than the picture.
    pub fn audio(&self) -> Option<&AudioFrame> {
        self.audio.as_ref()
    }

    /// Take just the picture track, dropping any audio.
    pub fn into_frames(self) -> Vec<VideoFrame> {
        self.frames
    }
    pub fn duration(&self) -> RationalTime {
        self.duration
    }

    pub fn frame_at(&self, time: RationalTime) -> Option<&VideoFrame> {
        if time >= self.duration {
            return None;
        }
        let end = self.frames.partition_point(|frame| frame.timestamp <= time);
        end.checked_sub(1).map(|index| &self.frames[index])
    }

    /// Retain the frames visible in a half-open range and rebase time to zero.
    pub fn slice(&self, range: Range<RationalTime>) -> Result<Self, Error> {
        if range.start < RationalTime::ZERO || range.end > self.duration || range.is_empty() {
            return Err(error::OUT_OF_RANGE);
        }
        let first = self
            .frames
            .partition_point(|frame| frame.timestamp <= range.start)
            - 1;
        let end = self
            .frames
            .partition_point(|frame| frame.timestamp < range.end);
        let frames = self.frames[first..end]
            .iter()
            .map(VideoFrame::try_clone)
            .collect::<Result<_, _>>()?;
        let audio = match &self.audio {
            Some(frame) => audio::slice(frame, range.clone())?,
            None => None,
        };
        Ok(with_audio(clip(frames, range)?, audio))
    }
}

pub fn with_audio(mut video: VideoBuffer, audio: Option<AudioFrame>) -> VideoBuffer {
    video.audio = audio;
    video
}

pub fn clip(mut frames: Vec<VideoFrame>, range: Range<RationalTime>) -> Result<VideoBuffer, Error> {
    let mut end = range.end;
    for frame in frames.iter_mut().rev() {
        let start = frame.timestamp.max(range.start);
        frame.duration = Some(end.checked_sub(start).ok_or(error::OUT_OF_RANGE)?);
        frame.timestamp = start.checked_sub(range.start).ok_or(error::OUT_OF_RANGE)?;
        end = start;
    }
    VideoBuffer::new(
        frames,
        range
            .end
            .checked_sub(range.start)
            .ok_or(error::OUT_OF_RANGE)?,
    )
    .map_err(|e| error::invalid_data(e.0))
}
