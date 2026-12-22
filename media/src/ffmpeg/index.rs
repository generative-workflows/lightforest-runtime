use std::ops::Range;

use super::Decoder;
use crate::Result;

/// Presentation order and seek hints. No native or packed pictures are retained.
pub struct FrameIndex {
    ticks: Vec<Option<i64>>,
    timestamps: Option<Vec<Range<f64>>>,
    keyframes: Vec<usize>,
}

impl FrameIndex {
    pub fn scan<R>(decoder: &mut Decoder<R>) -> Result<Self> {
        // Count pictures, including delayed ones. Packets do not always
        // correspond one-to-one with pictures.
        decoder.seek(decoder.input().start())?;
        let mut ticks = Vec::new();
        let mut keyframes = Vec::new();
        let mut last_duration = 0;
        while let Some(frame) = decoder.next()? {
            if frame.is_keyframe() {
                keyframes.push(ticks.len());
            }
            ticks.push(frame.timestamp());
            last_duration = frame.raw().duration;
        }
        let timestamps = intervals(decoder, &ticks, last_duration);
        decoder.seek(decoder.input().start())?;
        Ok(Self {
            ticks,
            timestamps,
            keyframes,
        })
    }

    pub fn len(&self) -> usize {
        self.ticks.len()
    }

    pub fn timestamps(&self) -> Option<&[Range<f64>]> {
        self.timestamps.as_deref()
    }

    /// A seek can skip work only if there is a new keyframe between the
    /// cursor and the request. Inside a group, continue decoding forward.
    pub fn seek_target(&self, next: usize, index: usize) -> Option<i64> {
        if index == next {
            return None;
        }
        self.timestamps.as_ref()?;
        if index >= next {
            let end = self.keyframes.partition_point(|&key| key <= index);
            if end == 0 || self.keyframes[end - 1] <= next {
                return None;
            }
        }
        self.ticks[index]
    }
}

fn intervals<R>(
    decoder: &Decoder<R>,
    ticks: &[Option<i64>],
    last_duration: i64,
) -> Option<Vec<Range<f64>>> {
    let input = decoder.input();
    let last = (*ticks.last()?)?;
    let mut end = if last_duration > 0 {
        input.relative(last.checked_add(last_duration)?)
    } else {
        input.duration()?
    };
    let mut result = Vec::with_capacity(ticks.len());
    for &tick in ticks.iter().rev() {
        let start = input.relative(tick?);
        if start >= end {
            return None;
        }
        result.push(start..end);
        end = start;
    }
    result.reverse();
    Some(result)
}
