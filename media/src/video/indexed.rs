use std::io::{Read, Seek};
use std::ops::Range;

use super::{Video, VideoReader, reader};
use crate::ffmpeg::{Decoder, FrameIndex, decode_image};
use crate::{Image, Result, error};

/// Random access by frame number. The index contains timing and seek positions,
/// so image storage is only needed for the requested pictures.
pub struct IndexedVideo<R> {
    decoder: Decoder<R>,
    index: FrameIndex,
    next: usize,
}

pub fn build<R: Read + Seek>(mut decoder: Decoder<R>) -> Result<IndexedVideo<R>> {
    let index = FrameIndex::scan(&mut decoder)?;
    Ok(IndexedVideo {
        decoder,
        index,
        next: 0,
    })
}

impl<R: Read + Seek> IndexedVideo<R> {
    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.len() == 0
    }

    pub fn width(&self) -> u32 {
        self.decoder.input().parameters().width as u32
    }

    pub fn height(&self) -> u32 {
        self.decoder.input().parameters().height as u32
    }

    pub fn avg_fps(&self) -> Option<f64> {
        self.decoder.input().avg_fps()
    }

    /// Half-open display intervals in seconds, if all boundaries are known.
    pub fn timestamps(&self) -> Option<&[Range<f64>]> {
        self.index.timestamps()
    }

    /// Return the reader at its current decoding position.
    pub fn into_reader(self) -> VideoReader<R> {
        reader::from_decoder(self.decoder)
    }

    /// Decode the picture at a zero-based index.
    pub fn frame(&mut self, index: usize) -> Result<Image> {
        if index >= self.len() {
            return Err(error::OUT_OF_RANGE);
        }
        if let Some(ticks) = self.index.seek_target(self.next, index) {
            self.decoder.seek(ticks)?;
            while let Some(frame) = self.decoder.next()? {
                match frame.timestamp() {
                    Some(time) if time < ticks => continue,
                    Some(time) if time == ticks => {
                        self.next = index + 1;
                        return decode_image(frame);
                    }
                    _ => break,
                }
            }
            // A coarse container index can overshoot. Fall back to counting
            // from the beginning if the target was not identifiable by time.
            self.next = self.len();
        }
        if index < self.next {
            self.decoder.seek(self.decoder.input().start())?;
            self.next = 0;
        }
        while self.next < index {
            self.decoder.next()?.ok_or(error::OUT_OF_RANGE)?;
            self.next += 1;
        }
        let frame = self.decoder.next()?.ok_or(error::OUT_OF_RANGE)?;
        self.next += 1;
        decode_image(frame)
    }

    /// Decode in presentation order, returning images in request order.
    /// Each distinct requested index is decoded once.
    pub fn batch(&mut self, indices: impl IntoIterator<Item = usize>) -> Result<Video> {
        let mut requests: Vec<_> = indices.into_iter().enumerate().collect();
        if requests.iter().any(|&(_, index)| index >= self.len()) {
            return Err(error::OUT_OF_RANGE);
        }
        requests.sort_unstable_by_key(|&(_, index)| index);
        let mut images = vec![None; requests.len()];
        let mut requests = requests.into_iter().peekable();
        while let Some((slot, index)) = requests.next() {
            let image = self.frame(index)?;
            while let Some((duplicate, _)) = requests.next_if(|&(_, i)| i == index) {
                images[duplicate] = Some(image.clone());
            }
            images[slot] = Some(image);
        }
        Ok(images
            .into_iter()
            .map(|img| img.expect("each request fills one unique slot"))
            .collect())
    }
}
