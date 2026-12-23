use std::sync::Arc;

use crossbeam_queue::ArrayQueue;
use tokio::sync::oneshot::Sender;

use super::stream::{Frames, Reader};
use super::{VideoFormat, VideoFrame};
use crate::{CloseHandle, Error, Result};

/// Retains the newest frames up to the requested capacity.
pub struct BufferedVideoStream {
    reader: Reader,
}

pub fn start(
    mut reader: Reader,
    replacement: Sender<Frames>,
    capacity: usize,
) -> Result<BufferedVideoStream> {
    if !(1..=65_536).contains(&capacity) {
        return Err(Error::InvalidSize);
    }
    reader.session.check_input()?;
    let frames = Arc::new(ArrayQueue::new(capacity));
    replacement
        .send(frames.clone())
        .map_err(|_| Error::Closed)?;
    reader.frames = frames;
    Ok(BufferedVideoStream { reader })
}

impl BufferedVideoStream {
    pub fn format(&self) -> VideoFormat {
        self.reader.format
    }

    pub fn close_handle(&self) -> CloseHandle {
        self.reader.session.close_handle()
    }

    pub fn close(&self) {
        self.reader.session.close();
    }

    pub fn try_read(&mut self) -> Result<Option<VideoFrame>> {
        self.reader.try_read()
    }

    pub async fn read(&mut self) -> Result<VideoFrame> {
        self.reader.read().await
    }

    /// Bound work by the backlog when the first frame arrives.
    pub async fn read_latest(&mut self) -> Result<VideoFrame> {
        let mut frame = self.reader.read().await?;
        for _ in 0..self.reader.frames.len() {
            if let Some(newer) = self.reader.try_read()? {
                frame = newer;
            }
        }
        Ok(frame)
    }
}
