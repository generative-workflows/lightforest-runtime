use std::sync::Arc;
use std::time::Instant;

use crossbeam_queue::ArrayQueue;
use lightforest_media::Image;
use tokio::sync::oneshot::{self, Receiver, Sender};

use super::{BufferedVideoStream, VideoFormat, buffered};
use crate::device::Session;
use crate::{CloseHandle, Error, Result};

#[derive(Debug)]
pub struct VideoFrame {
    pub image: Image,
    pub timestamp: Instant,
    /// One-based, assigned before eviction.
    pub sequence: u64,
}

pub type Frames = Arc<ArrayQueue<VideoFrame>>;

/// Native producer. Dropping it ends the stream once pending frames are read.
pub struct VideoInput {
    session: Arc<Session>,
    format: VideoFormat,
    sequence: u64,
    frames: Frames,
    replacement: Receiver<Frames>,
}

impl VideoInput {
    pub fn push(&mut self, image: Image, timestamp: Instant) -> Result<()> {
        self.session.check_input()?;
        if image.width() != self.format.width || image.height() != self.format.height {
            return Err(Error::UnsupportedFormat);
        }
        // The acquisition thread writes straight into the reader's chosen queue.
        if let Ok(frames) = self.replacement.try_recv() {
            self.frames = frames;
        }
        self.sequence += 1;
        self.frames.force_push(VideoFrame {
            image,
            timestamp,
            sequence: self.sequence,
        });
        self.session.wake();
        Ok(())
    }

    pub fn fail(&self, error: Error) {
        self.session.fail(error);
    }
}

impl Drop for VideoInput {
    fn drop(&mut self) {
        self.fail(Error::Closed);
    }
}

/// The raw handoff retains only the latest frame.
pub struct VideoStream {
    reader: Reader,
    replacement: Sender<Frames>,
}

impl VideoStream {
    pub fn channel(format: VideoFormat) -> Result<(VideoInput, Self)> {
        if format.width == 0 || format.height == 0 || format.fps == 0 {
            return Err(Error::UnsupportedFormat);
        }
        let session = Session::new(None);
        let frames = Arc::new(ArrayQueue::new(1));
        let (send, receive) = oneshot::channel();
        Ok((
            VideoInput {
                session: session.clone(),
                format,
                sequence: 0,
                frames: frames.clone(),
                replacement: receive,
            },
            Self {
                reader: Reader {
                    session,
                    frames,
                    format,
                },
                replacement: send,
            },
        ))
    }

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

    /// Start a fresh queue. Only a raw stream owns the right to replace the handoff.
    pub fn buffered(self, capacity: usize) -> Result<BufferedVideoStream> {
        buffered::start(self.reader, self.replacement, capacity)
    }
}

pub struct Reader {
    pub session: Arc<Session>,
    pub format: VideoFormat,
    pub frames: Frames,
}

impl Reader {
    pub fn try_read(&mut self) -> Result<Option<VideoFrame>> {
        self.session.check()?;
        match self.frames.pop() {
            Some(frame) => Ok(Some(frame)),
            None => self.session.empty(),
        }
    }

    pub async fn read(&mut self) -> Result<VideoFrame> {
        loop {
            if let Some(frame) = self.try_read()? {
                return Ok(frame);
            }
            self.session.wait().await;
        }
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        self.session.close();
    }
}
