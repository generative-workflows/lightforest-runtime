use tokio::sync::oneshot::Sender;

use super::stream::{Reader, Samples, queue};
use super::{AudioFormat, CapturedAudio};
use crate::{CloseHandle, Error, Result};

/// A bounded ring of interleaved samples. Capacity and read sizes are per channel.
pub struct BufferedAudioStream {
    reader: Reader,
}

pub fn start(
    mut reader: Reader,
    replacement: Sender<Samples>,
    capacity: usize,
) -> Result<BufferedAudioStream> {
    reader.session.check_input()?;
    let samples = queue(reader.format, capacity)?;
    replacement
        .send(samples.clone())
        .map_err(|_| Error::Closed)?;
    reader.samples = samples;
    Ok(BufferedAudioStream { reader })
}

impl BufferedAudioStream {
    pub fn format(&self) -> AudioFormat {
        self.reader.format
    }

    pub fn close_handle(&self) -> CloseHandle {
        self.reader.session.close_handle()
    }

    pub fn close(&self) {
        self.reader.session.close();
    }

    pub fn try_read(&mut self, count: usize) -> Result<Option<CapturedAudio>> {
        self.reader.try_read(count)
    }

    pub async fn read(&mut self, count: usize) -> Result<CapturedAudio> {
        self.reader.read(count).await
    }
}
