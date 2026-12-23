use std::sync::mpsc::SyncSender;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use crossbeam_queue::ArrayQueue;
use lightforest_media::Audio;
use tokio::sync::oneshot::{self, Receiver, Sender};

use super::{AudioFormat, BufferedAudioStream, buffered};
use crate::device::Session;
use crate::{CloseHandle, Error, Result};

/// Position and timestamp of the first sample in this read.
pub struct CapturedAudio {
    pub audio: Audio,
    pub first_sample: u64,
    pub timestamp: Instant,
}

pub struct Sample {
    position: u64,
    value: f32,
}

pub type Samples = Arc<ArrayQueue<Sample>>;

pub fn queue(format: AudioFormat, capacity: usize) -> Result<Samples> {
    let len = capacity
        .checked_mul(usize::from(format.channels))
        .ok_or(Error::InvalidSize)?;
    if !(1..=4_194_304).contains(&len) {
        return Err(Error::InvalidSize);
    }
    Ok(Arc::new(ArrayQueue::new(len)))
}

/// Native producer. Convert directly into the ring in the audio callback.
pub struct AudioInput {
    session: Arc<Session>,
    format: AudioFormat,
    samples: Samples,
    replacement: Receiver<Samples>,
    origin: Arc<OnceLock<Instant>>,
    position: u64,
}

impl AudioInput {
    /// Timestamp is the capture instant of the first interleaved sample.
    pub fn push(
        &mut self,
        input: impl ExactSizeIterator<Item = f32>,
        timestamp: Instant,
    ) -> Result<()> {
        self.session.check_input()?;
        if !input
            .len()
            .is_multiple_of(usize::from(self.format.channels))
        {
            return Err(Error::InvalidSize);
        }
        if input.len() == 0 {
            return Ok(());
        }
        self.origin.get_or_init(|| timestamp);
        // Change queues only between complete device callbacks.
        if let Ok(samples) = self.replacement.try_recv() {
            self.samples = samples;
        }
        for value in input {
            self.samples.force_push(Sample {
                position: self.position,
                value,
            });
            self.position += 1;
        }
        self.session.wake();
        Ok(())
    }

    pub fn fail(&self, error: Error) {
        self.session.fail(error);
    }
}

impl Drop for AudioInput {
    fn drop(&mut self) {
        self.fail(Error::Closed);
    }
}

pub struct AudioStream {
    reader: Reader,
    replacement: Sender<Samples>,
}

impl AudioStream {
    /// The native handoff can satisfy a read of up to one second.
    pub fn channel(format: AudioFormat) -> Result<(AudioInput, Self)> {
        Self::new(format, None)
    }

    fn new(format: AudioFormat, stop: Option<SyncSender<()>>) -> Result<(AudioInput, Self)> {
        if format.channels == 0 || format.sample_rate == 0 {
            return Err(Error::UnsupportedFormat);
        }
        let samples = queue(format, format.sample_rate as usize)?;
        let session = Session::new(stop);
        let origin = Arc::new(OnceLock::new());
        let (send, receive) = oneshot::channel();
        let input = AudioInput {
            session: session.clone(),
            format,
            position: 0,
            samples: samples.clone(),
            origin: origin.clone(),
            replacement: receive,
        };
        let reader = Reader {
            session,
            format,
            samples,
            origin,
        };
        Ok((
            input,
            Self {
                reader,
                replacement: send,
            },
        ))
    }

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

    /// Start a fresh queue, preserving capture time and absolute sample position.
    pub fn buffered(self, capacity: usize) -> Result<BufferedAudioStream> {
        buffered::start(self.reader, self.replacement, capacity)
    }
}

pub struct Reader {
    pub session: Arc<Session>,
    pub format: AudioFormat,
    pub samples: Samples,
    pub origin: Arc<OnceLock<Instant>>,
}

impl Reader {
    pub fn try_read(&mut self, count: usize) -> Result<Option<CapturedAudio>> {
        self.session.check()?;
        let format = self.format;
        let channels = usize::from(format.channels);
        let queue = &self.samples;
        if count == 0 || count > queue.capacity() / channels {
            return Err(Error::InvalidSize);
        }
        let total = count * channels;
        if queue.len() < total {
            return self.session.empty();
        }
        let mut samples = Vec::with_capacity(total);
        let mut first = 0;
        // Overflow can race a read. Never splice disjoint samples or swap stereo channels.
        for i in 0..total {
            let next = queue.pop().ok_or(Error::Overrun)?;
            if i == 0 {
                first = next.position;
            }
            if next.position != first + i as u64 || !first.is_multiple_of(channels as u64) {
                return Err(Error::Overrun);
            }
            samples.push(next.value);
        }
        let first_sample = first / channels as u64;
        let origin = self
            .origin
            .get()
            .expect("samples are published after the clock starts");
        let timestamp = origin
            .checked_add(Duration::from_secs_f64(
                first_sample as f64 / f64::from(format.sample_rate),
            ))
            .ok_or(Error::Overrun)?;
        let audio =
            Audio::new(samples, format.sample_rate, format.channels).map_err(Error::device)?;
        Ok(Some(CapturedAudio {
            audio,
            first_sample,
            timestamp,
        }))
    }

    pub async fn read(&mut self, count: usize) -> Result<CapturedAudio> {
        loop {
            if let Some(samples) = self.try_read(count)? {
                return Ok(samples);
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

pub fn native_channel(
    format: AudioFormat,
    stop: SyncSender<()>,
) -> Result<(AudioInput, AudioStream)> {
    AudioStream::new(format, Some(stop))
}

pub fn on_error(stream: &AudioStream) -> impl Fn(Error) + Send + use<> {
    let session = stream.reader.session.clone();
    move |error| session.fail(error)
}
