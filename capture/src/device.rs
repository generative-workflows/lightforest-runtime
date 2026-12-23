use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, OnceLock};
use std::thread;

use tokio::sync::Notify;
use tokio::sync::oneshot::{self, Sender};

use crate::{Error, Result};

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub is_default: bool,
}

/// Enumeration and opening may block or prompt for permission. The opening
/// thread can keep ownership of a thread-affine device after returning a reader.
pub async fn spawn<T: Send + 'static>(
    name: &str,
    work: impl FnOnce(Sender<Result<T>>) + Send + 'static,
) -> Result<T> {
    let (tx, rx) = oneshot::channel();
    thread::Builder::new()
        .name(name.to_owned())
        .spawn(move || work(tx))
        .map_err(Error::device)?;
    rx.await
        .map_err(|_| Error::device("device worker exited"))?
}

/// Can interrupt a pending read without borrowing the reader or keeping the device alive.
#[derive(Clone)]
pub struct CloseHandle(Arc<Session>);

impl CloseHandle {
    pub fn close(&self) {
        self.0.close();
    }
}

/// A device can end independently of its single reader. A disconnect lets
/// the reader drain queued data, whereas explicit closure interrupts it.
pub struct Session {
    ready: Notify,
    closed: AtomicBool,
    failure: OnceLock<Error>,
    stop: Option<SyncSender<()>>,
}

impl Session {
    pub fn new(stop: Option<SyncSender<()>>) -> Arc<Self> {
        Arc::new(Self {
            ready: Notify::new(),
            closed: AtomicBool::new(false),
            failure: OnceLock::new(),
            stop,
        })
    }

    pub fn close_handle(self: &Arc<Self>) -> CloseHandle {
        CloseHandle(self.clone())
    }

    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.stop();
    }

    fn stop(&self) {
        if let Some(stop) = &self.stop {
            let _ = stop.try_send(());
        }
        self.wake();
    }

    pub fn check(&self) -> Result<()> {
        if self.closed.load(Ordering::Acquire) {
            Err(Error::Closed)
        } else {
            Ok(())
        }
    }

    pub fn check_input(&self) -> Result<()> {
        self.check()?;
        self.failure.get().map_or(Ok(()), |e| Err(e.clone()))
    }

    pub fn fail(&self, error: Error) {
        if self.failure.set(error).is_ok() {
            self.stop();
        }
    }

    pub fn empty<T>(&self) -> Result<Option<T>> {
        self.check_input()?;
        Ok(None)
    }

    pub fn wake(&self) {
        self.ready.notify_one();
    }

    pub async fn wait(&self) {
        self.ready.notified().await;
    }
}
