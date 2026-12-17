use crate::scheduler;
use mlua::{Error, MultiValue, Result, Thread};
use std::sync::mpsc;

/// A handle to one coroutine. Dropping it detaches the task.
///
/// [`Task::join`] and [`crate::Scheduler::drive`] share one result. Cancellation
/// remains available while another coroutine is waiting for that result.
pub struct Task {
    thread: Thread,
    id: ThreadId,
    detached: mpsc::Sender<ThreadId>,
}

/// The registration and the handle both keep the thread alive. Detachments
/// are drained before registering a new thread which could reuse its address.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub struct ThreadId(usize);

impl From<&Thread> for ThreadId {
    fn from(thread: &Thread) -> Self {
        Self(thread.to_pointer() as usize)
    }
}

impl Task {
    fn check_suspended(&self) -> Result<()> {
        if self.thread.is_running() || self.thread.is_normal() {
            return Err(Error::runtime("cannot join or cancel a running task"));
        }
        Ok(())
    }

    /// Close a suspended coroutine and signal its pending native operation.
    /// Cancelling a finished or previously cancelled task has no effect.
    /// Returns an error for the current task or one of its running ancestors.
    /// Cancellation cannot roll back side effects or preempt synchronous code.
    pub fn cancel(&self) -> Result<()> {
        let Some(lua) = self.thread.weak_lua().try_upgrade() else {
            return Ok(());
        };
        self.check_suspended()?;
        if self.thread.is_resumable() {
            scheduler::cancel(&lua, &self.thread)?;
        }
        Ok(())
    }

    /// Wait for this task without driving the scheduler.
    ///
    /// Another coroutine or the host must drive it. The first poll claims
    /// the result even if the join future is later dropped. Returns an error
    /// on a second join, a self/ancestor join, cancellation, or task failure.
    pub async fn join(&self) -> Result<MultiValue> {
        let lua = self.thread.weak_lua().try_upgrade().ok_or_else(cancelled)?;
        self.check_suspended()?;
        let receive = scheduler::claim(&lua, self.id)?;
        // A join future can itself live in this VM.
        drop(lua);
        receive.await.map_err(|_| cancelled())?
    }
}

impl Drop for Task {
    fn drop(&mut self) {
        // Luau may be collecting userdata. No VM access is legal here.
        let _ = self.detached.send(self.id);
    }
}

pub fn cancelled() -> Error {
    Error::runtime("task cancelled")
}

pub fn new(thread: Thread, detached: mpsc::Sender<ThreadId>) -> Task {
    Task {
        id: ThreadId::from(&thread),
        thread,
        detached,
    }
}

pub fn thread(task: &Task) -> &Thread {
    &task.thread
}
