use std::cell::Cell;
use std::future::poll_fn;
use std::pin::pin;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use mlua::thread::ThreadTriggers;
use mlua::{Error, InterruptHandle, Lua, Result};
use tokio::runtime::Handle;
use tokio::sync::watch;

pub struct Interrupt {
    handle: InterruptHandle,
    interrupted: Rc<Cell<bool>>,
    expired: Arc<AtomicBool>,
    clock: Option<watch::Sender<Option<Instant>>>,
}

impl Interrupt {
    pub fn install(lua: &Lua, limit: Option<(&Handle, Duration)>) -> Self {
        let interrupted = Rc::new(Cell::new(false));
        let handle = lua.set_interrupt_oneshot({
            let interrupted = interrupted.clone();
            move |lua| {
                interrupted.set(true);
                // A protected call can catch a Luau error. Keep interrupting at
                // subsequent safepoints until control returns to the host.
                lua.set_interrupt(|_| Err(Error::runtime("instance interrupted")));
                Err(Error::runtime("instance interrupted"))
            }
        });
        let expired = Arc::new(AtomicBool::new(false));
        let clock = limit.map(|(executor, duration)| {
            let (tx, rx) = watch::channel(None);
            executor.spawn(watchdog(rx, duration, handle.clone(), expired.clone()));
            tx
        });
        Self {
            handle,
            interrupted,
            expired,
            clock,
        }
    }

    // Install only after init.luau returns. During initialization explicitly
    // resumed coroutines also have the main thread as their caller.
    pub fn start_scheduling(&self, lua: &Lua) {
        if let Some(timer) = self.clock.clone() {
            // One scheduler poll can resume several ready tasks. A nested
            // coroutine.resume or task.spawn still uses its caller's budget.
            let main = lua.current_thread();

            lua.set_thread_event_callback(ThreadTriggers::ON_RESUME, move |lua, _| {
                if lua.current_thread() == main && timer.borrow().is_some() {
                    timer.send_replace(Some(Instant::now()));
                }
                Ok(())
            });
        }
    }

    pub fn handle(&self) -> InterruptHandle {
        self.handle.clone()
    }

    fn check(&self) -> Result<()> {
        if self.expired.load(Ordering::Acquire) {
            Err(Error::runtime("instance execution limit exceeded"))
        } else if self.interrupted.get() {
            Err(Error::runtime("instance interrupted"))
        } else {
            Ok(())
        }
    }

    pub async fn drive<T>(&self, future: impl Future<Output = Result<T>>) -> Result<T> {
        let mut future = pin!(future);
        poll_fn(|cx| self.enter(|| future.as_mut().poll(cx))?).await
    }

    // Time synchronous execution only. Between polls the host may be idle
    // or waiting for I/O for arbitrarily long periods.
    pub fn enter<T>(&self, run: impl FnOnce() -> T) -> Result<T> {
        self.check()?;
        if let Some(clock) = &self.clock {
            clock.send_replace(Some(Instant::now()));
        }
        let result = run();
        if let Some(clock) = &self.clock {
            clock.send_replace(None);
        }
        self.check()?;
        Ok(result)
    }
}

async fn watchdog(
    mut clock: watch::Receiver<Option<Instant>>,
    limit: Duration,
    handle: InterruptHandle,
    expired: Arc<AtomicBool>,
) {
    loop {
        let start = *clock.borrow_and_update();
        if let Some(start) = start {
            tokio::select! {
                changed = clock.changed() => {
                    if changed.is_err() {
                        return;
                    }
                }
                _ = tokio::time::sleep(limit.saturating_sub(start.elapsed())) => {
                    // Hold the read guard through arm so an old deadline cannot
                    // interrupt the next turn after the VM has yielded.
                    let current = clock.borrow();
                    if *current == Some(start) {
                        expired.store(true, Ordering::Release);
                        handle.arm();
                        return;
                    }
                }
            }
        } else if clock.changed().await.is_err() {
            return;
        }
    }
}
