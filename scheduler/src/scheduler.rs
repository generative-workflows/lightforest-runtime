use crate::coroutine;
use crate::task::{self, Task, ThreadId};
use futures_channel::oneshot;
use futures_util::future::LocalBoxFuture;
use futures_util::stream::{FuturesUnordered, StreamExt};
use mlua::{Error, Function, Lua, MultiValue, Result, Thread, Value};
use std::collections::HashMap;
use std::future::poll_fn;
use std::sync::mpsc;
use std::task::{Context, Poll, Waker, ready};
use tokio_util::sync::CancellationToken;

type Pending = LocalBoxFuture<'static, (Thread, Option<Result<MultiValue>>)>;
type Receiver = oneshot::Receiver<Result<MultiValue>>;

#[derive(PartialEq)]
enum Phase {
    Running,
    Waiting,
    Yielded,
}

struct Registration {
    thread: Thread,
    token: CancellationToken,
    result: Option<oneshot::Sender<Result<MultiValue>>>,
    phase: Phase,
}

// Leave this slot in place after teardown. Removing an app-data entry
// would panic if the embedder held a borrow of any other entry.
struct Slot(Option<State>);

struct State {
    close: Function,
    root: CancellationToken,
    tasks: HashMap<ThreadId, Registration>,
    results: HashMap<ThreadId, Receiver>,
    submitted: Vec<Pending>,
    driver: Option<Waker>,
    detach: mpsc::Sender<ThreadId>,
    detached: mpsc::Receiver<ThreadId>,
}

// Luau can spawn more work during any resume. Keep borrows local, and
// release them before resuming, waking, closing or notifying a joiner.
fn with_state<T>(lua: &Lua, f: impl FnOnce(&mut State) -> T) -> Result<T> {
    let inactive = || Error::runtime("no active scheduler");
    let mut slot = lua.app_data_mut::<Slot>().ok_or_else(inactive)?;
    Ok(f(slot.0.as_mut().ok_or_else(inactive)?))
}

pub fn active(lua: &Lua) -> bool {
    lua.app_data_ref::<Slot>()
        .is_some_and(|slot| slot.0.is_some())
}

impl State {
    fn reap_detached(&mut self) {
        for key in self.detached.try_iter() {
            self.results.remove(&key);
            // I/O remains scheduled. Explicit yields belong to Luau.
            if self
                .tasks
                .get(&key)
                .is_some_and(|t| t.phase == Phase::Yielded)
            {
                self.tasks.remove(&key);
            }
        }
    }

    fn register(&mut self, thread: &Thread) -> &mut Registration {
        self.reap_detached();
        self.tasks
            .entry(ThreadId::from(thread))
            .or_insert_with(|| Registration {
                thread: thread.clone(),
                token: self.root.child_token(),
                result: None,
                phase: Phase::Running,
            })
    }

    fn try_result(&mut self, key: ThreadId) -> Result<Option<MultiValue>> {
        let receiver = self.results.get_mut(&key).ok_or_else(already_joined)?;
        let result = receiver.try_recv();
        if matches!(result, Ok(None)) {
            return Ok(None);
        }
        self.results.remove(&key);
        result.map_err(|_| task::cancelled())?.transpose()
    }
}

fn already_joined() -> Error {
    Error::runtime("task already joined")
}

pub fn claim(lua: &Lua, id: ThreadId) -> Result<Receiver> {
    let (receiver, wake) = with_state(lua, |state| {
        (state.results.remove(&id), state.driver.take())
    })
    .map_err(|_| task::cancelled())?;
    if let Some(wake) = wake {
        wake.wake();
    }
    receiver.ok_or_else(already_joined)
}

/// A cooperative driver for one Luau VM. Suspended work survives dropping a
/// driving future. Dropping the scheduler cancels all outstanding tasks and
/// discards unclaimed results, even if the Lua state itself survives.
pub struct Scheduler {
    lua: Lua,
    pending: FuturesUnordered<Pending>,
}

/// Observe cancellation of the current task, or scheduler shutdown when
/// called outside a task. Cancelling the returned token only affects its
/// own descendants. Returns an error without an active scheduler.
pub fn cancellation_token(lua: &Lua) -> Result<CancellationToken> {
    let id = ThreadId::from(&lua.current_thread());
    with_state(lua, |state| {
        state
            .tasks
            .get(&id)
            .map_or(&state.root, |task| &task.token)
            .child_token()
    })
}

/// Start a task from a native callback. Equivalent to [`Scheduler::spawn`]
/// on the scheduler installed in `lua`. Fails if none is active.
pub fn spawn(lua: &Lua, function: Function, args: MultiValue) -> Result<Task> {
    let owner = lua.weak();
    if function.weak_lua() != &owner {
        return Err(Error::runtime("function belongs to a different instance"));
    }
    if args
        .iter()
        .any(|v| v.weak_lua().is_some_and(|vm| vm != &owner))
    {
        return Err(Error::runtime("argument belongs to a different instance"));
    }
    let thread = lua.create_thread(function)?;
    let task = with_state(lua, |state| {
        let (send, receive) = oneshot::channel();
        state.register(&thread).result = Some(send);
        state.results.insert(ThreadId::from(&thread), receive);
        task::new(thread.clone(), state.detach.clone())
    })?;
    if let Poll::Ready(result) = start(lua, &thread, args) {
        finish(lua, &thread, result);
    }
    Ok(task)
}

pub fn cancel(lua: &Lua, thread: &Thread) -> Result<()> {
    let close = with_state(lua, |state| state.close.clone())?;
    close.call::<()>(thread.clone())
}

pub fn closed(lua: &Lua, thread: &Thread) {
    if let Ok((Some(task), wake)) = with_state(lua, |state| {
        let task = state.tasks.remove(&ThreadId::from(thread));
        let wake = task.as_ref().and_then(|_| state.driver.take());
        (task, wake)
    }) {
        task.token.cancel();
        drop(task);
        if let Some(wake) = wake {
            wake.wake();
        }
    }
}

fn finish(lua: &Lua, thread: &Thread, result: Result<MultiValue>) {
    let key = ThreadId::from(thread);
    let yielded = result.is_ok() && thread.is_resumable();
    let Ok((send, wake)) = with_state(lua, |state| {
        if yielded
            && let Some(task) = state.tasks.get_mut(&key)
            && task
                .result
                .as_ref()
                .is_some_and(|sender| !sender.is_canceled())
        {
            task.phase = Phase::Yielded;
            return (None, None);
        }
        let send = state.tasks.remove(&key).and_then(|t| t.result);
        (send, state.driver.take())
    }) else {
        return;
    };
    if let Some(send) = send {
        let _ = send.send(result);
    }
    if let Some(wake) = wake {
        wake.wake();
    }
}

pub fn resume(lua: &Lua, thread: Thread, args: MultiValue) -> Result<MultiValue> {
    if !thread.is_resumable() {
        return Err(Error::CoroutineUnresumable);
    }
    with_state(lua, |state| {
        let task = state.register(&thread);
        if task.phase == Phase::Waiting {
            return Err(Error::runtime(
                "coroutine is awaiting an asynchronous operation",
            ));
        }
        task.phase = Phase::Running;
        Ok(())
    })??;
    match start(lua, &thread, args) {
        Poll::Ready(result) => {
            finish(lua, &thread, result.clone());
            result
        }
        Poll::Pending => lua.pack_multi(Value::Nil),
    }
}

fn start(lua: &Lua, thread: &Thread, args: MultiValue) -> Poll<Result<MultiValue>> {
    let mut stream = thread.clone().into_async::<MultiValue>(args)?;
    // The first poll runs inline. A blocked task gets polled again with
    // its own waker when the driver picks it up.
    if let Poll::Ready(result) = stream.poll_next_unpin(&mut Context::from_waker(Waker::noop())) {
        return Poll::Ready(result.unwrap_or(Err(Error::CoroutineUnresumable)));
    }
    let wake = with_state(lua, |state| {
        let task = state
            .tasks
            .get_mut(&ThreadId::from(thread))
            .ok_or_else(|| Error::runtime("task no longer registered"))?;
        task.phase = Phase::Waiting;
        let token = task.token.clone();
        let thread = thread.clone();
        state.submitted.push(Box::pin(async move {
            let result = token.run_until_cancelled(stream.next()).await.flatten();
            (thread, result)
        }));
        Ok::<_, Error>(state.driver.take())
    })??;
    if let Some(wake) = wake {
        wake.wake();
    }
    Poll::Pending
}

impl Scheduler {
    /// Attach a scheduler once in the lifetime of a Lua state. Call before
    /// sandboxing, with the standard coroutine library intact and no
    /// outstanding app-data borrows. Duplicate installations, a read-only
    /// coroutine table, or outstanding borrows return an error. The hooks
    /// stay installed and allow ordinary manual resumes after shutdown.
    pub fn new(lua: &Lua) -> Result<Self> {
        if lua.app_data_ref::<Slot>().is_some() {
            return Err(Error::runtime(
                "a scheduler was already installed on this VM",
            ));
        }
        lua.try_set_app_data(Slot(None)).map_err(|_| {
            Error::runtime("release Lua app-data borrows before installing a scheduler")
        })?;
        let close = match coroutine::install(lua) {
            Ok(close) => close,
            Err(error) => {
                lua.remove_app_data::<Slot>();
                return Err(error);
            }
        };
        let (detach, detached) = mpsc::channel();
        let state = State {
            detach,
            detached,
            close,
            root: CancellationToken::new(),
            tasks: HashMap::new(),
            results: HashMap::new(),
            submitted: Vec::new(),
            driver: None,
        };
        let mut slot = lua
            .app_data_mut::<Slot>()
            .expect("the private slot was just installed");
        slot.0 = Some(state);
        Ok(Self {
            lua: lua.clone(),
            pending: FuturesUnordered::new(),
        })
    }

    /// Run immediately until completion or first suspension. The function
    /// and all VM-backed arguments must belong to this VM. Setup failures
    /// return an error here. The task delivers Luau errors to its joiner.
    pub fn spawn(&mut self, function: Function, args: MultiValue) -> Result<Task> {
        spawn(&self.lua, function, args)
    }

    /// Drive this VM until the task finishes. Rejects foreign tasks and
    /// previously claimed results. Dropping a pending drive leaves the task
    /// available to drive again or detach. If the task yielded manually and
    /// no work can advance it, returns an error without consuming the result.
    pub async fn drive(&mut self, task: &Task) -> Result<MultiValue> {
        let thread = task::thread(task);
        if thread.weak_lua() != &self.lua.weak() {
            return Err(Error::runtime("task belongs to a different instance"));
        }
        let id = ThreadId::from(thread);
        if !with_state(&self.lua, |state| state.results.contains_key(&id))? {
            return Err(already_joined());
        }
        self.run(Some(id))
            .await?
            .ok_or_else(|| Error::runtime("function suspended without a pending operation"))
    }

    /// Drain scheduled work, including pending I/O, which may wait indefinitely.
    /// Manual yields require an explicit resume. Task failures are reported by
    /// joining the individual tasks. Dropping this future preserves pending work.
    pub async fn run_until_idle(&mut self) -> Result<()> {
        self.run(None).await.map(|_| ())
    }

    fn poll_one(&mut self, cx: &mut Context<'_>) -> Poll<Option<()>> {
        let Some((thread, result)) = ready!(self.pending.poll_next_unpin(cx)) else {
            return Poll::Ready(None);
        };
        match result {
            Some(result) => finish(&self.lua, &thread, result),
            None => closed(&self.lua, &thread),
        }
        Poll::Ready(Some(()))
    }

    async fn run(&mut self, target: Option<ThreadId>) -> Result<Option<MultiValue>> {
        poll_fn(|cx| {
            // Give the host a chance to poll its own events even if tasks
            // continuously spawn more ready work.
            for _ in 0..64 {
                with_state(&self.lua, |state| {
                    state.driver = None;
                    state.reap_detached();
                    self.pending.extend(state.submitted.drain(..));
                })?;
                let progress = self.poll_one(cx);
                if let Some(id) = target
                    && let Some(result) = with_state(&self.lua, |state| state.try_result(id))??
                {
                    return Poll::Ready(Ok(Some(result)));
                }
                match progress {
                    Poll::Ready(Some(_)) => continue,
                    Poll::Ready(None) => return Poll::Ready(Ok(None)),
                    Poll::Pending => {
                        // The ready queue observes I/O. New submissions and
                        // manual resumes between polls must also wake the host.
                        let wake = with_state(&self.lua, |state| {
                            if state.submitted.is_empty() {
                                state.driver = Some(cx.waker().clone());
                                None
                            } else {
                                Some(cx.waker().clone())
                            }
                        })?;
                        if let Some(wake) = wake {
                            wake.wake();
                        }
                        return Poll::Pending;
                    }
                }
            }
            cx.waker().wake_by_ref();
            Poll::Pending
        })
        .await
    }
}

impl Drop for Scheduler {
    fn drop(&mut self) {
        let state = self
            .lua
            .app_data_mut::<Slot>()
            .and_then(|mut slot| slot.0.take());
        if let Some(state) = state {
            state.root.cancel();
            for task in state.tasks.into_values() {
                if task.thread.is_resumable() {
                    let _ = state.close.call::<()>(task.thread);
                }
            }
        }
    }
}
