use std::cell::Cell;
use std::collections::HashMap;

use futures_lite::future;
use mlua::thread::{ThreadStatus, ThreadTriggers};
use mlua::{Error, Function, Lua, MultiValue, Result, Thread};
use mlua_luau_scheduler::{Functions, LuaSchedulerExt, LuaSpawnExt, Scheduler as Driver, ThreadId};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

struct Invocation {
    root: CancellationToken,
    tasks: HashMap<ThreadId, CancellationToken>,
    spawn: Function,
    cancel: Function,
}

pub struct Scheduler {
    driver: Driver,
    functions: Functions,
}

impl Scheduler {
    /// Install coroutine.resume and wrap before the sandbox freezes the library.
    /// Task operations stay disabled until the entrypoint starts.
    pub fn install(lua: &Lua) -> Result<Self> {
        let driver = Driver::new(lua.clone());
        // The embedder receives root errors and task.join propagates child errors.
        driver.remove_error_callback();
        let functions = Functions::new(lua.clone())?;
        functions.inject_compat(lua)?;
        Ok(Self { driver, functions })
    }

    pub fn run(self, lua: &Lua, entrypoint: &Function) -> Result<()> {
        let Self {
            driver: scheduler,
            functions,
        } = self;
        let thread = lua.create_thread(entrypoint.clone())?;
        let root = scheduler.push_thread_front(&thread, ())?;
        // The driver may poll several ready threads in a single tick. Do not
        // resume a child between the root returning and the next exit check.
        lua.set_thread_event_callback(ThreadTriggers::ON_RESUME, move |_, _| {
            if matches!(
                thread.status(),
                ThreadStatus::Finished | ThreadStatus::Error
            ) {
                return Err(Error::runtime("invocation finished"));
            }
            Ok(())
        });
        let token = CancellationToken::new();
        lua.set_app_data(Invocation {
            root: token.clone(),
            tasks: HashMap::new(),
            spawn: functions.spawn,
            cancel: functions.cancel,
        });

        // The scheduler normally drains all tasks. Stop as soon as the root finishes,
        // allowing run() to perform its own cleanup even on an entrypoint error.
        let stop = async {
            scheduler.wait_for_thread(root).await;
            scheduler.set_exit_code(0);
            future::pending().await
        };
        future::block_on(future::or(stop, scheduler.run()));
        token.cancel();
        lua.remove_thread_event_callback();
        lua.remove_app_data::<Invocation>();
        scheduler
            .get_thread_result(root)
            .ok_or_else(|| Error::runtime("entrypoint suspended without a pending operation"))??;
        Ok(())
    }
}

fn inactive() -> Error {
    Error::runtime("tasks unavailable outside an invocation")
}

pub fn token(lua: &Lua) -> Result<CancellationToken> {
    let id = ThreadId::from(&lua.current_thread());
    let invocation = lua.app_data_ref::<Invocation>().ok_or_else(inactive)?;
    Ok(invocation
        .tasks
        .get(&id)
        .unwrap_or(&invocation.root)
        .clone())
}

pub struct Task {
    thread: Thread,
    token: CancellationToken,
    result: Cell<Option<oneshot::Receiver<Result<MultiValue>>>>,
}

pub fn spawn(lua: &Lua, (function, args): (Function, MultiValue)) -> Result<Task> {
    let thread = lua.create_thread(function)?;
    let id = ThreadId::from(&thread);
    let (spawn, token) = {
        let mut invocation = lua.app_data_mut::<Invocation>().ok_or_else(inactive)?;
        let token = invocation.root.child_token();
        invocation.tasks.insert(id, token.clone());
        (invocation.spawn.clone(), token)
    };

    // spawn runs immediately, so we must track even a synchronous return.
    lua.track_thread(id);
    spawn.call::<()>((thread.clone(), args))?;
    // Keep the listener on the scheduler. A future held by a suspended Lua
    // coroutine must not own a strong reference back to the VM.
    let (send, result) = oneshot::channel();
    if thread.is_resumable() {
        // Keep the coroutine alive until we have consumed its pointer-based id.
        let pending = thread.clone();
        let vm = lua.clone();
        let cancelled = token.clone();
        lua.spawn_local(async move {
            cancelled.run_until_cancelled(vm.wait_for_thread(id)).await;
            let _ = send.send(finish(&vm, ThreadId::from(&pending)));
        });
    } else {
        let _ = send.send(finish(lua, id));
    }
    Ok(Task {
        thread,
        token,
        result: Cell::new(Some(result)),
    })
}

fn finish(lua: &Lua, id: ThreadId) -> Result<MultiValue> {
    lua.app_data_mut::<Invocation>()
        .ok_or_else(inactive)?
        .tasks
        .remove(&id);
    lua.get_thread_result(id)
        .ok_or_else(|| Error::runtime("task cancelled"))?
}

impl Task {
    pub async fn join(&self) -> Result<MultiValue> {
        if self.thread.is_running() || self.thread.is_normal() {
            return Err(Error::runtime("cannot join the running task"));
        }
        let result = self
            .result
            .take()
            .ok_or_else(|| Error::runtime("task already joined"))?;
        result.await.map_err(|_| Error::runtime("task cancelled"))?
    }

    pub fn cancel(&self, lua: &Lua) -> Result<()> {
        if self.thread.is_running() || self.thread.is_normal() {
            return Err(Error::runtime("cannot cancel the running task"));
        }
        if self.thread.is_resumable() {
            let cancel = lua
                .app_data_ref::<Invocation>()
                .ok_or_else(inactive)?
                .cancel
                .clone();
            cancel.call::<()>(&self.thread)?;
            self.token.cancel();
        }
        Ok(())
    }
}
