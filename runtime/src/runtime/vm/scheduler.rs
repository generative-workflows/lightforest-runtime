use std::cell::Cell;
use std::collections::HashMap;
use std::pin::Pin;
use std::rc::Rc;

use mlua::{Error, Function, IntoLuaMulti, Lua, MultiValue, Result, Thread};
use mlua_luau_scheduler::{Functions, LuaSchedulerExt, LuaSpawnExt, Scheduler as Driver, ThreadId};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

struct SchedulerState {
    root: CancellationToken,
    tasks: HashMap<ThreadId, CancellationToken>,
    spawn: Function,
    cancel: Function,
}

pub struct Scheduler {
    driver: Rc<Driver>,
    // The crate's run future owns the live executors. Keep it pinned across
    // calls and only replace it after the scheduler drains naturally.
    active: Option<Pin<Box<dyn Future<Output = ()>>>>,
    root: CancellationToken,
    calling: bool,
}

impl Scheduler {
    pub fn install(lua: &Lua) -> Result<(Self, Functions)> {
        let driver = Driver::new(lua.clone());
        driver.remove_error_callback();
        let functions = Functions::new(lua.clone())?;
        functions.inject_compat(lua)?;
        Ok((
            Self {
                driver: Rc::new(driver),
                active: None,
                root: CancellationToken::new(),
                calling: false,
            },
            functions,
        ))
    }

    pub fn enable_tasks(&self, lua: &Lua, functions: Functions) {
        lua.set_app_data(SchedulerState {
            root: self.root.clone(),
            tasks: HashMap::new(),
            spawn: functions.spawn,
            cancel: functions.cancel,
        });
    }

    fn check(&self) -> Result<()> {
        if self.calling {
            return Err(Error::runtime("instance has an abandoned call"));
        }
        Ok(())
    }

    pub async fn run_until_idle(&mut self) -> Result<()> {
        self.check()?;
        self.drain().await;
        Ok(())
    }

    async fn drain(&mut self) {
        self.active
            .get_or_insert_with(|| {
                let driver = self.driver.clone();
                Box::pin(async move { driver.run().await })
            })
            .await;
        self.active = None;
    }

    pub async fn call(
        &mut self,
        lua: &Lua,
        function: Function,
        args: impl IntoLuaMulti,
    ) -> Result<MultiValue> {
        self.check()?;
        let owner = lua.weak();
        if function.weak_lua() != &owner {
            return Err(Error::runtime("function belongs to a different instance"));
        }
        let args = args.into_lua_multi(lua)?;
        if args
            .iter()
            .any(|v| v.weak_lua().is_some_and(|vm| vm != &owner))
        {
            return Err(Error::runtime("argument belongs to a different instance"));
        }
        let thread = lua.create_thread(function)?;
        let driver = self.driver.clone();
        let id = driver.push_thread_front(thread.clone(), args)?;
        // If this future is dropped, never allow another call to race it.
        self.calling = true;
        tokio::select! {
            biased;
            _ = driver.wait_for_thread(id) => {}
            _ = self.drain() => {}
        }
        self.calling = false;
        driver
            .get_thread_result(id)
            .ok_or_else(|| Error::runtime("function suspended without a pending operation"))?
    }
}

impl Drop for Scheduler {
    fn drop(&mut self) {
        self.root.cancel();
    }
}

fn inactive() -> Error {
    Error::runtime("tasks unavailable during initialization")
}

pub fn token(lua: &Lua) -> Result<CancellationToken> {
    let id = ThreadId::from(&lua.current_thread());
    let state = lua.app_data_ref::<SchedulerState>().ok_or_else(inactive)?;
    Ok(state.tasks.get(&id).unwrap_or(&state.root).clone())
}

pub struct Task {
    thread: Thread,
    token: CancellationToken,
    result: Cell<Option<oneshot::Receiver<Result<MultiValue>>>>,
}

pub fn spawn(lua: &Lua, (function, args): (Function, MultiValue)) -> Result<Task> {
    let owner = lua.weak();
    if function.weak_lua() != &owner {
        return Err(Error::runtime("function belongs to a different instance"));
    }
    let args = args.into_lua_multi(lua)?;
    if args
        .iter()
        .any(|v| v.weak_lua().is_some_and(|vm| vm != &owner))
    {
        return Err(Error::runtime("argument belongs to a different instance"));
    }
    let thread = lua.create_thread(function)?;
    let id = ThreadId::from(&thread);
    let (spawn, token) = {
        let mut state = lua.app_data_mut::<SchedulerState>().ok_or_else(inactive)?;
        let token = state.root.child_token();
        state.tasks.insert(id, token.clone());
        (state.spawn.clone(), token)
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
    lua.app_data_mut::<SchedulerState>()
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
                .app_data_ref::<SchedulerState>()
                .ok_or_else(inactive)?
                .cancel
                .clone();
            cancel.call::<()>(&self.thread)?;
            self.token.cancel();
        }
        Ok(())
    }
}
