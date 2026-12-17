use futures_channel::oneshot;
use futures_lite::future::{block_on, poll_once, yield_now};
use futures_util::FutureExt;
use lightforest_scheduler::{
    Scheduler, cancellation_token,
    mlua::{Lua, MultiValue, Result},
    spawn,
};
use std::future::pending;
use std::pin::pin;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
    mpsc,
};
use std::task::{Context, Wake, Waker};

#[test]
fn a_detached_task_resumes_on_a_later_drive() -> Result<()> {
    block_on(async {
        let lua = Lua::new();
        let mut scheduler = Scheduler::new(&lua)?;
        let (release, wait) = oneshot::channel::<()>();
        let wait = wait.shared();
        let pause = lua.create_async_function(move |_, ()| {
            let wait = wait.clone();
            async move {
                wait.await.unwrap();
                Ok(())
            }
        })?;
        let run = lua
            .load("local pause = ...; count = 1; pause(); count += 1")
            .into_function()?;
        let task = scheduler.spawn(run, lua.pack_multi(pause)?)?;
        assert_eq!(lua.globals().get::<i32>("count")?, 1);
        assert!(poll_once(scheduler.drive(&task)).await.is_none());
        drop(task);
        let next = scheduler.spawn(lua.load("return count").into_function()?, MultiValue::new())?;
        assert_eq!(lua.unpack_multi::<i32>(scheduler.drive(&next).await?)?, 1);
        release.send(()).unwrap();
        scheduler.run_until_idle().await?;
        assert_eq!(lua.globals().get::<i32>("count")?, 2);
        Ok(())
    })
}

#[test]
fn manual_resume_finishes_a_spawned_task_and_wrap_preserves_nil_values() -> Result<()> {
    block_on(async {
        let lua = Lua::new();
        let mut scheduler = Scheduler::new(&lua)?;
        let run = lua
            .load("child = coroutine.running(); return coroutine.yield(17)")
            .into_function()?;
        let task = scheduler.spawn(run, MultiValue::new())?;
        lua.load(
            r##"
            local ok, n = coroutine.resume(child, 42, nil)
            assert(ok and n == 42)
            local f = coroutine.wrap(function() coroutine.yield(1, nil); return 3, nil end)
            assert(select("#", f()) == 2)
            assert(select("#", f()) == 2)
        "##,
        )
        .exec()?;
        let values = scheduler.drive(&task).await?;
        assert_eq!(values.len(), 2);
        assert_eq!(lua.unpack_multi::<i32>(values)?, 42);
        Ok(())
    })
}

#[test]
fn cancel_closes_a_suspended_coroutine_and_signals_the_native_operation() -> Result<()> {
    block_on(async {
        let lua = Lua::new();
        let mut scheduler = Scheduler::new(&lua)?;
        let (tx, rx) = mpsc::channel();
        let pause = lua.create_async_function(move |lua, ()| {
            tx.send(cancellation_token(&lua).unwrap()).unwrap();
            pending::<Result<()>>()
        })?;
        let code = lua
            .load("local pause = ...; child = coroutine.running(); pause(); error('resumed')")
            .into_function()?;
        let task = scheduler.spawn(code, lua.pack_multi(pause)?)?;
        let token = rx.try_recv().unwrap();
        assert!(!token.is_cancelled());
        assert!(poll_once(scheduler.run_until_idle()).await.is_none());
        task.cancel()?;
        assert!(token.is_cancelled());
        assert!(
            task.join()
                .await
                .unwrap_err()
                .to_string()
                .contains("cancelled")
        );
        assert!(!lua.load("return coroutine.resume(child)").eval::<bool>()?);
        scheduler.run_until_idle().await
    })
}

#[test]
fn closing_a_thread_manually_wakes_its_joiner() -> Result<()> {
    block_on(async {
        let lua = Lua::new();
        let mut scheduler = Scheduler::new(&lua)?;
        let function = lua
            .load("child = coroutine.running(); coroutine.yield()")
            .into_function()?;
        let task = scheduler.spawn(function, MultiValue::new())?;
        lua.load("assert(coroutine.close(child))").exec()?;
        let result = poll_once(task.join())
            .await
            .expect("closed task should finish");
        assert!(result.unwrap_err().to_string().contains("cancelled"));
        Ok(())
    })
}

#[test]
fn manual_resume_cannot_steal_a_pending_async_operation() -> Result<()> {
    block_on(async {
        let lua = Lua::new();
        let mut scheduler = Scheduler::new(&lua)?;
        let pause = lua.create_async_function(|_, ()| pending::<Result<()>>())?;
        let code = lua
            .load("local pause = ...; child = coroutine.running(); pause()")
            .into_function()?;
        let task = scheduler.spawn(code, lua.pack_multi(pause)?)?;
        assert!(!lua.load("return coroutine.resume(child)").eval::<bool>()?);
        task.cancel()?;
        scheduler.run_until_idle().await
    })
}

#[test]
fn discarded_results_and_unreferenced_manual_yields_are_collectable() -> Result<()> {
    let lua = Lua::new();
    let mut scheduler = Scheduler::new(&lua)?;
    track_threads(&lua)?;
    for body in ["return {}", "coroutine.yield()"] {
        let f = lua
            .load(format!("seen[coroutine.running()] = true; {body}"))
            .into_function()?;
        for _ in 0..100 {
            drop(scheduler.spawn(f.clone(), MultiValue::new())?);
        }
        block_on(scheduler.run_until_idle())?;
        assert_threads_collected(&lua)?;
    }
    Ok(())
}

#[test]
fn a_resumed_parent_can_immediately_spawn_and_join_a_child() -> Result<()> {
    block_on(async {
        let lua = Lua::new();
        let mut scheduler = Scheduler::new(&lua)?;
        lua.globals().set(
            "pause",
            lua.create_async_function(|_, ()| async {
                yield_now().await;
                Ok(())
            })?,
        )?;
        lua.globals().set(
            "child",
            lua.create_async_function(|lua, function| {
                let task = spawn(&lua, function, MultiValue::new());
                async move { task?.join().await }
            })?,
        )?;
        let function = lua
            .load(
                r#"
            pause()
            return child(function()
                pause()
                return 42
            end)
        "#,
            )
            .into_function()?;
        let task = scheduler.spawn(function, MultiValue::new())?;
        let result = scheduler.drive(&task).await?;
        assert_eq!(lua.unpack_multi::<i32>(result)?, 42);
        assert!(task.join().await.is_err());
        Ok(())
    })
}

#[test]
fn completed_calls_do_not_retain_historical_host_wakers() -> Result<()> {
    let lua = Lua::new();
    let mut scheduler = Scheduler::new(&lua)?;
    let noop = lua.load("return").into_function()?;
    let mut hosts = Vec::new();
    for _ in 0..1024 {
        let host = Arc::new(CountWake::default());
        hosts.push(Arc::downgrade(&host));
        let waker = Waker::from(host);
        let task = scheduler.spawn(noop.clone(), MultiValue::new())?;
        let mut drive = pin!(scheduler.drive(&task));
        assert!(
            drive
                .as_mut()
                .poll(&mut Context::from_waker(&waker))
                .is_ready()
        );
    }
    assert!(hosts.iter().filter(|w| w.strong_count() > 0).count() <= 1);
    drop(scheduler);
    assert!(hosts.iter().all(|w| w.strong_count() == 0));
    Ok(())
}

#[test]
fn dropping_the_scheduler_cancels_pending_work_even_if_the_lua_state_survives() -> Result<()> {
    let lua = Lua::new();
    let mut scheduler = Scheduler::new(&lua)?;
    let token = cancellation_token(&lua)?;
    let wait = lua.create_async_function(|_, ()| pending::<Result<()>>())?;
    let code = lua
        .load("local wait = ...; child = coroutine.running(); wait()")
        .into_function()?;
    let task = scheduler.spawn(code, lua.pack_multi(wait)?)?;
    drop(scheduler);
    assert!(token.is_cancelled());
    assert!(
        block_on(task.join())
            .unwrap_err()
            .to_string()
            .contains("cancelled")
    );
    assert_eq!(
        lua.load("return coroutine.status(child)")
            .eval::<String>()?,
        "dead"
    );
    Ok(())
}

#[test]
fn dropping_a_join_future_releases_an_unreferenced_manual_yield() -> Result<()> {
    let lua = Lua::new();
    let mut scheduler = Scheduler::new(&lua)?;
    track_threads(&lua)?;
    let f = lua
        .load("seen[coroutine.running()] = true; coroutine.yield()")
        .into_function()?;
    let task = scheduler.spawn(f, MultiValue::new())?;
    assert!(block_on(poll_once(task.join())).is_none());
    drop(task);
    block_on(scheduler.run_until_idle())?;
    assert_threads_collected(&lua)
}

fn track_threads(lua: &Lua) -> Result<()> {
    lua.load("seen = setmetatable({}, { __mode = 'k' })").exec()
}

fn assert_threads_collected(lua: &Lua) -> Result<()> {
    lua.gc_collect()?;
    lua.gc_collect()?;
    assert!(lua.load("return next(seen) == nil").eval::<bool>()?);
    Ok(())
}

#[test]
fn scheduler_lifecycle_is_safe_while_unrelated_app_data_is_borrowed() -> Result<()> {
    let lua = Lua::new();
    lua.set_app_data(42u32);
    let borrowed = lua.app_data_ref::<u32>().unwrap();
    assert!(Scheduler::new(&lua).is_err());
    drop(borrowed);
    let scheduler = Scheduler::new(&lua)?;
    assert!(Scheduler::new(&lua).is_err());
    let borrowed = lua.app_data_ref::<u32>().unwrap();
    drop(scheduler);
    assert_eq!(*borrowed, 42);
    drop(borrowed);
    assert!(Scheduler::new(&lua).is_err());
    assert!(
        lua.load("return coroutine.resume(coroutine.create(function() end))")
            .eval::<bool>()?
    );
    Ok(())
}

#[test]
fn cancellation_observers_cannot_cancel_the_driver() -> Result<()> {
    let lua = Lua::new();
    let mut scheduler = Scheduler::new(&lua)?;
    cancellation_token(&lua)?.cancel();
    assert!(!cancellation_token(&lua)?.is_cancelled());
    let check = lua.create_function(|lua, ()| {
        cancellation_token(lua)?.cancel();
        Ok(cancellation_token(lua)?.is_cancelled())
    })?;
    let task = scheduler.spawn(check, MultiValue::new())?;
    assert!(!lua.unpack_multi::<bool>(block_on(scheduler.drive(&task))?)?);
    Ok(())
}

#[test]
fn cancelling_between_polls_wakes_the_pending_driver() -> Result<()> {
    let lua = Lua::new();
    let mut scheduler = Scheduler::new(&lua)?;
    let wait = lua.create_async_function(|_, ()| pending::<Result<()>>())?;
    let _other = scheduler.spawn(wait, MultiValue::new())?;
    let target = scheduler.spawn(
        lua.load("coroutine.yield()").into_function()?,
        MultiValue::new(),
    )?;
    let mut driver = pin!(scheduler.drive(&target));
    let host = Arc::new(CountWake::default());
    let waker = Waker::from(host.clone());
    let mut cx = Context::from_waker(&waker);
    assert!(driver.as_mut().poll(&mut cx).is_pending());
    let before = host.0.load(Ordering::Relaxed);
    target.cancel()?;
    assert!(host.0.load(Ordering::Relaxed) > before);
    assert!(driver.as_mut().poll(&mut cx).is_ready());
    Ok(())
}

#[derive(Default)]
struct CountWake(AtomicUsize);

impl Wake for CountWake {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn foreign_values_and_tasks_are_rejected_before_execution() -> Result<()> {
    let first = Lua::new();
    let second = Lua::new();
    let mut owner = Scheduler::new(&first)?;
    let mut other = Scheduler::new(&second)?;
    let run = first.load("called = true; return 42").into_function()?;
    assert!(other.spawn(run.clone(), MultiValue::new()).is_err());
    assert!(
        owner
            .spawn(run.clone(), second.pack_multi(second.globals())?)
            .is_err()
    );
    assert!(!first.globals().get::<bool>("called")?);
    let task = owner.spawn(run, MultiValue::new())?;
    assert!(block_on(other.drive(&task)).is_err());
    assert_eq!(
        first.unpack_multi::<i32>(block_on(owner.drive(&task))?)?,
        42
    );
    assert!(block_on(owner.drive(&task)).is_err());
    Ok(())
}

#[test]
fn a_new_submission_wakes_a_parked_driver() -> Result<()> {
    let lua = Lua::new();
    let mut scheduler = Scheduler::new(&lua)?;
    let wait = lua.create_async_function(|_, ()| pending::<Result<()>>())?;
    let _other = scheduler.spawn(wait, MultiValue::new())?;
    let mut driver = pin!(scheduler.run_until_idle());
    let host = Arc::new(CountWake::default());
    let waker = Waker::from(host.clone());
    let mut cx = Context::from_waker(&waker);
    assert!(driver.as_mut().poll(&mut cx).is_pending());
    let before = host.0.load(Ordering::Relaxed);
    let child = lua.create_async_function(|_, ()| async {
        yield_now().await;
        Ok(42)
    })?;
    let task = spawn(&lua, child, MultiValue::new())?;
    assert!(host.0.load(Ordering::Relaxed) > before);
    assert!(driver.as_mut().poll(&mut cx).is_pending());
    let values = block_on(poll_once(task.join())).expect("child should have completed")?;
    assert_eq!(lua.unpack_multi::<i32>(values)?, 42);
    Ok(())
}

#[test]
fn a_manual_yield_preserves_the_result_for_a_second_drive() -> Result<()> {
    let lua = Lua::new();
    let mut scheduler = Scheduler::new(&lua)?;
    let run = lua
        .load("child = coroutine.running(); coroutine.yield(); return 42")
        .into_function()?;
    let task = scheduler.spawn(run, MultiValue::new())?;
    assert!(block_on(scheduler.drive(&task)).is_err());
    lua.load("assert(coroutine.resume(child))").exec()?;
    assert_eq!(
        lua.unpack_multi::<i32>(block_on(scheduler.drive(&task))?)?,
        42
    );
    Ok(())
}

#[test]
fn sandboxed_vms_reject_installation() -> Result<()> {
    let lua = Lua::new();
    lua.sandbox(true)?;
    assert!(Scheduler::new(&lua).is_err());
    assert!(cancellation_token(&lua).is_err());
    assert!(spawn(&lua, lua.load("return").into_function()?, MultiValue::new()).is_err());
    Ok(())
}
