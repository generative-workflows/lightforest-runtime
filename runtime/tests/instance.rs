use futures_lite::future::poll_once;
use lightforest_runtime::{InstanceConfig, Library, Module, Runtime, mlua};
use std::fs;
use std::sync::Arc;
use std::time::Duration;
use tempfile::tempdir;
use tokio::sync::{Barrier, Notify};
use tokio::time::{sleep, timeout};

fn compile(source: &str) -> Module {
    compile_in(Runtime::new(), source)
}

fn compile_in(runtime: Runtime, source: &str) -> Module {
    let dir = tempdir().unwrap();
    fs::write(dir.path().join("init.luau"), source).unwrap();
    runtime.load_module(dir.path()).unwrap()
}

#[tokio::test]
async fn exports_and_state_belong_to_each_instance() -> anyhow::Result<()> {
    let module = compile(
        r#"
        local count = 0
        return { name = "counter", [1] = true, fail = function() error("bad call") end, add = function(n, label)
            count += n
            return label, count
        end }
    "#,
    );
    for _ in 0..2 {
        let mut instance = module.instantiate(InstanceConfig::new())?;
        let exports = instance.exports();
        assert_eq!(exports.get::<String>("name")?, "counter");
        assert!(exports.get::<bool>(1)?);
        let error = instance
            .call::<()>(exports.get("fail")?, ())
            .await
            .unwrap_err();
        assert!(error.to_string().contains("bad call"));
        let add = exports.get::<mlua::Function>("add")?;
        for expected in [3, 6] {
            let (label, count) = instance
                .call::<(String, i32)>(add.clone(), (3, "total"))
                .await?;
            assert_eq!(label, "total");
            assert_eq!(count, expected);
        }
    }
    Ok(())
}

#[tokio::test]
async fn background_tasks_outlive_calls_and_resume_after_run_until() -> anyhow::Result<()> {
    let release = Arc::new(Notify::new());
    let done = Arc::new(Notify::new());
    let hooks = Library::new().native("hooks", {
        let release = release.clone();
        let done = done.clone();
        move |lua| {
            let hooks = lua.create_table()?;
            let release = release.clone();
            hooks.set(
                "wait",
                lua.create_async_function(move |_, ()| {
                    let release = release.clone();
                    async move {
                        release.notified().await;
                        Ok(())
                    }
                })?,
            )?;
            let done = done.clone();
            hooks.set(
                "done",
                lua.create_function(move |_, ()| {
                    done.notify_one();
                    Ok(())
                })?,
            )?;
            Ok(hooks)
        }
    });
    let module = compile_in(
        Runtime::builder().library("test", hooks).build()?,
        r#"
        local task = require("@std/task")
        local hooks = require("@test/hooks")
        local pending
        return {
            start = function()
                pending = task.spawn(function()
                    hooks.wait()
                    hooks.done()
                    return 42
                end)
            end,
            join = function() return task.join(pending) end,
        }
    "#,
    );
    let mut instance = module.instantiate(InstanceConfig::new())?;
    let exports = instance.exports();
    for drain in [false, true] {
        instance.call::<()>(exports.get("start")?, ()).await?;
        assert_eq!(
            instance
                .run_until(async {
                    tokio::task::yield_now().await;
                    3
                })
                .await,
            3
        );
        release.notify_one();
        if drain {
            timeout(Duration::from_secs(2), instance.run_until_idle()).await??;
            timeout(Duration::from_secs(2), done.notified()).await?;
        } else {
            timeout(Duration::from_secs(2), instance.run_until(done.notified())).await?;
        }
        assert_eq!(instance.call::<i32>(exports.get("join")?, ()).await?, 42);
    }
    Ok(())
}

#[tokio::test]
async fn execution_limit_is_terminal_during_init_and_calls() -> anyhow::Result<()> {
    let limited = || InstanceConfig::new().execution_limit(Duration::from_millis(80));
    let init = compile("while true do end");
    let err = init
        .instantiate(limited())
        .err()
        .expect("runaway initialization");
    assert!(err.to_string().contains("execution limit"), "{err}");
    let module = compile(
        r#"
        return {
            spin = function() while true do end end,
            ok = function() return true end,
        }
    "#,
    );
    let mut instance = module.instantiate(limited())?;
    let exports = instance.exports();
    let err = instance
        .call::<()>(exports.get("spin")?, ())
        .await
        .unwrap_err();
    assert!(err.to_string().contains("execution limit"), "{err}");
    assert!(instance.call::<bool>(exports.get("ok")?, ()).await.is_err());
    assert!(instance.run_until_idle().await.is_err());
    Ok(())
}

#[tokio::test]
async fn functions_and_arguments_are_bound_to_their_instance() -> anyhow::Result<()> {
    let module = compile("return { run = function() return 42 end }");
    let mut a = module.instantiate(InstanceConfig::new())?;
    let b = module.instantiate(InstanceConfig::new())?;
    assert!(a.call::<i32>(b.exports().get("run")?, ()).await.is_err());
    assert!(
        a.call::<i32>(a.exports().get("run")?, b.exports())
            .await
            .is_err()
    );
    assert_eq!(a.call::<i32>(a.exports().get("run")?, ()).await?, 42);
    Ok(())
}

#[tokio::test]
async fn an_external_interrupt_terminates_even_a_protected_call() -> anyhow::Result<()> {
    let module = compile(
        r#"
        return { spin = function()
            pcall(function() while true do end end)
            return "caught"
        end }
    "#,
    );
    let mut instance = module.instantiate(InstanceConfig::new())?;
    let handle = instance.interrupt_handle();
    let interrupt = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        handle.arm()
    });
    let err = instance
        .call::<String>(instance.exports().get("spin")?, ())
        .await
        .unwrap_err();
    assert!(interrupt.join().unwrap());
    assert!(err.to_string().contains("interrupted"), "{err}");
    assert!(instance.run_until_idle().await.is_err());
    Ok(())
}

#[tokio::test]
async fn multiple_instances_share_a_worker_and_only_running_time_counts() -> anyhow::Result<()> {
    let barrier = Arc::new(Barrier::new(2));
    let library = Library::new().native("sync", move |lua| {
        let table = lua.create_table()?;
        let barrier = barrier.clone();
        table.set(
            "meet",
            lua.create_async_function(move |_, n: i32| {
                let barrier = barrier.clone();
                async move {
                    barrier.wait().await;
                    sleep(Duration::from_millis(160)).await;
                    Ok(n)
                }
            })?,
        )?;
        Ok(table)
    });
    let module = compile_in(
        Runtime::builder().library("test", library).build()?,
        "return require('@test/sync')",
    );
    let run = async |n: i32| {
        let config = InstanceConfig::new().execution_limit(Duration::from_millis(70));
        let mut instance = module.instantiate(config)?;
        let meet = instance.exports().get("meet")?;
        instance.call::<i32>(meet, n).await
    };
    let (a, b) = timeout(Duration::from_secs(3), async {
        tokio::try_join!(run(1), run(2))
    })
    .await??;
    assert_eq!((a, b), (1, 2));
    Ok(())
}

#[tokio::test]
async fn dropping_a_pending_call_detaches_it_and_keeps_the_instance_usable() -> anyhow::Result<()> {
    let release = Arc::new(Notify::new());
    let library = Library::new().native("worker", {
        let release = release.clone();
        move |lua| {
            let table = lua.create_table()?;
            let release = release.clone();
            table.set(
                "pause",
                lua.create_async_function(move |_, ()| {
                    let release = release.clone();
                    async move {
                        release.notified().await;
                        Ok(())
                    }
                })?,
            )?;
            Ok(table)
        }
    });
    let module = compile_in(
        Runtime::builder().library("test", library).build()?,
        r#"
        local pause = require("@test/worker").pause
        local count = 0
        return {
            work = function()
                count += 1
                pause()
                count += 1
                return "discard me"
            end,
            count = function() return count end,
        }
    "#,
    );
    let mut instance = module.instantiate(InstanceConfig::new())?;
    let exports = instance.exports();
    for n in [0, 2] {
        assert!(
            poll_once(instance.call::<String>(exports.get("work")?, ()))
                .await
                .is_none()
        );
        assert_eq!(
            instance.call::<i32>(exports.get("count")?, ()).await?,
            n + 1
        );
        release.notify_one();
        timeout(Duration::from_secs(2), instance.run_until_idle()).await??;
        assert_eq!(
            instance.call::<i32>(exports.get("count")?, ()).await?,
            n + 2
        );
    }
    drop(instance);
    assert!(exports.weak_lua().try_upgrade().is_none());
    Ok(())
}

#[tokio::test]
async fn a_runaway_background_task_interrupts_the_instance() -> anyhow::Result<()> {
    let library = Library::new().native("worker", |lua| {
        let table = lua.create_table()?;
        table.set(
            "pause",
            lua.create_async_function(|_, ()| async {
                sleep(Duration::from_millis(20)).await;
                Ok(())
            })?,
        )?;
        Ok(table)
    });
    let module = compile_in(
        Runtime::builder().library("test", library).build()?,
        r#"
        local task = require("@std/task")
        local worker = require("@test/worker")
        return { start = function()
            task.spawn(function()
                worker.pause()
                while true do end
            end)
        end }
    "#,
    );
    let mut instance =
        module.instantiate(InstanceConfig::new().execution_limit(Duration::from_millis(100)))?;
    let exports = instance.exports();
    instance.call::<()>(exports.get("start")?, ()).await?;
    let err = instance.run_until_idle().await.unwrap_err();
    assert!(err.to_string().contains("execution limit"), "{err}");
    drop(instance);
    assert!(exports.weak_lua().try_upgrade().is_none());
    Ok(())
}

#[tokio::test]
async fn nested_coroutines_share_their_callers_execution_limit() -> anyhow::Result<()> {
    let spin = r#"
        local worker = coroutine.create(function()
            while true do coroutine.yield() end
        end)
        local start = os.clock()
        repeat coroutine.resume(worker) until os.clock() - start > 0.4
        return {}
    "#;
    let config = || InstanceConfig::new().execution_limit(Duration::from_millis(100));
    let err = compile(spin)
        .instantiate(config())
        .err()
        .expect("startup should time out");
    assert!(err.to_string().contains("execution limit"), "{err}");
    let module = compile(&format!("return {{ run = function() {spin} end }}"));
    let mut instance = module.instantiate(config())?;
    let err = instance
        .call::<()>(instance.exports().get("run")?, ())
        .await
        .unwrap_err();
    assert!(err.to_string().contains("execution limit"), "{err}");
    Ok(())
}

#[tokio::test]
async fn dropping_the_instance_releases_a_detached_call_still_awaiting_io() -> anyhow::Result<()> {
    let library = Library::new().native("worker", |lua| {
        let table = lua.create_table()?;
        table.set(
            "pause",
            lua.create_async_function(|lua, ()| async move {
                std::future::pending::<()>().await;
                lua.create_table()
            })?,
        )?;
        Ok(table)
    });
    let module = compile_in(
        Runtime::builder().library("test", library).build()?,
        "return require('@test/worker')",
    );
    let mut instance = module.instantiate(InstanceConfig::new())?;
    let exports = instance.exports();
    assert!(
        poll_once(instance.call::<()>(exports.get("pause")?, ()))
            .await
            .is_none()
    );
    drop(instance);
    assert!(exports.weak_lua().try_upgrade().is_none());
    Ok(())
}
