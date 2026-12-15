use std::fs;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use async_trait::async_trait;
use lightforest_runtime::{Context, HttpAccess, HttpPolicy, Mode, Module, Origin, Runtime};
use tempfile::tempdir;
use tokio::sync::oneshot;

#[test]
fn discovery_and_calls_have_independent_vms() {
    let root = tempdir().unwrap();
    fs::write(
        root.path().join("init.luau"),
        r#"
        local helper = require("./helper")
        local function run()
            assert(helper.called == nil)
            helper.called = true
            assert(require("./helper").called)
        end
        return { run = run, other = function() error("unexpected") end }
    "#,
    )
    .unwrap();
    fs::write(root.path().join("helper.luau"), "return {}").unwrap();
    let runtime = Runtime::new();
    let module = Module::new(root.path(), Mode::Inference).unwrap();
    assert_eq!(module.entrypoints(), ["other", "run"]);
    runtime.run(&module, Context::new(), "run").unwrap();
    runtime.run(&module, Context::new(), "run").unwrap();
    assert!(runtime.run(&module, Context::new(), "missing").is_err());
}

#[test]
fn modules_require_a_directory_and_named_functions() {
    let root = tempdir().unwrap();
    let init = root.path().join("init.luau");
    assert!(Module::new(root.path(), Mode::Inference).is_err());
    for body in [
        "return 42",
        "return { 1 }",
        "return { function() end }",
        "return { bad = true }",
    ] {
        fs::write(&init, body).unwrap();
        assert!(Module::new(root.path(), Mode::Inference).is_err());
    }
    fs::write(&init, "return { ok = function() end }").unwrap();
    assert!(Module::new(&init, Mode::Inference).is_err());
}

#[test]
fn a_failed_rebuild_leaves_the_previous_snapshot_usable() {
    let root = tempdir().unwrap();
    let init = root.path().join("init.luau");
    let unused = root.path().join("unused.luau");
    fs::write(&init, "return { old = function() end }").unwrap();
    fs::write(&unused, "error('must only compile this file')").unwrap();
    let module = Module::new(root.path(), Mode::Inference).unwrap();

    fs::write(&unused, "return {").unwrap();
    let err = Module::new(root.path(), Mode::Inference)
        .err()
        .expect("invalid unused chunk");
    assert!(err.to_string().contains("unused.luau"), "{err}");
    fs::write(&unused, "return {}").unwrap();
    fs::write(&init, "error('initialization failed')").unwrap();
    assert!(Module::new(root.path(), Mode::Inference).is_err());

    root.close().unwrap();
    assert_eq!(module.entrypoints(), ["old"]);
    Runtime::new().run(&module, Context::new(), "old").unwrap();
}

#[cfg(unix)]
#[test]
fn source_symlinks_cannot_escape_the_module() {
    let root = tempdir().unwrap();
    let dir = root.path().join("module");
    fs::create_dir(&dir).unwrap();
    fs::write(root.path().join("outside.luau"), "return {}").unwrap();
    std::os::unix::fs::symlink("../outside.luau", dir.join("escape.luau")).unwrap();
    fs::write(dir.join("init.luau"), "return require('./escape')").unwrap();
    assert!(Module::new(dir, Mode::Inference).is_err());
}

#[test]
fn entrypoints_and_tasks_are_yieldable_and_preserve_immediate_results() {
    let root = tempdir().unwrap();
    fs::write(
        root.path().join("init.luau"),
        include_str!("luau/task.luau"),
    )
    .unwrap();
    let module = Module::new(root.path(), Mode::Inference).unwrap();
    Runtime::new().run(&module, Context::new(), "run").unwrap();
}

// Pause the invocation before its first require of a local file.
struct Pause(mpsc::Sender<oneshot::Sender<()>>);

#[async_trait]
impl HttpPolicy for Pause {
    async fn access(&self, _: &Origin) -> HttpAccess {
        let (resume, wait) = oneshot::channel();
        self.0.send(resume).unwrap();
        let _ = wait.await;
        HttpAccess::Denied
    }
}

#[test]
fn replacing_a_module_preserves_late_imports_in_flight() {
    let root = tempdir().unwrap();
    let init = root.path().join("init.luau");
    let value = root.path().join("b/c/C.luau");
    fs::create_dir_all(root.path().join("b/c")).unwrap();
    fs::write(root.path().join("b/B.luau"), "return require('./c/C')").unwrap();
    fs::write(&value, "return 'old'").unwrap();
    fs::write(
        &init,
        r#"
        local http = require("@std/http")
        return { run = function()
            assert(not pcall(http.request, {method = "GET", url = "https://pause.example"}))
            assert(require("./b/B") == "old")
        end }
    "#,
    )
    .unwrap();
    let mut module = Module::new(root.path(), Mode::Inference).unwrap();
    let runtime = Runtime::new();

    thread::scope(|scope| {
        let (paused, wait) = mpsc::channel();
        let original = module.clone();
        let runtime = &runtime;
        let active = scope.spawn(move || {
            runtime.run(
                &original,
                Context::new().http(Box::new(Pause(paused))),
                "run",
            )
        });
        let resume = wait.recv_timeout(Duration::from_secs(5)).unwrap();

        fs::write(&value, "return 'new'").unwrap();
        fs::write(
            &init,
            "return { updated = function() assert(require('./b/B') == 'new') end }",
        )
        .unwrap();
        module = Module::new(root.path(), Mode::Inference).unwrap();
        root.close().unwrap();
        assert_eq!(module.entrypoints(), ["updated"]);
        runtime.run(&module, Context::new(), "updated").unwrap();
        resume.send(()).unwrap();
        active.join().unwrap().unwrap();
    });
}

#[cfg(unix)]
#[test]
fn imports_through_directory_links_stay_within_the_snapshot() {
    use std::os::unix::fs::symlink;

    let root = tempdir().unwrap();
    fs::create_dir(root.path().join("helpers")).unwrap();
    fs::write(root.path().join("helpers/value.luau"), "return 42").unwrap();
    symlink("helpers", root.path().join("alias")).unwrap();
    fs::write(
        root.path().join("init.luau"),
        "assert(require('./alias/value') == 42) return {}",
    )
    .unwrap();
    Module::new(root.path(), Mode::Inference).unwrap();

    symlink("..", root.path().join("helpers/loop")).unwrap();
    assert!(Module::new(root.path(), Mode::Inference).is_err());
}

#[test]
fn library_mode_applies_to_discovery_and_late_imports() {
    let root = tempdir().unwrap();
    let init = root.path().join("init.luau");
    fs::write(
        &init,
        r#"
        for _, name in {"file", "http", "json", "task"} do
            assert(require("@std/" .. name))
        end
        return { run = function() require("./helper")() end }
        "#,
    )
    .unwrap();
    fs::write(
        root.path().join("helper.luau"),
        r#"return function() require("@std/tensor/indexing") end"#,
    )
    .unwrap();

    let runtime = Runtime::new();
    let inference = Module::new(root.path(), Mode::Inference).unwrap();
    let extension = Module::new(root.path(), Mode::Extension).unwrap();
    runtime.run(&inference, Context::new(), "run").unwrap();
    let err = runtime.run(&extension, Context::new(), "run").unwrap_err();
    assert!(
        err.to_string()
            .contains("unknown standard module: @std/tensor/indexing"),
        "{err}"
    );

    for library in [
        "checkpoint",
        "cuda",
        "device",
        "nn",
        "safetensors",
        "tensor",
        "tensor/kernels/nvfp4",
    ] {
        fs::write(&init, format!("require('@std/{library}') return {{}}")).unwrap();
        Module::new(root.path(), Mode::Inference).unwrap();
        let err = Module::new(root.path(), Mode::Extension)
            .err()
            .expect("inference-only library");
        assert!(
            err.to_string()
                .contains(&format!("unknown standard module: @std/{library}")),
            "{err}"
        );
    }
}

#[test]
fn parent_components_are_invalid_even_inside_a_module_or_the_standard_library() {
    let root = tempdir().unwrap();
    fs::write(root.path().join("helper.luau"), "return {}").unwrap();
    fs::write(
        root.path().join("init.luau"),
        r#"
        assert(require("./helper") and require("@std/json"))
        for _, path in {"./nested/../helper", "@std/task/../json"} do
            local ok, err = pcall(require, path)
            assert(not ok and string.find(tostring(err), "invalid module path", 1, true), path)
        end
        return {}
        "#,
    )
    .unwrap();
    for mode in [Mode::Inference, Mode::Extension] {
        Module::new(root.path(), mode).unwrap();
    }
}
