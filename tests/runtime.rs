use std::fs;

use lightforest_runtime::{Context, Runtime};
use tempfile::tempdir;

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
    let mut runtime = Runtime::new();
    let (id, names) = runtime.add_module(root.path()).unwrap();
    assert_eq!(names, ["other", "run"]);
    let module = runtime.module(id).unwrap();
    module.run(Context::new(), "run").unwrap();
    module.run(Context::new(), "run").unwrap();
    assert!(module.run(Context::new(), "missing").is_err());
}

#[test]
fn registration_requires_a_directory_and_named_functions() {
    let mut runtime = Runtime::new();
    let root = tempdir().unwrap();
    let init = root.path().join("init.luau");
    assert!(runtime.add_module(root.path()).is_err());
    for body in [
        "return 42",
        "return { 1 }",
        "return { function() end }",
        "return { bad = true }",
    ] {
        fs::write(&init, body).unwrap();
        assert!(runtime.add_module(root.path()).is_err());
    }
    fs::write(&init, "return { ok = function() end }").unwrap();
    assert!(runtime.add_module(&init).is_err());
    let (id, _) = runtime.add_module(root.path()).unwrap();
    assert!(Runtime::new().module(id).is_err());
    fs::write(&init, "return { another = function() end }").unwrap();
    assert!(
        runtime
            .module(id)
            .unwrap()
            .run(Context::new(), "another")
            .is_err()
    );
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
    assert!(Runtime::new().add_module(dir).is_err());
}

#[test]
fn entrypoints_and_tasks_are_yieldable_and_preserve_immediate_results() {
    let root = tempdir().unwrap();
    fs::write(
        root.path().join("init.luau"),
        include_str!("luau/task.luau"),
    )
    .unwrap();
    let mut runtime = Runtime::new();
    let (id, _) = runtime.add_module(root.path()).unwrap();
    runtime
        .module(id)
        .unwrap()
        .run(Context::new(), "run")
        .unwrap();
}
