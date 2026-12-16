mod common;

use std::fs;

use lightforest_runtime::{Capabilities, FilesystemAccess, FilesystemContext, Runtime};
use tempfile::tempdir;

fn run(source: &str, context: Capabilities) {
    let dir = tempdir().unwrap();
    let init = format!("return {{ test = function()\n{source}\nend }}");
    fs::write(dir.path().join("init.luau"), init).unwrap();
    let runtime = Runtime::new();
    let module = runtime.load_module(dir.path()).unwrap();
    common::call(&module, context, "test").unwrap();
}

#[test]
fn json() {
    run(include_str!("luau/json.luau"), Capabilities::new());
}

#[test]
fn files_open_on_a_read_only_mount() {
    let dir = tempdir().unwrap();
    fs::write(dir.path().join("vocab"), "abc").unwrap();
    let filesystem = FilesystemContext::new()
        .mount("models", dir.path(), FilesystemAccess::ReadOnly)
        .unwrap();
    run(
        r#"
        local file = require("@std/file")
        local f = file.open("/models/vocab")
        assert(buffer.tostring(f:read()) == "abc")
        f:close()
        f:close()
        assert(not pcall(function() f:read() end))
        assert(not pcall(function() f:len() end))
        for _, mode in {"r+", "w", "w+", "a", "a+", "x", "x+"} do
            assert(not pcall(file.open, "/models/vocab", mode))
            assert(not pcall(file.open, "/models/new", mode))
        end
        assert(not pcall(file.open, "/models/../vocab"))
        "#,
        Capabilities::new().filesystem(filesystem),
    );
    assert_eq!(fs::read(dir.path().join("vocab")).unwrap(), b"abc");
    assert!(!dir.path().join("new").exists());
}

#[test]
fn writable_mounts_support_sequential_and_positional_writes() {
    let dir = tempdir().unwrap();
    let filesystem = FilesystemContext::new()
        .mount("out", dir.path(), FilesystemAccess::ReadWrite)
        .unwrap();
    run(
        include_str!("luau/write.luau"),
        Capabilities::new().filesystem(filesystem),
    );
    assert_eq!(fs::read(dir.path().join("data")).unwrap(), b"XYZ\0!1");
}
