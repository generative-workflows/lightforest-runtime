mod common;

use std::fs;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use lightforest_runtime::{
    Capabilities, FilesystemAccess, FilesystemContext, InstanceContext, Library, Runtime, mlua,
};
use tempfile::tempdir;

#[test]
fn standard_modules_are_importable_before_grants_are_installed() {
    let dir = tempdir().unwrap();
    fs::write(
        dir.path().join("init.luau"),
        r#"
        local modules = {}
        for _, name in {"file", "fs", "http", "io", "json", "process", "task"} do
            modules[name] = require("@std/" .. name)
            assert(table.isfrozen(modules[name]))
        end
        assert(modules.fs.open == modules.file.open)
        return { run = function()
            for name, module in modules do
                assert(require("@std/" .. name) == module)
            end
            assert(modules.json.decode("42") == 42)
        end }
    "#,
    )
    .unwrap();
    let module = Runtime::new().load_module(dir.path()).unwrap();
    common::call(&module, Capabilities::new(), "run").unwrap();
}

#[test]
fn module_owns_its_libraries_and_instantiates_them_in_each_vm() {
    let factories = Arc::new(AtomicUsize::new(0));
    let calls = factories.clone();
    let library = Library::new()
        .source(
            "editor",
            r#"
            local native = ...
            local state = require("@lib/internal/state")
            assert(state == require("./internal/state"))
            assert(table.isfrozen(native))
            return function()
                state.calls += 1
                return native.read(), state.calls
            end
        "#,
        )
        .source("internal/state", "return { calls = 0 }")
        .native("editor", move |lua: &mlua::Lua| {
            calls.fetch_add(1, Ordering::Relaxed);
            let table = lua.create_table()?;
            table.set(
                "read",
                lua.create_function(|lua, ()| {
                    Ok(InstanceContext::filesystem(lua)?
                        .open("/work/input")?
                        .metadata()?
                        .len())
                })?,
            )?;
            Ok(table)
        })
        .initialize(|lua| {
            assert!(InstanceContext::filesystem(lua).is_err());
            Ok(())
        });
    let dir = tempdir().unwrap();
    fs::write(dir.path().join("input"), "hello").unwrap();
    fs::write(
        dir.path().join("init.luau"),
        r#"
        local read = require("@tools/editor")
        assert(not pcall(read))
        return { run = function()
            local size, calls = read()
            assert(size == 5 and calls == 2)
        end }
    "#,
    )
    .unwrap();
    let module = Runtime::builder()
        .library("tools", library)
        .build()
        .unwrap()
        .load_module(dir.path())
        .unwrap();
    assert_eq!(factories.load(Ordering::Relaxed), 0);
    for _ in 0..2 {
        let fs = FilesystemContext::new()
            .mount("work", dir.path(), FilesystemAccess::ReadOnly)
            .unwrap();
        common::call(&module, Capabilities::new().filesystem(fs), "run").unwrap();
    }
    assert_eq!(factories.load(Ordering::Relaxed), 2);
}

#[test]
fn registration_validates_names_and_compiles_all_sources() {
    for name in ["", "lib", "self", "std", "@tools", "tools/edit"] {
        assert!(
            Runtime::builder()
                .library(name, Library::new())
                .build()
                .is_err(),
            "{name}"
        );
    }
    assert!(
        Runtime::builder()
            .library("tools", Library::new())
            .library("tools", Library::new())
            .build()
            .is_err()
    );

    for library in [
        Library::new().source("a/../b", "return {}"),
        Library::new()
            .source("editor", "return {}")
            .source("editor", "return {}"),
        Library::new()
            .native("editor", mlua::Lua::create_table)
            .native("editor", mlua::Lua::create_table),
    ] {
        assert!(
            Runtime::builder()
                .library("tools", library)
                .build()
                .is_err()
        );
    }

    let error = Runtime::builder()
        .library("tools", Library::new().source("broken", "return {"))
        .build()
        .err()
        .unwrap();
    assert!(error.to_string().contains("@tools/broken"), "{error}");
}

#[test]
fn library_imports_are_scoped_cached_and_lazy() {
    fn tools(value: i32) -> Library {
        Library::new()
            .source(
                "nested/editor",
                r#"
                return function()
                    local settings = require("@lib/settings")
                    assert(settings == require("./settingsAlias"))
                    return settings.value
                end
            "#,
            )
            .source("nested/settingsAlias", "return require('@lib/settings')")
            .native("settings", move |lua| {
                let settings = lua.create_table()?;
                settings.set("value", value)?;
                Ok(settings)
            })
            .native("unused", |_| Err(mlua::Error::runtime("unused factory")))
            .source("cycle", "return require('@lib/cycle')")
    }
    let dir = tempdir().unwrap();
    fs::write(
        dir.path().join("init.luau"),
        r#"
        local first = require("@a/nested/editor")
        return { test = function()
            assert(first() == 1 and require("@b/nested/editor")() == 2)
            assert(table.isfrozen(require("@a/settings")))
            assert(not pcall(require, "@lib/settings"))
            assert(not pcall(require, "@a/nested/../settings"))
            assert(not pcall(require, "@unregistered/settings"))
            local ok, err = pcall(require, "@a/cycle")
            assert(not ok and string.find(tostring(err), "circular require", 1, true))
        end }
    "#,
    )
    .unwrap();
    let runtime = Runtime::builder()
        .library("a", tools(1))
        .library("b", tools(2))
        .build()
        .unwrap();
    let module = runtime.load_module(dir.path()).unwrap();
    common::call(&module, Capabilities::new(), "test").unwrap();
}

#[test]
fn embedded_directory_resolves_init_and_sibling_modules() {
    let runtime = Runtime::builder()
        .library(
            "pkg",
            lightforest_runtime::include_library!("$CARGO_MANIFEST_DIR/tests/fixtures/library"),
        )
        .build()
        .unwrap();
    let dir = tempdir().unwrap();
    fs::write(
        dir.path().join("init.luau"),
        r#"
        local widget = require("@pkg/widget")
        return { run = function()
            assert(widget() == require("@pkg/widget/data"))
        end }
    "#,
    )
    .unwrap();
    let module = runtime.load_module(dir.path()).unwrap();
    common::call(&module, Capabilities::new(), "run").unwrap();
}
