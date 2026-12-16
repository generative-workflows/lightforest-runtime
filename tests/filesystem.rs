use std::fs;
use std::io::{Read, Write};

use lightforest_runtime::{Context, FilesystemAccess, FilesystemContext, Mode, Module, Runtime};
use tempfile::tempdir;

#[test]
fn mounts_expose_only_read_only_files_under_virtual_paths() {
    let root = tempdir().unwrap();
    fs::write(root.path().join("weights"), "model").unwrap();
    let fs = FilesystemContext::new()
        .mount("models", root.path(), FilesystemAccess::ReadOnly)
        .unwrap();
    let mut file = fs.open("/models/weights").unwrap();
    let mut data = String::new();
    file.read_to_string(&mut data).unwrap();
    assert_eq!(data, "model");
    assert!(file.write_all(b"bad").is_err());
    for path in [
        "models/weights",
        "/other/weights",
        "/models/../models/weights",
        "/models//weights",
        "/models/./weights",
        "/models/..\\weights",
    ] {
        assert!(fs.open(path).is_err(), "{path}");
    }
    assert!(
        fs.mount("models", root.path(), FilesystemAccess::ReadOnly)
            .is_err()
    );
    for name in [".", "..", "a/b", "a\\b", ""] {
        assert!(
            FilesystemContext::new()
                .mount(name, root.path(), FilesystemAccess::ReadOnly)
                .is_err()
        );
    }
}

#[cfg(unix)]
#[test]
fn symlinks_cannot_escape_a_mount() {
    let root = tempdir().unwrap();
    fs::create_dir(root.path().join("models")).unwrap();
    fs::write(root.path().join("secret"), "private").unwrap();
    std::os::unix::fs::symlink("../secret", root.path().join("models/link")).unwrap();
    let fs = FilesystemContext::new()
        .mount(
            "models",
            root.path().join("models"),
            FilesystemAccess::ReadOnly,
        )
        .unwrap();
    assert!(fs.open("/models/link").is_err());
}

fn compile(source: &str, mode: Mode) -> anyhow::Result<Module> {
    let dir = tempdir()?;
    fs::write(dir.path().join("init.luau"), source)?;
    Module::new(dir.path(), mode)
}

#[test]
fn only_extensions_can_load_fs() {
    let script = r#"assert(require("@std/fs")) return {}"#;
    let err = compile(script, Mode::Inference).err().unwrap();
    assert!(
        err.to_string().contains("unknown standard module: @std/fs"),
        "{err}"
    );
    compile(script, Mode::Extension).unwrap();
}

#[test]
fn extension_operations_respect_each_mount() {
    let input = tempdir().unwrap();
    let out = tempdir().unwrap();
    fs::write(input.path().join("source"), "hello").unwrap();
    let filesystem = FilesystemContext::new()
        .mount("in", input.path(), FilesystemAccess::ReadOnly)
        .unwrap()
        .mount("out", out.path(), FilesystemAccess::ReadWrite)
        .unwrap();
    let module = compile(include_str!("luau/fs.luau"), Mode::Extension).unwrap();
    Runtime::new()
        .run(&module, Context::new().filesystem(filesystem), "run")
        .unwrap();
    assert_eq!(fs::read(input.path().join("source")).unwrap(), b"hello");
    assert_eq!(fs::read(out.path().join("copy")).unwrap(), b"hello");
}

#[test]
fn global_access_is_explicit_and_excludes_mounts() {
    let root = tempdir().unwrap();
    assert!(
        FilesystemContext::global()
            .mount("out", root.path(), FilesystemAccess::ReadWrite)
            .is_err()
    );
    let source = r#"
        local fs = require("@std/fs")
        local root = [[$ROOT]]
        local path = root .. "/dir/log"
        return {
            denied = function()
                assert(not pcall(fs.open, path, "w"))
                assert(not pcall(fs.list, root))
            end,
            allowed = function()
                fs.createDirectory(root .. "/dir")
                local first = fs.open(path, "a")
                local other = fs.open(path, "a")
                first:write("one")
                other:write("two")
                first:write("three")
                assert(not pcall(function() first:read(0, 0) end))
                first:close()
                other:close()
                assert(fs.metadata(path).size == 11)
                assert(fs.list(root .. "/dir")[1] == "log")
                fs.copy(path, path .. ".copy")
                fs.rename(path .. ".copy", root .. "/saved")
                fs.removeFile(path)
                fs.removeDirectory(root .. "/dir")
                assert(not fs.exists(path))
            end,
        }
    "#;
    let source = source.replace("$ROOT", root.path().to_str().unwrap());
    let module = compile(&source, Mode::Extension).unwrap();
    let runtime = Runtime::new();
    runtime.run(&module, Context::new(), "denied").unwrap();
    let global = FilesystemContext::global();
    runtime
        .run(&module, Context::new().filesystem(global), "allowed")
        .unwrap();
    assert_eq!(fs::read(root.path().join("saved")).unwrap(), b"onetwothree");
}

#[cfg(unix)]
#[test]
fn writes_and_recursive_removal_cannot_escape_a_mount() {
    use std::os::unix::fs::symlink;

    let root = tempdir().unwrap();
    let outside = tempdir().unwrap();
    fs::write(outside.path().join("secret"), "safe").unwrap();
    symlink(outside.path(), root.path().join("link")).unwrap();
    let filesystem = FilesystemContext::new()
        .mount("out", root.path(), FilesystemAccess::ReadWrite)
        .unwrap()
        .mount("other", outside.path(), FilesystemAccess::ReadWrite)
        .unwrap();
    let module = compile(
        r#"
        local fs = require("@std/fs")
        return { run = function()
            assert(not pcall(fs.open, "/out/link/secret", "w"))
            assert(not pcall(fs.open, "/out/../secret", "w"))
            assert(not pcall(fs.removeFile, "/out/link/secret"))
            assert(not pcall(fs.createDirectory, "/out/link/sub", true))
            assert(not pcall(fs.copy, "/other/secret", "/out/link/copy"))
            assert(not pcall(fs.rename, "/other/secret", "/out/moved"))
            assert(not pcall(fs.removeDirectory, "/out", true))
            assert(not pcall(fs.removeDirectory, "/out", "yes"))
            fs.removeDirectory("/out/link", true)
        end }
    "#,
        Mode::Extension,
    )
    .unwrap();
    Runtime::new()
        .run(&module, Context::new().filesystem(filesystem), "run")
        .unwrap();
    assert_eq!(fs::read(outside.path().join("secret")).unwrap(), b"safe");
    assert!(!root.path().join("link").is_symlink());
}
