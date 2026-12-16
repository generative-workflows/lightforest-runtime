use std::fs;

use lightforest_runtime::{Context, FilesystemAccess, FilesystemContext, Mode, Module, Runtime};
use tempfile::tempdir;

fn run(source: &str, context: Context) {
    let dir = tempdir().unwrap();
    let init = format!("return {{ test = function()\n{source}\nend }}");
    fs::write(dir.path().join("init.luau"), init).unwrap();
    let runtime = Runtime::new();
    let module = Module::new(dir.path(), Mode::Inference).unwrap();
    runtime.run(&module, context, "test").unwrap();
}

fn fixtures() -> Context {
    let filesystem = FilesystemContext::new()
        .mount("fixtures", "tests/fixtures", FilesystemAccess::ReadOnly)
        .unwrap();
    Context::new().filesystem(filesystem)
}

#[test]
fn json() {
    run(include_str!("luau/json.luau"), Context::new());
}

#[test]
fn embedded_modules_and_tensor_operations() {
    run(include_str!("luau/tensor.luau"), Context::new());
}

#[test]
fn devices_and_transfers() {
    run(include_str!("luau/device.luau"), fixtures());
}

#[test]
fn cuda_attention() {
    run(
        r#"
        local device = require("@std/device")
        if not device.isAvailable("cuda") then return end
        local tensor = require("@std/tensor")
        local gpu = device.current("cuda")
        local heads = tensor.ones({1, 1, 2, 2}, "f32", gpu)
        assert(tensor.scaled_dot_product_attention(heads, heads, heads).device == gpu)
    "#,
        Context::new(),
    );
}

#[test]
fn tensor_indexing() {
    run(include_str!("luau/indexing.luau"), Context::new());
}

#[test]
fn nvfp4_quantization() {
    run(include_str!("luau/nvfp4.luau"), fixtures());
}

#[test]
fn transformer() {
    run(include_str!("transformer.luau"), fixtures());
}

#[test]
fn module_sources_and_invocation_mounts_are_independent() {
    let runtime = Runtime::new();
    let module = Module::new("tests/fixtures", Mode::Inference).unwrap();
    runtime.run(&module, fixtures(), "mounted").unwrap();
    runtime.run(&module, Context::new(), "disabled").unwrap();
}

#[test]
fn custom_tensor_protocol() {
    run(include_str!("luau/protocol.luau"), Context::new());
}

#[test]
fn mapped_tensor_can_dispatch_before_explicit_tensor_import() {
    run(
        r#"
        local file = require("@std/safetensors").map("/fixtures/tiny.safetensors", "cpu")
        local weight = file:tensor("norm.weight")
        local custom = setmetatable({ dtype = weight.dtype }, {
            __tensor = { dequantize = function() return weight end },
        })
        assert((weight + custom).shape[1] == 2)
    "#,
        fixtures(),
    );
}

#[test]
fn inference_can_read_files_on_a_read_only_mount() {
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
        Context::new().filesystem(filesystem),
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
        Context::new().filesystem(filesystem),
    );
    assert_eq!(fs::read(dir.path().join("data")).unwrap(), b"XYZ\0!1");
}
