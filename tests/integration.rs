use std::fs;

use lightforest_runtime::{Context, FilesystemContext, Runtime};
use tempfile::tempdir;

fn run(source: &str, context: Context) {
    let dir = tempdir().unwrap();
    let init = format!("return {{ test = function()\n{source}\nend }}");
    fs::write(dir.path().join("init.luau"), init).unwrap();
    let mut runtime = Runtime::new();
    let (id, _) = runtime.add_module(dir.path()).unwrap();
    runtime.module(id).unwrap().run(context, "test").unwrap();
}

fn fixtures() -> Context {
    let filesystem = FilesystemContext::new()
        .mount("fixtures", "tests/fixtures")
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
    let mut runtime = Runtime::new();
    let (id, _) = runtime.add_module("tests/fixtures").unwrap();
    let module = runtime.module(id).unwrap();
    module.run(fixtures(), "mounted").unwrap();
    module.run(Context::new(), "disabled").unwrap();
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
