use std::fs;

use lightforest_runtime::{
    Capabilities, FilesystemAccess, FilesystemContext, InstanceConfig, Module, Runtime,
};
use tempfile::tempdir;

fn runtime() -> Runtime {
    let builder = Runtime::builder().library("compute", lightforest_compute::library());
    #[cfg(feature = "media")]
    let builder = builder.library("media", lightforest_media_luau::library());
    builder.build().unwrap()
}

fn call(module: &Module, grants: Capabilities, name: &str) {
    let mut instance = module
        .instantiate(InstanceConfig::new().capabilities(grants))
        .unwrap();
    let function = instance.exports().get(name).unwrap();
    futures_lite::future::block_on(instance.call::<()>(function, ())).unwrap();
}

fn run(source: &str, context: Capabilities) {
    let dir = tempdir().unwrap();
    let init = format!("return {{ test = function()\n{source}\nend }}");
    fs::write(dir.path().join("init.luau"), init).unwrap();
    let runtime = runtime();
    let module = runtime.load_module(dir.path()).unwrap();
    call(&module, context, "test");
}

fn fixtures() -> Capabilities {
    let filesystem = FilesystemContext::new()
        .mount("fixtures", "tests/fixtures", FilesystemAccess::ReadOnly)
        .unwrap();
    Capabilities::new().filesystem(filesystem)
}

#[test]
fn embedded_modules_and_tensor_operations() {
    run(include_str!("luau/tensor.luau"), Capabilities::new());
}

#[cfg(feature = "media")]
#[test]
fn media_constructors() {
    run(include_str!("luau/media.luau"), Capabilities::new());
}

#[cfg(not(feature = "media"))]
#[test]
fn media_constructors_are_optional() {
    run(
        r#"
        local tensor = require("@compute/tensor")
        assert(tensor.fromImage == nil and tensor.fromVideo == nil and tensor.fromAudio == nil)
    "#,
        Capabilities::new(),
    );
}

#[test]
fn devices_and_transfers() {
    run(include_str!("luau/device.luau"), fixtures());
}

#[test]
fn cuda_attention() {
    run(
        r#"
        local device = require("@compute/device")
        if not device.isAvailable("cuda") then return end
        local tensor = require("@compute/tensor")
        local gpu = device.current("cuda")
        local heads = tensor.ones({1, 1, 2, 2}, "f32", gpu)
        assert(tensor.scaled_dot_product_attention(heads, heads, heads).device == gpu)
    "#,
        Capabilities::new(),
    );
}

#[test]
fn spatial_operations_on_available_devices() {
    run(include_str!("luau/spatial.luau"), Capabilities::new());
}

#[test]
fn tensor_indexing() {
    run(include_str!("luau/indexing.luau"), Capabilities::new());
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
fn module_sources_and_instance_mounts_are_independent() {
    let runtime = runtime();
    let module = runtime.load_module("tests/fixtures").unwrap();
    call(&module, fixtures(), "mounted");
    call(&module, Capabilities::new(), "disabled");
}

#[test]
fn custom_tensor_protocol() {
    run(include_str!("luau/protocol.luau"), Capabilities::new());
}

#[test]
fn mapped_tensor_can_dispatch_before_explicit_tensor_import() {
    run(
        r#"
        local file = require("@compute/safetensors").map("/fixtures/tiny.safetensors", "cpu")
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
fn inference_imports_and_tensor_dispatch_follow_the_registered_namespace() {
    let dir = tempdir().unwrap();
    fs::write(
        dir.path().join("init.luau"),
        r#"
        local weights = require("@ml/safetensors")
        return { test = function()
            local w = weights.map("/fixtures/tiny.safetensors", "cpu"):tensor("norm.weight")
            assert(w[1])
            local tensor = require("@ml/tensor")
            assert(tensor.ones({3}, "f32", "cpu").shape[1] == 3)
            assert(require("@ml/checkpoint") and require("@ml/nn"))
        end }
    "#,
    )
    .unwrap();
    let runtime = Runtime::builder()
        .library("ml", lightforest_compute::library())
        .build()
        .unwrap();
    let module = runtime.load_module(dir.path()).unwrap();
    call(&module, fixtures(), "test");
}
