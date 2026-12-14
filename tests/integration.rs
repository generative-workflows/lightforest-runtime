use std::path::Path;

use lightforest_runtime::{Program, ProgramContext};

#[test]
fn embedded_modules_and_tensor_operations() {
    let program = Program::new(ProgramContext::builder().build().unwrap()).unwrap();
    program.execute(include_str!("luau/tensor.luau")).unwrap();
    assert!(program.execute("require('./luau/tensor')").is_err());
    assert!(
        program
            .execute("require('@std/safetensors').map('weights', 'cpu')")
            .is_err()
    );
}

fn program_with_fixtures() -> Program {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
    Program::new(ProgramContext::builder().root(root).build().unwrap()).unwrap()
}

#[test]
fn devices_and_transfers() {
    let program = program_with_fixtures();
    program.execute(include_str!("luau/device.luau")).unwrap();
}

#[test]
fn cuda_attention() {
    let program = Program::new(ProgramContext::builder().build().unwrap()).unwrap();
    program
        .execute(
            r#"
        local device = require("@std/device")
        if not device.isAvailable("cuda") then return end
        local tensor = require("@std/tensor")
        local gpu = device.current("cuda")
        local heads = tensor.ones({1, 1, 2, 2}, "f32", gpu)
        assert(tensor.scaled_dot_product_attention(heads, heads, heads).device == gpu)
        require("@std/cuda").synchronize(gpu)
    "#,
        )
        .unwrap();
}

#[test]
fn tensor_indexing() {
    let program = Program::new(ProgramContext::builder().build().unwrap()).unwrap();
    program.execute(include_str!("luau/indexing.luau")).unwrap();
}

#[test]
fn nvfp4_quantization() {
    let program = program_with_fixtures();
    program.execute(include_str!("luau/nvfp4.luau")).unwrap();
}

#[test]
fn transformer() {
    let program = program_with_fixtures();
    program.execute(include_str!("transformer.luau")).unwrap();
}

#[test]
fn filesystem_modules_share_the_program_root() {
    let program = program_with_fixtures();
    program
        .execute(
            "local helper = require('./fixtures/helper')
            assert(require('./fixtures/nested')() == helper)
            assert(require('./fixtures/nested/child') == helper)
            assert(not pcall(require, 'fixtures.helper'))
            assert(not pcall(require, 'std.tensor'))
            assert(not pcall(require, '@std/../fixtures/helper'))",
        )
        .unwrap();
    assert!(program.execute("require('../escape')").is_err());
    assert!(
        program
            .execute("require('@std/safetensors').map('../Cargo.toml', 'cpu')")
            .is_err()
    );
}

#[test]
fn programs_have_independent_module_caches() {
    let first = Program::new(ProgramContext::builder().build().unwrap()).unwrap();
    let second = Program::new(ProgramContext::builder().build().unwrap()).unwrap();
    first
        .execute("require('@std/tensor').marker = true")
        .unwrap();
    first
        .execute("assert(require('@std/tensor').marker)")
        .unwrap();
    second
        .execute("assert(require('@std/tensor').marker == nil)")
        .unwrap();
}

#[test]
fn custom_tensor_protocol() {
    let program = Program::new(ProgramContext::builder().build().unwrap()).unwrap();
    program.execute(include_str!("luau/protocol.luau")).unwrap();
}

#[test]
fn mapped_tensor_can_dispatch_before_explicit_tensor_import() {
    let program = program_with_fixtures();
    program
        .execute(
            r#"
        local file = require("@std/safetensors").map("fixtures/tiny.safetensors", "cpu")
        local weight = file:tensor("norm.weight")
        local custom = setmetatable({ dtype = weight.dtype }, {
            __tensor = { dequantize = function() return weight end },
        })
        assert((weight + custom).shape[1] == 2)
    "#,
        )
        .unwrap();
}
