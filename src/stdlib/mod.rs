mod device;
mod file;
mod fs;
mod http;
mod io;
mod json;
mod kernels;
mod process;
mod safetensors;
mod task;
mod tensor;

use mlua::{AppDataRef, Error, Lua, Result, Table};

use crate::runtime::Mode;
use crate::tensor::ExecutionContext;

pub fn install_context(lua: &Lua, mode: Mode) {
    if mode == Mode::Inference {
        lua.set_app_data(ExecutionContext::default());
    }
}

pub fn available(mode: Mode, library: &str) -> bool {
    match library {
        "file" | "http" | "io" | "json" | "task" => true,
        "fs" | "process" => mode == Mode::Extension,
        "checkpoint" | "cuda" | "device" | "nn" | "safetensors" | "tensor" => {
            mode == Mode::Inference
        }
        _ => false,
    }
}

fn execution(lua: &Lua) -> Result<AppDataRef<'_, ExecutionContext>> {
    lua.app_data_ref()
        .ok_or_else(|| Error::runtime("missing execution context"))
}

pub fn module(lua: &Lua, name: &str) -> Result<Option<Table>> {
    let module = match name {
        "@std/cuda" => device::cuda(lua)?,
        "@std/device" => device::module(lua)?,
        "@std/file" => file::module(lua)?,
        "@std/fs" => fs::module(lua)?,
        "@std/http" => http::module(lua)?,
        "@std/json" => json::module(lua)?,
        "@std/process" => process::module(lua)?,
        "@std/task" => task::module(lua)?,
        "@std/tensor" => tensor::module(lua)?,
        "@std/tensor/kernels/nvfp4" => kernels::nvfp4(lua)?,
        "@std/safetensors" => safetensors::module(lua)?,
        _ => return Ok(None),
    };
    module.set_readonly(true);
    Ok(Some(module))
}
