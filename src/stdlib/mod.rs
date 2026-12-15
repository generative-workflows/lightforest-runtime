mod device;
mod file;
mod http;
mod json;
mod kernels;
mod safetensors;
mod task;
mod tensor;

use mlua::{AppDataRef, Error, Lua, Result, Table};

use crate::tensor::ExecutionContext;

fn execution(lua: &Lua) -> Result<AppDataRef<'_, ExecutionContext>> {
    lua.app_data_ref()
        .ok_or_else(|| Error::runtime("missing execution context"))
}

pub fn module(lua: &Lua, name: &str) -> Result<Option<Table>> {
    let module = match name {
        "@std/cuda" => device::cuda(lua)?,
        "@std/device" => device::module(lua)?,
        "@std/http" => http::module(lua)?,
        "@std/json" => json::module(lua)?,
        "@std/task" => task::module(lua)?,
        "@std/tensor" => tensor::module(lua)?,
        "@std/tensor/kernels/nvfp4" => kernels::nvfp4(lua)?,
        "@std/safetensors" => safetensors::module(lua)?,
        _ => return Ok(None),
    };
    module.set_readonly(true);
    Ok(Some(module))
}
