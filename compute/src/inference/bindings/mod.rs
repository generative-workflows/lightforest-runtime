mod device;
mod kernels;
#[cfg(feature = "media")]
mod media;
mod safetensors;
mod tensor;

use lightforest_runtime::mlua::{AppDataRef, Error, Lua, Result};
use lightforest_runtime::{Library, include_library};

use crate::inference::tensor::ExecutionContext;

fn execution(lua: &Lua) -> Result<AppDataRef<'_, ExecutionContext>> {
    lua.app_data_ref()
        .ok_or_else(|| Error::runtime("missing execution context"))
}

/// Compose tensor, device and model modules under a namespace chosen by the host.
pub fn library() -> Library {
    include_library!("$CARGO_MANIFEST_DIR/luau")
        .native("tensor", tensor::module)
        .native("device", device::module)
        .native("cuda", device::cuda)
        .native("safetensors", safetensors::module)
        .native("tensor/kernels/nvfp4", kernels::nvfp4)
        .initialize(|lua| {
            lua.set_app_data(ExecutionContext::default());
            Ok(())
        })
}
