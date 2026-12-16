use std::sync::Arc;

use mlua::{Error, Lua, Result, Table, UserData, UserDataMethods};

use crate::{FilesystemContext, safetensors::Weights, tensor::Device};

impl UserData for Weights {
    fn add_methods<M: UserDataMethods<Self>>(m: &mut M) {
        m.add_method("keys", |_, file, ()| Ok(file.header().offset_keys()));
        m.add_method("has", |_, file, name: String| {
            Ok(file.header().info(&name).is_some())
        });
        m.add_method("metadata", |_, file, ()| {
            Ok(file.header().metadata().clone().unwrap_or_default())
        });
        m.add_method("tensor", |_, file, name: String| {
            file.tensor(&name).map_err(Error::external)
        });
        m.add_method("readBytes", |lua, file, name: String| {
            lua.create_buffer(file.read_bytes(&name).map_err(Error::external)?)
        });
    }
}

pub fn module(lua: &Lua) -> Result<Table> {
    let module = lua.create_table()?;
    module.set(
        "map",
        lua.create_function(|lua, (path, device): (String, Device)| {
            let file = lua
                .app_data_ref::<Arc<FilesystemContext>>()
                .ok_or_else(|| Error::runtime("filesystem unavailable during initialization"))?
                .open(&path)?;
            Weights::map(file, device).map_err(Error::external)
        })?,
    )?;
    Ok(module)
}
