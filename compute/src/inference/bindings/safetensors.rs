use lightforest_runtime::mlua::{
    Error, FromLua, Lua, Result, Table, UserData, UserDataMethods, Value,
};
use lightforest_runtime::{File, InstanceContext};

use crate::inference::{safetensors::Weights, tensor::Device};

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
        lua.create_function(|lua, (source, device): (Value, Device)| {
            let file = match source {
                Value::String(path) => {
                    File::from(InstanceContext::filesystem(lua)?.open(&path.to_str()?)?)
                }
                value => File::from_lua(value, lua)?,
            };
            Weights::map(file, device).map_err(Error::external)
        })?,
    )?;
    Ok(module)
}
