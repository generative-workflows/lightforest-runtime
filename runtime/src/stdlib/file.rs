#[cfg(test)]
mod tests;

use super::fs::{blocking, string, with_filesystem};
use super::io::{Bytes, MAX_BUFFER_SIZE, input};
use crate::native::filesystem::{self, File, OpenMode};
use crate::runtime::Executor;
use lightforest_scheduler::cancellation_token;
use mlua::{
    Error, IntoLua, Lua, MetaMethod, Result, Table, UserData, UserDataFields, UserDataMethods,
    Value,
};
use std::sync::Arc;

const MAX_SAFE_INTEGER: u64 = (1 << 53) - 1;

fn argument(value: Value, name: &str) -> Result<Option<u64>> {
    match value {
        Value::Nil => Ok(None),
        Value::Integer(n) if (0..=MAX_SAFE_INTEGER as i64).contains(&n) => Ok(Some(n as u64)),
        Value::Number(n) if n.fract() == 0.0 && (0.0..=MAX_SAFE_INTEGER as f64).contains(&n) => {
            Ok(Some(n as u64))
        }
        _ => Err(Error::runtime(format!(
            "invalid file {name}: expected a non-negative integer"
        ))),
    }
}

fn required(value: Value, name: &str) -> Result<u64> {
    argument(value, name)?.ok_or_else(|| Error::runtime(format!("missing file {name}")))
}

pub fn checked_size(size: u64) -> Result<u64> {
    if size > MAX_SAFE_INTEGER {
        return Err(Error::runtime("file size exceeds Luau integer precision"));
    }
    Ok(size)
}

struct Handle(Option<File>);

impl Handle {
    fn file(&self) -> Result<&File> {
        self.0
            .as_ref()
            .ok_or_else(|| Error::runtime("file is closed"))
    }
}

impl IntoLua for File {
    fn into_lua(self, lua: &Lua) -> Result<Value> {
        Handle(Some(self)).into_lua(lua)
    }
}

impl UserData for Handle {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "File");
    }

    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("len", |_, handle, ()| checked_size(handle.file()?.len()?));
        methods.add_async_method(
            "read",
            |lua, handle, (offset, length): (Value, Value)| async move {
                let offset = argument(offset, "offset")?.unwrap_or(0);
                let length = argument(length, "length")?;
                if length.is_some_and(|n| n > MAX_BUFFER_SIZE as u64) {
                    return Err(Error::runtime("read exceeds buffer size limit"));
                }

                let file = handle.file()?.clone();
                drop(handle);
                blocking(lua, move || {
                    file.read(offset, length.map(|n| n as usize), MAX_BUFFER_SIZE)
                })
                .await
                .map(Bytes)
            },
        );
        methods.add_async_method("write", |lua, handle, data| async move {
            let file = handle.file()?.clone();
            let bytes = input(data)?;
            let token = cancellation_token(&lua)?;
            let executor = lua
                .app_data_ref::<Arc<Executor>>()
                .ok_or_else(|| Error::runtime("file writes unavailable during initialization"))?
                .clone();
            drop(handle);
            drop(lua);
            Ok(file.write(executor.handle()?, bytes, token).await?)
        });
        methods.add_async_method(
            "writeAt",
            |lua, handle, (data, offset): (Value, Value)| async move {
                let file = handle.file()?.clone();
                drop(handle);
                let offset = required(offset, "offset")?;
                let bytes = input(data)?;
                blocking(lua, move || file.write_at(&bytes, offset)).await
            },
        );
        methods.add_async_method("setLen", |lua, handle, length| async move {
            let file = handle.file()?.clone();
            drop(handle);
            let length = required(length, "length")?;
            blocking(lua, move || file.set_len(length)).await
        });
        methods.add_method_mut("close", |_, handle, ()| {
            handle.0.take();
            Ok(())
        });
    }
}

pub fn module(lua: &Lua) -> Result<Table> {
    let module = lua.create_table()?;
    module.set(
        "open",
        lua.create_async_function(|lua, (path, mode): (Value, Value)| async move {
            let path = string(path)?;
            let mode = match mode {
                Value::Nil => OpenMode::Read,
                mode => match string(mode)?.as_str() {
                    "r" => OpenMode::Read,
                    "r+" => OpenMode::Update,
                    "w" => OpenMode::Write,
                    "w+" => OpenMode::WriteRead,
                    "a" => OpenMode::Append,
                    "a+" => OpenMode::AppendRead,
                    "x" => OpenMode::CreateNew,
                    "x+" => OpenMode::CreateNewRead,
                    _ => return Err(Error::runtime("invalid file mode")),
                },
            };
            with_filesystem(lua, move |fs| {
                Ok(File::new(filesystem::open(fs, &path, mode)?, mode))
            })
            .await
        })?,
    )?;
    Ok(module)
}
