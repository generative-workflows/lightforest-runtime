use std::io;
use std::sync::Arc;

use mlua::{Error, IntoLua, Lua, Result, Table, Value};

use super::file::checked_size;
use crate::runtime::{Executor, FilesystemContext, filesystem};
use crate::vm::scheduler;

pub fn string(value: Value) -> Result<String> {
    let Value::String(s) = value else {
        return Err(Error::runtime("expected a string"));
    };
    Ok(s.to_str()?.to_owned())
}

pub async fn blocking<T: Send + 'static>(
    lua: Lua,
    operation: impl FnOnce() -> io::Result<T> + Send + 'static,
) -> Result<T> {
    let token = scheduler::token(&lua)?;
    let cancelled = token.clone();
    let job = lua
        .app_data_ref::<Arc<Executor>>()
        .ok_or_else(|| Error::runtime("filesystem unavailable during initialization"))?
        .handle()?
        .spawn_blocking(move || {
            // A queued operation may be cancelled before a worker picks it up.
            if cancelled.is_cancelled() {
                return Err(io::ErrorKind::Interrupted.into());
            }
            operation()
        });
    drop(lua);
    let result = token
        .run_until_cancelled(job)
        .await
        .ok_or_else(|| Error::runtime("file operation cancelled"))?;
    Ok(result.map_err(Error::external)??)
}

pub async fn with_filesystem<T: Send + 'static>(
    lua: Lua,
    operation: impl FnOnce(&FilesystemContext) -> io::Result<T> + Send + 'static,
) -> Result<T> {
    let fs = lua
        .app_data_ref::<Arc<FilesystemContext>>()
        .ok_or_else(|| Error::runtime("filesystem unavailable during initialization"))?
        .clone();
    blocking(lua, move || operation(&fs)).await
}

struct Metadata(cap_std::fs::Metadata);

impl IntoLua for Metadata {
    fn into_lua(self, lua: &Lua) -> Result<Value> {
        let kind = if self.0.is_file() {
            "file"
        } else if self.0.is_dir() {
            "directory"
        } else {
            "other"
        };
        let size = checked_size(self.0.len())?;
        let table = lua.create_table()?;
        table.set("kind", kind)?;
        table.set("size", size)?;
        Ok(Value::Table(table))
    }
}

fn recursive(value: Value) -> Result<bool> {
    match value {
        Value::Nil => Ok(false),
        Value::Boolean(value) => Ok(value),
        _ => Err(Error::runtime("expected a boolean for recursive")),
    }
}

pub fn module(lua: &Lua) -> Result<Table> {
    let module = lua.create_table()?;
    module.set(
        "exists",
        lua.create_async_function(|lua, path| async move {
            let path = string(path)?;
            with_filesystem(lua, move |fs| filesystem::exists(fs, &path)).await
        })?,
    )?;
    module.set(
        "metadata",
        lua.create_async_function(|lua, path| async move {
            let path = string(path)?;
            with_filesystem(lua, move |fs| filesystem::metadata(fs, &path))
                .await
                .map(Metadata)
        })?,
    )?;
    module.set(
        "list",
        lua.create_async_function(|lua, path| async move {
            let path = string(path)?;
            with_filesystem(lua, move |fs| filesystem::list(fs, &path)).await
        })?,
    )?;
    module.set(
        "createDirectory",
        lua.create_async_function(|lua, (path, flag)| async move {
            let path = string(path)?;
            let recursive = recursive(flag)?;
            with_filesystem(lua, move |fs| {
                filesystem::create_directory(fs, &path, recursive)
            })
            .await
        })?,
    )?;
    module.set(
        "removeDirectory",
        lua.create_async_function(|lua, (path, flag)| async move {
            let path = string(path)?;
            let recursive = recursive(flag)?;
            with_filesystem(lua, move |fs| {
                filesystem::remove_directory(fs, &path, recursive)
            })
            .await
        })?,
    )?;
    module.set(
        "removeFile",
        lua.create_async_function(|lua, path| async move {
            let path = string(path)?;
            with_filesystem(lua, move |fs| filesystem::remove_file(fs, &path)).await
        })?,
    )?;
    module.set(
        "copy",
        lua.create_async_function(|lua, (from, to)| async move {
            let from = string(from)?;
            let to = string(to)?;
            with_filesystem(lua, move |fs| filesystem::copy(fs, &from, &to)).await
        })?,
    )?;
    module.set(
        "rename",
        lua.create_async_function(|lua, (from, to)| async move {
            let from = string(from)?;
            let to = string(to)?;
            with_filesystem(lua, move |fs| filesystem::rename(fs, &from, &to)).await
        })?,
    )?;
    Ok(module)
}
