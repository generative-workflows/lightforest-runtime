#![cfg_attr(not(test), expect(dead_code, reason = "no native File producer yet"))]

use std::sync::Arc;

use mlua::{Error, MetaMethod, Result, UserData, UserDataFields, UserDataMethods, Value};

use super::io::{Bytes, MAX_BUFFER_SIZE};
use crate::file::File;
use crate::runtime::Executor;
use crate::vm::scheduler;

const MAX_SAFE_INTEGER: u64 = (1 << 53) - 1;

fn argument(value: Value, name: &str) -> Result<Option<u64>> {
    match value {
        Value::Nil => Ok(None),
        Value::Integer(n) if (0..=MAX_SAFE_INTEGER as i64).contains(&n) => Ok(Some(n as u64)),
        Value::Number(n) if n.fract() == 0.0 && (0.0..=MAX_SAFE_INTEGER as f64).contains(&n) => {
            Ok(Some(n as u64))
        }
        _ => Err(Error::runtime(format!(
            "invalid file read {name}: expected a non-negative integer"
        ))),
    }
}

impl UserData for File {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "File");
    }

    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("len", |_, file, ()| {
            let size = file.len()?;
            if size > MAX_SAFE_INTEGER {
                return Err(Error::runtime("file size exceeds Luau integer precision"));
            }
            Ok(size)
        });
        methods.add_async_method(
            "read",
            |lua, file, (offset, length): (Value, Value)| async move {
                let offset = argument(offset, "offset")?.unwrap_or(0);
                let length = argument(length, "length")?;
                if length.is_some_and(|n| n > MAX_BUFFER_SIZE as u64) {
                    return Err(Error::runtime("read exceeds buffer size limit"));
                }

                let token = scheduler::token(&lua)?;
                let file = file.clone();
                let cancelled = token.clone();
                let read = lua
                    .app_data_ref::<Arc<Executor>>()
                    .ok_or_else(|| Error::runtime("file reads unavailable during initialization"))?
                    .handle()?
                    .spawn_blocking(move || {
                        // The task may have been cancelled while waiting for a worker.
                        if cancelled.is_cancelled() {
                            return Err(std::io::ErrorKind::Interrupted.into());
                        }
                        file.read(offset, length.map(|n| n as usize), MAX_BUFFER_SIZE)
                    });
                drop(lua);
                let result = token
                    .run_until_cancelled(read)
                    .await
                    .ok_or_else(|| Error::runtime("file read cancelled"))?;
                Ok(Bytes(result.map_err(Error::external)??))
            },
        );
    }
}
