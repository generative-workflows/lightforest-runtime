#[cfg(test)]
mod tests;

use super::fs::{blocking, string, with_filesystem};
use super::io::{Bytes, MAX_BUFFER_SIZE, input};
use crate::native::filesystem::{self, File, OpenMode};
use crate::runtime::Executor;
use lightforest_scheduler::cancellation_token;
use mlua::{
    Error, FromLua, IntoLua, Lua, MetaMethod, Result, Table, UserData, UserDataFields,
    UserDataMethods, UserDataRef, Value,
};
use positioned_io::WriteAt;
use std::io::{self, Write};
use std::sync::Arc;
use tokio::sync::{mpsc, oneshot};
use tokio::task::spawn_blocking;
use tokio_util::sync::CancellationToken;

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

// Only the file crosses VMs. Each Luau handle owns its sequential writer.
enum Handle {
    Open {
        file: File,
        writes: Option<mpsc::UnboundedSender<WriteRequest>>,
    },
    Closed,
}

struct WriteRequest {
    bytes: Vec<u8>,
    cancel: CancellationToken,
    done: oneshot::Sender<io::Result<()>>,
}

async fn write_loop(
    mut writer: impl Write + Send + 'static,
    mut requests: mpsc::UnboundedReceiver<WriteRequest>,
) {
    while let Some(request) = requests.recv().await {
        let job = spawn_blocking(move || {
            let result = if request.cancel.is_cancelled() {
                Err(io::ErrorKind::Interrupted.into())
            } else {
                writer.write_all(&request.bytes)
            };
            let _ = request.done.send(result);
            writer
        });
        let Ok(next) = job.await else { break };
        writer = next;
    }
}

impl Handle {
    fn file(&self) -> Result<&File> {
        match self {
            Self::Open { file, .. } => Ok(file),
            Self::Closed => Err(Error::runtime("file is closed")),
        }
    }

    fn writer(&mut self, lua: &Lua) -> Result<&mpsc::UnboundedSender<WriteRequest>> {
        let Self::Open { file, writes } = self else {
            return Err(Error::runtime("file is closed"));
        };
        if let Some(tx) = writes {
            return Ok(tx);
        }
        let writer = filesystem::writer(file.clone())?;
        let (tx, rx) = mpsc::unbounded_channel();
        lua.app_data_ref::<Arc<Executor>>()
            .ok_or_else(|| Error::runtime("file writes unavailable during initialization"))?
            .handle()?
            .spawn(write_loop(writer, rx));
        Ok(writes.insert(tx))
    }
}

impl FromLua for File {
    fn from_lua(value: Value, lua: &Lua) -> Result<Self> {
        Ok(UserDataRef::<Handle>::from_lua(value, lua)?.file()?.clone())
    }
}

impl IntoLua for File {
    fn into_lua(self, lua: &Lua) -> Result<Value> {
        Handle::Open {
            file: self,
            writes: None,
        }
        .into_lua(lua)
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
        methods.add_async_method_mut("write", |lua, mut handle, data| async move {
            let bytes = input(data)?;
            let cancel = cancellation_token(&lua)?;
            let tx = handle.writer(&lua)?;
            let (done, result) = oneshot::channel();
            tx.send(WriteRequest {
                bytes,
                cancel,
                done,
            })
            .map_err(|_| Error::runtime("file writer stopped"))?;
            drop(handle);
            drop(lua);
            Ok(result.await.map_err(Error::external)??)
        });
        methods.add_async_method(
            "writeAt",
            |lua, handle, (data, offset): (Value, Value)| async move {
                let mut file = handle.file()?.clone();
                drop(handle);
                let offset = required(offset, "offset")?;
                let bytes = input(data)?;
                blocking(lua, move || file.write_all_at(offset, &bytes)).await
            },
        );
        methods.add_async_method("setLen", |lua, handle, length| async move {
            let file = handle.file()?.clone();
            drop(handle);
            let length = required(length, "length")?;
            blocking(lua, move || file.set_len(length)).await
        });
        methods.add_method_mut("close", |_, handle, ()| {
            *handle = Handle::Closed;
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
