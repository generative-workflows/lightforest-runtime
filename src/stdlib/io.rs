use mlua::{
    Error, IntoLua, Lua, MetaMethod, Result, UserData, UserDataFields, UserDataMethods, Value,
};

use crate::native::io::{ReadStream, WriteStream};

pub const MAX_BUFFER_SIZE: usize = 1 << 30;

// Allocate Luau values only when the read completes. Suspended reads must
// not keep the VM alive.
pub struct Bytes(pub Vec<u8>);

impl IntoLua for Bytes {
    fn into_lua(self, lua: &Lua) -> Result<Value> {
        Ok(Value::Buffer(lua.create_buffer(self.0)?))
    }
}

struct Line(Vec<u8>);

impl IntoLua for Line {
    fn into_lua(self, lua: &Lua) -> Result<Value> {
        Ok(Value::String(lua.create_string(self.0)?))
    }
}

fn count(value: Value) -> Result<usize> {
    value
        .as_usize()
        .filter(|n| *n <= MAX_BUFFER_SIZE)
        .ok_or_else(|| {
            Error::runtime("expected a non-negative integer within the buffer size limit")
        })
}

pub fn input(value: Value) -> Result<Vec<u8>> {
    match value {
        Value::String(s) => Ok(s.as_bytes().to_vec()),
        Value::Buffer(b) => Ok(b.to_vec()),
        _ => Err(Error::runtime("expected a string or buffer")),
    }
}

impl UserData for ReadStream {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "ReadStream");
    }

    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_async_method_mut("read", |_, mut stream, max| async move {
            Ok(stream.read(count(max)?).await?.map(Bytes))
        });
        methods.add_async_method_mut("readExactly", |_, mut stream, len| async move {
            Ok(Bytes(stream.read_exactly(count(len)?).await?))
        });
        methods.add_async_method_mut("readLine", |_, mut stream, ()| async move {
            Ok(stream.read_line().await?.map(Line))
        });
    }
}

impl UserData for WriteStream {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "WriteStream");
    }

    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_async_method_mut("write", |_, mut stream, data| async move {
            let bytes = input(data)?;
            Ok(stream.write(&bytes).await?)
        });
        methods.add_async_method_mut("close", |_, mut stream, ()| async move {
            Ok(stream.close().await?)
        });
    }
}
