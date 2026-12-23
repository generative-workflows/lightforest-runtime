//! Values exchanged by callers and scripts, and their Luau representations.

use std::collections::{HashMap, HashSet};
use std::ffi::c_void;

use bytes::Bytes;
use lightforest_runtime::mlua::{
    Error, FromLua, IntoLua, Lua, LuaString, Result, Table, Value as LuaValue,
};
use lightforest_runtime::{File, JsonShape, JsonValue, ReadStream, WriteStream};
use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use tokio::io::{self, DuplexStream};

/// Optional discovery metadata. Schemas describe the interface and do not
/// participate in transferring values between VMs.
#[derive(Clone, Default, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Descriptor {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config: Option<Json>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input: Option<Json>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<Json>,
}

/// Named arguments or results, independent of any Luau VM.
pub type Fields = HashMap<String, Value>;

/// A job owns its data. Open files retain their original access mode.
pub enum Value {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Value>),
    Object(Fields),
    Blob(Bytes),
    /// The open file and its permissions. Each consumer chooses its own offsets.
    File(File),
}

#[derive(Default)]
pub struct Request {
    /// Visible to init only.
    pub config: Fields,
    /// Visible to run only.
    pub input: Fields,
}

fn lift(lua: &Lua, value: LuaValue, parents: &mut HashSet<*const c_void>) -> Result<Value> {
    Ok(match value {
        LuaValue::Boolean(b) => Value::Bool(b),
        LuaValue::Integer(i) => Value::Number(i as f64),
        LuaValue::Number(n) if n.is_finite() => Value::Number(n),
        LuaValue::Number(_) => return Err(Error::runtime("non-finite number")),
        LuaValue::String(s) => Value::String(s.to_str()?.to_owned()),
        LuaValue::Buffer(b) => Value::Blob(b.to_vec().into()),
        LuaValue::UserData(ref data) if JsonValue::is_null(data) => Value::Null,
        LuaValue::UserData(_) => Value::File(lua.unpack(value)?),
        LuaValue::Table(t) => {
            if parents.len() >= 127 {
                return Err(Error::runtime("compute value is too deeply nested"));
            }
            if !parents.insert(t.to_pointer()) {
                return Err(Error::runtime("cyclic compute value"));
            }
            let result = match JsonValue::shape(lua, &t)? {
                JsonShape::Invalid(reason) => return Err(Error::runtime(reason)),
                JsonShape::Array(len) => {
                    let mut items = Vec::with_capacity(len);
                    for i in 1..=len {
                        items.push(lift(lua, t.raw_get(i)?, parents)?);
                    }
                    Value::Array(items)
                }
                JsonShape::Object => {
                    let mut fields = Fields::new();
                    for pair in t.pairs::<LuaString, LuaValue>() {
                        let (name, item) = pair?;
                        fields.insert(name.to_str()?.to_owned(), lift(lua, item, parents)?);
                    }
                    Value::Object(fields)
                }
            };
            parents.remove(&t.to_pointer());
            result
        }
        _ => {
            return Err(Error::runtime(format!(
                "unsupported compute value {}",
                value.type_name()
            )));
        }
    })
}

impl FromLua for Value {
    fn from_lua(value: LuaValue, lua: &Lua) -> Result<Self> {
        lift(lua, value, &mut HashSet::new())
    }
}

impl IntoLua for Value {
    fn into_lua(self, lua: &Lua) -> Result<LuaValue> {
        match self {
            Self::Null => JsonValue(Json::Null).into_lua(lua),
            Self::Bool(b) => b.into_lua(lua),
            Self::Number(n) if n.is_finite() => n.into_lua(lua),
            Self::Number(_) => Err(Error::runtime("non-finite number")),
            Self::String(s) => s.into_lua(lua),
            Self::Blob(bytes) => Ok(LuaValue::Buffer(lua.create_buffer(bytes)?)),
            Self::File(file) => file.into_lua(lua),
            Self::Object(fields) => fields.into_lua(lua),
            Self::Array(items) => {
                let table = JsonValue::array(lua, items.len())?;
                for (i, value) in items.into_iter().enumerate() {
                    table.raw_set(i + 1, value)?;
                }
                Ok(LuaValue::Table(table))
            }
        }
    }
}

fn fields(lua: &Lua, value: LuaValue, name: &str) -> Result<Fields> {
    if value.is_nil() {
        return Ok(Fields::new());
    }
    match Value::from_lua(value, lua)? {
        Value::Object(fields) => Ok(fields),
        _ => Err(Error::runtime(format!("expected named {name} fields"))),
    }
}

impl FromLua for Request {
    fn from_lua(value: LuaValue, lua: &Lua) -> Result<Self> {
        let request = Table::from_lua(value, lua)?;
        for key in request.pairs::<LuaValue, LuaValue>() {
            let (key, _) = key?;
            if !matches!(key, LuaValue::String(k) if k == "config" || k == "input") {
                return Err(Error::runtime(
                    "expected a request with config and input fields",
                ));
            }
        }
        Ok(Self {
            config: fields(lua, request.raw_get("config")?, "config")?,
            input: fields(lua, request.raw_get("input")?, "input")?,
        })
    }
}

/// A script with no outputs may simply return.
pub struct Output(pub Fields);

impl FromLua for Output {
    fn from_lua(value: LuaValue, lua: &Lua) -> Result<Self> {
        fields(lua, value, "output").map(Self)
    }
}

/// Expose each direction independently so one coroutine can read while another writes.
pub struct Socket(pub DuplexStream);

impl IntoLua for Socket {
    fn into_lua(self, lua: &Lua) -> Result<LuaValue> {
        let (reader, writer) = io::split(self.0);
        let socket = lua.create_table()?;
        socket.set("reader", ReadStream::new(reader))?;
        socket.set("writer", WriteStream::new(writer))?;
        socket.set_readonly(true);
        Ok(LuaValue::Table(socket))
    }
}
