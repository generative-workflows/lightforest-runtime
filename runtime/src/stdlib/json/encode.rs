use std::collections::HashSet;
use std::ffi::c_void;
use std::fmt::{Display, Write};

use mlua::{Error, LuaString, Result, Table, Value};
use serde_json::{Map, Number, Value as Json};

use super::table::{self, JsonNull, Shape};

// serde_json's default budget starts at 128 and rejects the container that reaches zero.
const MAX_DEPTH: usize = 127;

pub fn encode(value: Value, marker: &Table) -> Result<String> {
    serde_json::to_string(&from_luau(value, marker)?).map_err(Error::external)
}

pub fn from_luau(value: Value, marker: &Table) -> Result<Json> {
    let mut encoder = Encoder {
        marker,
        ancestors: HashSet::new(),
        path: String::from("$"),
    };
    encoder.value(value)
}

struct Encoder<'a> {
    marker: &'a Table,
    ancestors: HashSet<*const c_void>,
    path: String,
}

impl Encoder<'_> {
    fn error(&self, reason: impl Display) -> Error {
        Error::runtime(format!("json.encode: {reason} at {}", self.path))
    }

    fn value(&mut self, value: Value) -> Result<Json> {
        match value {
            Value::Nil => Err(self.error("cannot encode nil")),
            Value::Boolean(b) => Ok(Json::Bool(b)),
            Value::Integer(i) => Ok(Json::from(i)),
            Value::Number(n) => Number::from_f64(n)
                .map(Json::Number)
                .ok_or_else(|| self.error("non-finite number")),
            Value::String(s) => s
                .to_str()
                .map(|s| Json::String(s.to_string()))
                .map_err(|_| self.error("invalid UTF-8")),
            Value::UserData(data) if data.is::<JsonNull>() => Ok(Json::Null),
            Value::UserData(data) => Err(self.error(format!(
                "unsupported type {}",
                data.type_name()?.to_string_lossy()
            ))),
            Value::Table(table) => {
                if self.ancestors.len() == MAX_DEPTH {
                    return Err(self.error("nesting limit exceeded"));
                }
                let id = table.to_pointer();
                if !self.ancestors.insert(id) {
                    return Err(self.error("cyclic reference"));
                }
                let result = self.table(&table);
                self.ancestors.remove(&id);
                result
            }
            other => Err(self.error(format!("unsupported type {}", other.type_name()))),
        }
    }

    fn table(&mut self, table: &Table) -> Result<Json> {
        let parent = self.path.len();
        match table::classify(table, self.marker)? {
            Shape::Invalid(reason) => Err(self.error(reason)),
            Shape::Array(len) => {
                let mut items = Vec::with_capacity(len);
                for index in 1..=len {
                    write!(self.path, "[{index}]").expect("writing to String is infallible");
                    items.push(self.value(table.raw_get(index)?)?);
                    self.path.truncate(parent);
                }
                Ok(Json::Array(items))
            }
            Shape::Object => {
                let mut fields = Map::new();
                for pair in table.pairs::<LuaString, Value>() {
                    let (key, value) = pair?;
                    let key = key.to_str()?;
                    if key.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
                        && key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                    {
                        self.path.push('.');
                        self.path.push_str(&key);
                    } else {
                        let quoted = serde_json::to_string(&*key).map_err(Error::external)?;
                        write!(self.path, "[{quoted}]").expect("writing to String is infallible");
                    }
                    fields.insert(key.to_string(), self.value(value)?);
                    self.path.truncate(parent);
                }
                Ok(Json::Object(fields))
            }
        }
    }
}
