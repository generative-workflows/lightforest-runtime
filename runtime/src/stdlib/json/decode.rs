use mlua::{AnyUserData, Error, Lua, Result, Table, Value};
use serde_json::Value as Json;

use super::table;

pub fn decode(lua: &Lua, source: Value, marker: &Table, null: &AnyUserData) -> Result<Value> {
    let Value::String(source) = source else {
        return Err(Error::runtime("json.decode: expected a string"));
    };
    let json = serde_json::from_slice(&source.as_bytes())
        .map_err(|err| Error::runtime(format!("json.decode: {err}")))?;
    to_luau(lua, json, marker, null)
}

pub fn to_luau(lua: &Lua, json: Json, marker: &Table, null: &AnyUserData) -> Result<Value> {
    Ok(match json {
        Json::Null => Value::UserData(null.clone()),
        Json::Bool(b) => Value::Boolean(b),
        Json::Number(n) => Value::Number(n.as_f64().expect("parsed JSON numbers fit in f64")),
        Json::String(s) => Value::String(lua.create_string(s)?),
        Json::Array(items) => {
            let array = table::array(lua, marker, items.len())?;
            for (index, item) in items.into_iter().enumerate() {
                array.raw_set(index + 1, to_luau(lua, item, marker, null)?)?;
            }
            Value::Table(array)
        }
        Json::Object(fields) => {
            let object = lua.create_table_with_capacity(0, fields.len())?;
            for (key, value) in fields {
                object.raw_set(key, to_luau(lua, value, marker, null)?)?;
            }
            Value::Table(object)
        }
    })
}
