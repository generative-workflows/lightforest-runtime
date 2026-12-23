use mlua::{AnyUserData, FromLua, IntoLua, Lua, Result, Table, Value};

use super::table::{self, JsonNull, Shape};
use super::{decode, encode};

/// A structured host value using the same null and array identities as @std/json.
pub struct JsonValue(pub serde_json::Value);

#[derive(Clone)]
struct Markers {
    array: Table,
    null: AnyUserData,
}

fn markers(lua: &Lua) -> Result<Markers> {
    if let Some(markers) = lua.app_data_ref::<Markers>() {
        return Ok(markers.clone());
    }
    let array = lua.create_table()?;
    array.set_readonly(true);
    let markers = Markers {
        array,
        null: lua.create_userdata(JsonNull)?,
    };
    lua.set_app_data(markers.clone());
    Ok(markers)
}

impl JsonValue {
    pub fn is_null(value: &AnyUserData) -> bool {
        value.is::<JsonNull>()
    }

    /// Preserve the distinction between {} and @std/json.array().
    pub fn shape(lua: &Lua, table: &Table) -> Result<Shape> {
        table::classify(table, &markers(lua)?.array)
    }

    pub fn array(lua: &Lua, capacity: usize) -> Result<Table> {
        table::array(lua, &markers(lua)?.array, capacity)
    }
}

impl FromLua for JsonValue {
    fn from_lua(value: Value, lua: &Lua) -> Result<Self> {
        encode::from_luau(value, &markers(lua)?.array).map(Self)
    }
}

impl IntoLua for JsonValue {
    fn into_lua(self, lua: &Lua) -> Result<Value> {
        let markers = markers(lua)?;
        decode::to_luau(lua, self.0, &markers.array, &markers.null)
    }
}

pub fn module(lua: &Lua) -> Result<Table> {
    let native = lua.create_table()?;
    let Markers {
        array: marker,
        null,
    } = markers(lua)?;
    native.set("null", &null)?;

    let mt = marker.clone();
    native.set(
        "array",
        lua.create_function(move |lua, ()| table::array(lua, &mt, 0))?,
    )?;
    let mt = marker.clone();
    native.set(
        "isArray",
        lua.create_function(move |_, value: Value| {
            let Value::Table(t) = value else {
                return Ok(false);
            };
            Ok(matches!(table::classify(&t, &mt)?, Shape::Array(_)))
        })?,
    )?;
    let mt = marker.clone();
    native.set(
        "encode",
        lua.create_function(move |_, value| encode::encode(value, &mt))?,
    )?;
    native.set(
        "decode",
        lua.create_function(move |lua, source| decode::decode(lua, source, &marker, &null))?,
    )?;
    Ok(native)
}
