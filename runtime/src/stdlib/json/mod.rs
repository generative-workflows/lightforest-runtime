mod decode;
mod encode;
mod table;

use mlua::{Lua, MetaMethod, Result, Table, UserData, UserDataFields, UserDataMethods, Value};

use self::table::Shape;

struct JsonNull;

impl UserData for JsonNull {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "JsonNull");
    }

    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_meta_method(MetaMethod::ToString, |_, _, ()| Ok("null"));
    }
}

pub fn module(lua: &Lua) -> Result<Table> {
    let native = lua.create_table()?;
    let null = lua.create_userdata(JsonNull)?;
    native.set("null", &null)?;

    // Protect the marker itself while allowing table.clone and table.freeze on arrays.
    let marker = lua.create_table()?;
    marker.set_readonly(true);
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
