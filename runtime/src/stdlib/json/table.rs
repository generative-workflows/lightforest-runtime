use mlua::{Lua, MetaMethod, Result, Table, UserData, UserDataFields, UserDataMethods, Value};

pub struct JsonNull;

impl UserData for JsonNull {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "JsonNull");
    }

    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_meta_method(MetaMethod::ToString, |_, _, ()| Ok("null"));
    }
}

pub enum Shape {
    Array(usize),
    Object,
    Invalid(&'static str),
}

pub fn array(lua: &Lua, marker: &Table, capacity: usize) -> Result<Table> {
    let table = lua.create_table_with_capacity(capacity, 0)?;
    table.set_metatable(Some(marker.clone()))?;
    Ok(table)
}

pub fn classify(table: &Table, marker: &Table) -> Result<Shape> {
    let mut count = 0;
    let mut max_index = 0;
    let mut has_fields = false;
    for pair in table.pairs::<Value, Value>() {
        match pair?.0 {
            Value::Integer(i) if i > 0 => {
                count += 1;
                max_index = max_index.max(i as usize);
            }
            Value::Integer(_) | Value::Number(_) => {
                return Ok(Shape::Invalid("invalid array index"));
            }
            Value::String(key) => {
                if key.to_str().is_err() {
                    return Ok(Shape::Invalid("invalid UTF-8"));
                }
                has_fields = true;
            }
            _ => return Ok(Shape::Invalid("invalid object key")),
        }
    }
    // Distinct positive keys fill 1..=max_index exactly when their count matches it.
    Ok(if has_fields && count > 0 {
        Shape::Invalid("mixed table")
    } else if count != max_index {
        Shape::Invalid("sparse array")
    } else if count > 0 || (!has_fields && table.metatable().as_ref() == Some(marker)) {
        Shape::Array(count)
    } else {
        Shape::Object
    })
}
