use crate::native::http::{Client, Request, Response};
use lightforest_scheduler::cancellation_token;
use mlua::{
    Error, Lua, LuaString, MetaMethod, Result, Table, UserData, UserDataFields, UserDataMethods,
    Value,
};

impl UserData for Response {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "HttpResponse");
        fields.add_field_method_get("status", |_, response| Ok(response.status()));
        fields.add_field_method_get("body", |lua, response| lua.create_string(response.body()));
    }

    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("header", |lua, response, name: String| {
            response
                .header(&name)
                .map(|value| lua.create_string(value))
                .transpose()
        });
    }
}

fn request(input: Table) -> Result<Request> {
    let mut headers = Vec::new();
    if let Some(table) = input.raw_get::<Option<Table>>("headers")? {
        for pair in table.pairs::<String, LuaString>() {
            let (name, value) = pair?;
            headers.push((name, value.as_bytes().to_vec()));
        }
    }
    Ok(Request {
        method: input.raw_get("method")?,
        url: input.raw_get("url")?,
        headers,
        body: match input.raw_get::<Value>("body")? {
            Value::Nil => None,
            Value::String(s) => Some(s.as_bytes().to_vec()),
            Value::Buffer(b) => Some(b.to_vec()),
            _ => return Err(Error::runtime("expected a string or buffer body")),
        },
    })
}

pub fn module(lua: &Lua) -> Result<Table> {
    let native = lua.create_table()?;
    native.set(
        "request",
        lua.create_async_function(|lua, input: Table| async move {
            let request = request(input)?;
            let client = lua
                .app_data_ref::<Client>()
                .ok_or_else(|| Error::runtime("HTTP disabled"))?
                .clone();
            let token = cancellation_token(&lua)?;
            drop(lua);
            client
                .request(request, token)
                .await
                .map_err(Error::external)
        })?,
    )?;
    Ok(native)
}
