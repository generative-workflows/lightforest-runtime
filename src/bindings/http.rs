use mlua::{
    AnyUserData, Error, Lua, LuaString, MetaMethod, Result, Table, UserData, UserDataFields,
    UserDataMethods,
};

use crate::http::{Client, Pending, Request, Response};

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

impl UserData for Pending {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "PendingRequest");
    }

    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_function("wait", |_, pending: AnyUserData| {
            pending.take::<Self>()?.wait().map_err(Error::external)
        });
    }
}

fn submit(lua: &Lua, input: Table) -> Result<Pending> {
    let mut headers = Vec::new();
    if let Some(table) = input.raw_get::<Option<Table>>("headers")? {
        for pair in table.pairs::<String, LuaString>() {
            let (name, value) = pair?;
            headers.push((name, value.as_bytes().to_vec()));
        }
    }
    let request = Request {
        method: input.raw_get("method")?,
        url: input.raw_get("url")?,
        headers,
        body: input
            .raw_get::<Option<LuaString>>("body")?
            .map(|s| s.as_bytes().to_vec()),
    };
    let client = lua
        .app_data_ref::<Client>()
        .ok_or_else(|| Error::runtime("HTTP disabled"))?;
    Ok(client.submit(request))
}

pub fn module(lua: &Lua) -> Result<Table> {
    let native = lua.create_table()?;
    native.set("submit", lua.create_function(submit)?)?;
    Ok(native)
}
