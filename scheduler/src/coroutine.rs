//! Manual resumes must report completion to the same waiter as scheduled ones.

use crate::scheduler;
use mlua::{Function, IntoLuaMulti, Lua, MultiValue, Result, Table, Thread};

const WRAP: &str = r#"
local create, resume, error = ...
local function unwrap(ok, ...)
    if not ok then error((...), 3) end
    return ...
end
return function(fn)
    local thread = create(fn)
    return function(...)
        return unwrap(resume(thread, ...))
    end
end
"#;

fn resume(lua: &Lua, (thread, args): (Thread, MultiValue)) -> Result<MultiValue> {
    match scheduler::resume(lua, thread, args) {
        Ok(values) => (true, values).into_lua_multi(lua),
        Err(error) => (false, error.to_string()).into_lua_multi(lua),
    }
}

pub fn install(lua: &Lua) -> Result<Function> {
    let coroutine = lua.globals().get::<Table>("coroutine")?;
    if coroutine.is_readonly() {
        return Err(mlua::Error::runtime(
            "install the scheduler before sandboxing",
        ));
    }
    let original = coroutine.get::<Function>("resume")?;
    let resume = lua.create_function(move |lua, args| {
        if scheduler::active(lua) {
            resume(lua, args)
        } else {
            original.call::<MultiValue>(args)
        }
    })?;
    let wrap = lua
        .load(WRAP)
        .set_name("=coroutine.wrap")
        .call::<Function>((
            coroutine.get::<Function>("create")?,
            resume.clone(),
            lua.globals().get::<Function>("error")?,
        ))?;
    let close = coroutine.get::<Function>("close")?;
    let close = lua.create_function(move |lua, thread: Thread| {
        let result = close.call::<MultiValue>(thread.clone())?;
        if thread.is_finished() || thread.is_error() {
            scheduler::closed(lua, &thread);
        }
        Ok(result)
    })?;
    coroutine.set("close", close.clone())?;
    coroutine.set("resume", resume)?;
    coroutine.set("wrap", wrap)?;
    Ok(close)
}
