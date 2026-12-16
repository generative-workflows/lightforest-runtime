use mlua::{Lua, MetaMethod, Result, Table, UserData, UserDataFields, UserDataRef};

use crate::runtime::scheduler::{self, Task};

impl UserData for Task {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "Task");
    }
}

pub fn module(lua: &Lua) -> Result<Table> {
    let native = lua.create_table()?;
    native.set("spawn", lua.create_function(scheduler::spawn)?)?;
    native.set(
        "join",
        lua.create_async_function(|_, task: UserDataRef<Task>| async move { task.join().await })?,
    )?;
    native.set(
        "cancel",
        lua.create_function(|lua, task: UserDataRef<Task>| task.cancel(lua))?,
    )?;
    Ok(native)
}
