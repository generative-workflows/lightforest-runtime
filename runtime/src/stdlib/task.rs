use crate::runtime::InstanceContext;
use lightforest_scheduler as scheduler;
use mlua::{Error, Lua, MetaMethod, Result, Table, UserData, UserDataFields, UserDataRef};

struct Task(scheduler::Task);

impl UserData for Task {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "Task");
    }
}

pub fn module(lua: &Lua) -> Result<Table> {
    let native = lua.create_table()?;
    native.set(
        "spawn",
        lua.create_function(|lua, (function, args)| {
            if lua.app_data_ref::<InstanceContext>().is_none() {
                return Err(Error::runtime("tasks unavailable during initialization"));
            }
            scheduler::spawn(lua, function, args).map(Task)
        })?,
    )?;
    native.set(
        "join",
        lua.create_async_function(|_, task: UserDataRef<Task>| async move { task.0.join().await })?,
    )?;
    native.set(
        "cancel",
        lua.create_function(|_, task: UserDataRef<Task>| task.0.cancel())?,
    )?;
    Ok(native)
}
