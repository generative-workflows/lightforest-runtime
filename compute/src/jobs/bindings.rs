use lightforest_runtime::mlua::{
    Error, Lua, MetaMethod, Result, Table, UserData, UserDataFields, UserDataMethods,
};
use lightforest_runtime::{JsonValue, Library};

use super::abi::{Request, Socket, Value};
use super::execution::{CancelHandle, Job};
use super::registry::Registry;

/// Install on the calling side only. The worker runtime needs no registry.
pub fn library(registry: Registry) -> Library {
    Library::new()
        .source("jobs", include_str!("../../luau/jobs.luau"))
        .native("jobs", move |lua| module(lua, registry.clone()))
}

fn module(lua: &Lua, registry: Registry) -> Result<Table> {
    let module = lua.create_table()?;
    let catalog = registry.clone();
    module.set(
        "discover",
        lua.create_function(move |_, ()| {
            serde_json::to_value(catalog.discover())
                .map(JsonValue)
                .map_err(Error::external)
        })?,
    )?;

    let submit = registry.clone();
    module.set(
        "submit",
        lua.create_function(move |_, (id, request): (String, Request)| {
            submit
                .submit(&id, request)
                .map(Handle::from)
                .map_err(Error::external)
        })?,
    )?;
    module.set(
        "connect",
        lua.create_function(move |_, (id, request): (String, Request)| {
            let (job, socket) = registry.connect(&id, request).map_err(Error::external)?;
            Ok((Handle::from(job), Socket(socket)))
        })?,
    )?;
    Ok(module)
}

// Await takes ownership of the job. A sibling coroutine can still cancel it.
struct Handle {
    job: Option<Job>,
    cancellation: CancelHandle,
}

impl From<Job> for Handle {
    fn from(job: Job) -> Self {
        Self {
            cancellation: job.cancel_handle(),
            job: Some(job),
        }
    }
}

impl UserData for Handle {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "Job");
    }

    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_method("cancel", |_, handle, ()| {
            handle.cancellation.cancel();
            Ok(())
        });
        methods.add_async_method_mut("await", |_, mut handle, ()| {
            let job = handle.job.take();
            async move {
                let job = job.ok_or_else(|| Error::runtime("job already awaited"))?;
                job.result()
                    .await
                    .map(Value::Object)
                    .map_err(|err| Error::runtime(format!("{err:#}")))
            }
        });
    }
}
