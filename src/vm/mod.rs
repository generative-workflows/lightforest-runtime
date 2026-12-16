mod chunks;
mod resolver;

pub mod scheduler;

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Context as _, Result, bail};
use mlua::{Function, Lua, Table, Value};

use scheduler::Scheduler;

use crate::runtime::{Executor, FilesystemContext, Mode, http};
use crate::stdlib;

pub use chunks::Chunks;

pub struct Program {
    lua: Lua,
    scheduler: Scheduler,
    functions: BTreeMap<String, Function>,
}

impl Program {
    pub fn load(chunks: &Chunks, mode: Mode) -> Result<Self> {
        let lua = Lua::new();
        stdlib::install_context(&lua, mode);
        resolver::install(&lua, chunks.clone(), mode)?;
        let scheduler = Scheduler::install(&lua)?;
        lua.sandbox(true)?;
        let exports = chunks
            .init()
            .load(&lua)
            .set_name("@init.luau")
            .call::<Table>(())?;
        let mut functions = BTreeMap::new();
        for pair in exports.pairs::<Value, Value>() {
            let (Value::String(name), Value::Function(function)) = pair? else {
                bail!("expected a table mapping entrypoint names to functions");
            };
            functions.insert(name.to_str()?.to_owned(), function);
        }
        Ok(Self {
            lua,
            scheduler,
            functions,
        })
    }

    pub fn into_names(self) -> Vec<String> {
        self.functions.into_keys().collect()
    }

    pub fn run(
        self,
        executor: Arc<Executor>,
        filesystem: FilesystemContext,
        http: Option<http::Client>,
        entrypoint: &str,
    ) -> Result<()> {
        let function = self
            .functions
            .get(entrypoint)
            .context("unknown entrypoint")?;
        self.lua.set_app_data(executor);
        self.lua.set_app_data(Arc::new(filesystem));
        if let Some(client) = http {
            self.lua.set_app_data(client);
        }
        Ok(self.scheduler.run(&self.lua, function)?)
    }
}

#[cfg(test)]
mod tests;
