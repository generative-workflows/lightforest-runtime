use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Context as _, Result, bail};
use mlua::{Function, Lua, Table, Value, chunk::ChunkMode};

use crate::filesystem::FilesystemContext;
use crate::http;
use crate::module::Source;
use crate::scheduler::Scheduler;
use crate::{resolver, tensor::ExecutionContext};

pub struct Program {
    lua: Lua,
    scheduler: Scheduler,
    functions: BTreeMap<String, Function>,
}

impl Program {
    pub fn load(source: &Arc<Source>) -> Result<Self> {
        let lua = Lua::new();
        lua.set_app_data(source.clone());
        lua.set_app_data(ExecutionContext::default());
        resolver::install(&lua)?;
        let scheduler = Scheduler::install(&lua)?;
        lua.sandbox(true)?;
        let exports = lua
            .load(source.init()?)
            .set_name("@init.luau")
            .set_mode(ChunkMode::Text)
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

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.functions.keys()
    }

    pub fn run(
        self,
        filesystem: FilesystemContext,
        http: Option<http::Client>,
        entrypoint: &str,
    ) -> Result<()> {
        let function = self
            .functions
            .get(entrypoint)
            .context("unknown entrypoint")?;
        self.lua.set_app_data(filesystem);
        if let Some(client) = http {
            self.lua.set_app_data(client);
        }
        Ok(self.scheduler.run(&self.lua, function)?)
    }
}
