mod chunks;
mod interrupt;
mod library;
mod resolver;

use interrupt::Interrupt;
use lightforest_scheduler::Scheduler;
use mlua::{FromLuaMulti, Function, InterruptHandle, IntoLuaMulti, Lua, Result, Table};
use std::sync::Arc;
use std::time::Duration;
use tokio::runtime::Handle;

pub use chunks::Chunks;
pub use library::{Libraries, Library, embedded};

pub struct Vm {
    // Close suspended threads before the original Lua handle collects garbage.
    scheduler: Scheduler,
    lua: Lua,
    exports: Table,
    interrupt: Interrupt,
}

impl Vm {
    pub fn new(
        chunks: &Chunks,
        libraries: Arc<Libraries>,
        limit: Option<(&Handle, Duration)>,
    ) -> Result<Self> {
        let lua = Lua::new();
        let interrupt = Interrupt::install(&lua, limit);
        interrupt.enter(|| libraries.initialize(&lua))??;
        resolver::install(&lua, chunks.clone(), libraries)?;
        let scheduler = Scheduler::new(&lua)?;
        lua.sandbox(true)?;
        let exports = interrupt.enter(|| {
            chunks
                .init()
                .load(&lua)
                .set_name("@init.luau")
                .call::<Table>(())
        })??;
        interrupt.start_scheduling(&lua);
        Ok(Self {
            lua,
            scheduler,
            exports,
            interrupt,
        })
    }

    pub fn lua(&self) -> &Lua {
        &self.lua
    }

    pub fn exports(&self) -> Table {
        self.exports.clone()
    }

    pub fn interrupt_handle(&self) -> InterruptHandle {
        self.interrupt.handle()
    }

    pub async fn run_until_idle(&mut self) -> Result<()> {
        self.interrupt.drive(self.scheduler.run_until_idle()).await
    }

    pub async fn call<R: FromLuaMulti>(
        &mut self,
        function: Function,
        args: impl IntoLuaMulti,
    ) -> Result<R> {
        let values = self
            .interrupt
            .drive(async {
                let args = args.into_lua_multi(&self.lua)?;
                let task = self.scheduler.spawn(function, args)?;
                self.scheduler.drive(&task).await
            })
            .await?;
        self.lua.unpack_multi(values)
    }
}
