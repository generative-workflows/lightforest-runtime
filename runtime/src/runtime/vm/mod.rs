mod chunks;
mod interrupt;
mod library;
mod resolver;

pub mod scheduler;

use std::sync::Arc;
use std::time::Duration;

use mlua::{FromLuaMulti, Function, InterruptHandle, IntoLuaMulti, Lua, Result, Table};
use tokio::runtime::Handle;

use interrupt::Interrupt;
use scheduler::Scheduler;

pub use chunks::Chunks;
pub use library::{Libraries, Library, embedded};

pub struct Vm {
    lua: Lua,
    scheduler: Scheduler,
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
        // The scheduler enables JIT support in mlua. Interpret cached bytecode
        // to avoid generating machine code for every new instance.
        lua.enable_jit(false);
        let interrupt = Interrupt::install(&lua, limit);
        interrupt.enter(|| libraries.initialize(&lua))??;
        resolver::install(&lua, chunks.clone(), libraries)?;
        let (scheduler, functions) = Scheduler::install(&lua)?;
        lua.sandbox(true)?;
        let exports = interrupt.enter(|| {
            chunks
                .init()
                .load(&lua)
                .set_name("@init.luau")
                .call::<Table>(())
        })??;
        interrupt.start_scheduling(&lua);
        scheduler.enable_tasks(&lua, functions);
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
            .drive(self.scheduler.call(&self.lua, function, args))
            .await?;
        self.lua.unpack_multi(values)
    }
}
