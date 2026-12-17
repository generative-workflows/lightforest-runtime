use std::time::Duration;

use anyhow::Result;
use mlua::{FromLuaMulti, Function, InterruptHandle, IntoLuaMulti, Table};

use super::vm::{Chunks, Vm};
use super::{Capabilities, Runtime, capabilities};

/// Configuration consumed when creating a single instance.
#[derive(Default)]
pub struct InstanceConfig {
    capabilities: Capabilities,
    execution_limit: Option<Duration>,
}

impl InstanceConfig {
    pub fn new() -> Self {
        Self::default()
    }

    /// Limit uninterrupted execution, including initialization. No limit by
    /// default. Blocking native calls cannot be preempted by Luau.
    pub fn execution_limit(mut self, limit: Duration) -> Self {
        self.execution_limit = Some(limit);
        self
    }

    /// Grant access for the lifetime of this instance, after init.luau returns.
    pub fn capabilities(mut self, capabilities: Capabilities) -> Self {
        self.capabilities = capabilities;
        self
    }
}

/// A live, thread-local Luau environment. Calls share state and background tasks.
pub struct Instance {
    vm: Vm,
    _runtime: Runtime,
}

pub fn instantiate(runtime: &Runtime, chunks: &Chunks, config: InstanceConfig) -> Result<Instance> {
    let limit = match config.execution_limit {
        Some(duration) => Some((runtime.0.executor.handle()?, duration)),
        None => None,
    };
    let vm = Vm::new(chunks, runtime.libraries()?, limit)?;
    capabilities::install(vm.lua(), runtime, config.capabilities)?;
    Ok(Instance {
        vm,
        _runtime: runtime.clone(),
    })
}

impl Instance {
    /// Arm from another thread to stop Luau at a safepoint. Once interrupted,
    /// discard this instance. Waiting on I/O does not reach a Luau safepoint.
    pub fn interrupt_handle(&self) -> InterruptHandle {
        self.vm.interrupt_handle()
    }

    /// Drive background work while waiting for the host future. When the
    /// instance goes idle we keep waiting for the host without busy polling.
    /// This always returns the host output. A terminal interrupt stops Luau
    /// work and surfaces on the next call or run_until_idle.
    /// Dropping this future leaves scheduled tasks available to resume.
    pub async fn run_until<F: Future>(&mut self, future: F) -> F::Output {
        tokio::pin!(future);
        tokio::select! {
            biased;
            value = &mut future => value,
            _ = self.run_until_idle() => future.await,
        }
    }

    /// Drive scheduled work to completion. A task waiting indefinitely for
    /// an external event can keep this future pending indefinitely.
    pub async fn run_until_idle(&mut self) -> Result<()> {
        Ok(self.vm.run_until_idle().await?)
    }

    /// The table returned by init.luau. Keep this instance alive while using it.
    pub fn exports(&self) -> Table {
        self.vm.exports()
    }

    /// Call a function from this instance with coroutine scheduling. Direct
    /// mlua calls bypass the scheduler and watchdog. Dropping a pending call
    /// detaches its coroutine. It can resume and produce side effects the next
    /// time the instance is driven, but its return value is discarded.
    pub async fn call<R: FromLuaMulti>(
        &mut self,
        function: Function,
        args: impl IntoLuaMulti,
    ) -> Result<R> {
        Ok(self.vm.call(function, args).await?)
    }
}
