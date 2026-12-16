mod context;
mod module;

pub mod filesystem;
pub mod http;

use std::sync::Arc;

use anyhow::Result;
use http::Pool;
use once_cell::sync::OnceCell;
use tokio::runtime::{self, Builder, Handle};

pub use context::Context;
pub use filesystem::{FilesystemAccess, FilesystemContext};
pub use module::{Mode, Module};

/// Lazily shared by network requests, file reads, and subprocesses.
#[derive(Default)]
pub struct Executor(OnceCell<runtime::Runtime>);

impl Executor {
    #[cfg(test)]
    pub fn with_runtime(runtime: runtime::Runtime) -> Self {
        Self(OnceCell::with_value(runtime))
    }

    pub fn handle(&self) -> std::io::Result<&Handle> {
        let runtime = self.0.get_or_try_init(|| {
            Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
        })?;
        Ok(runtime.handle())
    }
}

impl Drop for Executor {
    fn drop(&mut self) {
        // An embedder may drop the runtime from inside another Tokio executor.
        if let Some(runtime) = self.0.take() {
            runtime.shutdown_background();
        }
    }
}

/// Shared execution resources for independent module invocations.
#[derive(Default)]
pub struct Runtime {
    executor: Arc<Executor>,
    pool: OnceCell<Pool>,
}

impl Runtime {
    pub fn new() -> Self {
        Self::default()
    }

    /// Initialize a fresh VM and grant capabilities only to the entrypoint call.
    pub fn run(&self, module: &Module, context: Context, entrypoint: &str) -> Result<()> {
        let program = module::instantiate(module)?;
        let http = if let Some(policy) = context.http {
            let pool = self.pool.get_or_try_init(Pool::new)?;
            Some(pool.client(self.executor.handle()?, policy))
        } else {
            None
        };
        program.run(self.executor.clone(), context.filesystem, http, entrypoint)
    }
}
