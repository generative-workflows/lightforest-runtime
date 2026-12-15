mod context;
mod filesystem;
mod module;

pub mod http;

use anyhow::Result;
use http::Pool;
use once_cell::sync::OnceCell;
use tokio::runtime::{Builder, Runtime as Executor};

pub use context::Context;
pub use filesystem::FilesystemContext;
pub use module::Module;

struct Network {
    executor: Executor,
    pool: Pool,
}

impl Network {
    fn new() -> Result<Self> {
        let pool = Pool::new()?;
        let executor = Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()?;
        Ok(Self { executor, pool })
    }
}

/// Shared execution resources for independent module invocations.
#[derive(Default)]
pub struct Runtime {
    network: OnceCell<Network>,
}

impl Runtime {
    pub fn new() -> Self {
        Self::default()
    }

    /// Initialize a fresh VM and grant capabilities only to the entrypoint call.
    pub fn run(&self, module: &Module, context: Context, entrypoint: &str) -> Result<()> {
        let program = module::instantiate(module)?;
        let http = if let Some(policy) = context.http {
            let network = self.network.get_or_try_init(Network::new)?;
            Some(network.pool.client(network.executor.handle(), policy))
        } else {
            None
        };
        program.run(context.filesystem, http, entrypoint)
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        // An embedder may drop the runtime from inside another Tokio executor.
        if let Some(network) = self.network.take() {
            network.executor.shutdown_background();
        }
    }
}
