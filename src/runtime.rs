use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context as _, Result, ensure};
use once_cell::sync::OnceCell;
use tokio::runtime::{Builder, Runtime as Executor};

use crate::context::Context;
use crate::http::Pool;
use crate::module::{Entrypoints, Source};
use crate::program::Program;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ModuleId(u64);

impl ModuleId {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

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

struct Registered {
    source: Arc<Source>,
    names: Entrypoints,
}

#[derive(Default)]
pub struct Runtime {
    modules: HashMap<ModuleId, Registered>,
    network: OnceCell<Network>,
}

impl Runtime {
    pub fn new() -> Self {
        Self::default()
    }

    /// Evaluate init.luau without invocation capabilities and discover entrypoints.
    pub fn add_module(&mut self, path: impl AsRef<Path>) -> Result<(ModuleId, Entrypoints)> {
        let source = Arc::new(Source::open(path)?);
        let names: Entrypoints = Program::load(&source)?.names().cloned().collect();
        let id = ModuleId::new();
        self.modules.insert(
            id,
            Registered {
                source,
                names: names.clone(),
            },
        );
        Ok((id, names))
    }

    pub fn module(&self, id: ModuleId) -> Result<Module<'_>> {
        let registered = self.modules.get(&id).context("unknown module")?;
        Ok(Module {
            registered,
            network: &self.network,
        })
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

pub struct Module<'a> {
    network: &'a OnceCell<Network>,
    registered: &'a Registered,
}

impl Module<'_> {
    /// Initialize a fresh VM before granting access to the invocation's capabilities.
    pub fn run(&self, context: Context, entrypoint: &str) -> Result<()> {
        let program = Program::load(&self.registered.source)?;
        ensure!(
            program.names().eq(&self.registered.names),
            "module entrypoints changed"
        );
        let http = if let Some(policy) = context.http {
            let network = self.network.get_or_try_init(Network::new)?;
            Some(network.pool.client(network.executor.handle(), policy))
        } else {
            None
        };
        program.run(context.filesystem, http, entrypoint)
    }
}
