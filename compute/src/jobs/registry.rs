use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use lightforest_runtime::{InstanceConfig, Module};
use tokio::io::{self, DuplexStream};
use tokio::sync::watch;

use super::abi::{Descriptor, Request};
use super::execution::{self, Discovery, Job};

type Configure = dyn Fn(&str) -> Result<InstanceConfig> + Send + Sync;

// The registry owns the namespace. Scripts only see their local operation IDs.
struct Catalog {
    module: Module,
    operations: HashMap<String, Descriptor>,
}

impl Catalog {
    async fn load(name: &str, module: Module, config: InstanceConfig) -> Result<Self> {
        let operations = match execution::discover(module.clone(), config).await? {
            Discovery::Single(descriptor) => [(name.to_owned(), descriptor)].into(),
            Discovery::Named(entries) => {
                let mut operations = HashMap::with_capacity(entries.len());
                for (key, descriptor) in entries {
                    ensure!(!key.trim().is_empty(), "empty operation id");
                    operations.insert(format!("{name}/{key}"), descriptor);
                }
                operations
            }
        };
        Ok(Self { module, operations })
    }
}

/// Clones see the same registry. Running jobs retain their compiled snapshot.
#[derive(Clone)]
pub struct Registry {
    catalogs: watch::Sender<HashMap<String, Catalog>>,
    configure: Arc<Configure>,
}

impl Default for Registry {
    fn default() -> Self {
        Self::new(|_| Ok(InstanceConfig::new()))
    }
}

impl Registry {
    /// The host chooses a fresh set of grants for each invocation.
    pub fn new(configure: impl Fn(&str) -> Result<InstanceConfig> + Send + Sync + 'static) -> Self {
        Self {
            catalogs: watch::Sender::new(HashMap::new()),
            configure: Arc::new(configure),
        }
    }

    /// Discover in a disposable VM, replacing the module only on success.
    pub async fn register(&self, name: &str, module: Module, config: InstanceConfig) -> Result<()> {
        ensure!(
            !name.trim().is_empty() && !name.contains('/'),
            "invalid module name"
        );
        let catalog = Catalog::load(name, module, config)
            .await
            .with_context(|| format!("discovering {name}"))?;
        self.catalogs.send_modify(|catalogs| {
            catalogs.insert(name.to_owned(), catalog);
        });
        Ok(())
    }

    /// Remove the module and all its operations. Active jobs keep running.
    pub fn remove(&self, name: &str) {
        self.catalogs.send_modify(|catalogs| {
            catalogs.remove(name);
        });
    }

    /// Return a snapshot keyed by fully qualified operation ID.
    pub fn discover(&self) -> HashMap<String, Descriptor> {
        let mut result = HashMap::new();
        for catalog in self.catalogs.borrow().values() {
            for (id, descriptor) in &catalog.operations {
                result.insert(id.clone(), descriptor.clone());
            }
        }
        result
    }

    /// Run one request on a dedicated thread with a fresh VM.
    pub fn submit(&self, id: &str, request: Request) -> Result<Job> {
        self.start(id, request, None)
    }

    /// Start a job with a full-duplex byte stream. Each side can close its
    /// writer independently. Drain the peer before awaiting the result.
    pub fn connect(&self, id: &str, request: Request) -> Result<(Job, DuplexStream)> {
        let (client, worker) = io::duplex(64 * 1024);
        Ok((self.start(id, request, Some(worker))?, client))
    }

    fn start(&self, id: &str, request: Request, socket: Option<DuplexStream>) -> Result<Job> {
        let (name, key) = match id.split_once('/') {
            Some((name, key)) => (name, Some(key)),
            None => (id, None),
        };
        let module = {
            let catalogs = self.catalogs.borrow();
            let catalog = catalogs
                .get(name)
                .with_context(|| format!("unknown module {name}"))?;
            ensure!(
                catalog.operations.contains_key(id),
                "unknown operation {id}"
            );
            catalog.module.clone()
        };
        let grants = (self.configure)(id)?;
        execution::start(id, module, key, grants, request, socket)
    }
}
