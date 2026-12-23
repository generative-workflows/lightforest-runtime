use std::collections::HashMap;
use std::sync::{Arc, Weak};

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
        ensure!(
            !name.trim().is_empty() && !name.contains('/'),
            "invalid module name"
        );
        let discovery = execution::discover(module.clone(), config)
            .await
            .with_context(|| format!("discovering {name}"))?;
        let operations = match discovery {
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
    catalogs: watch::Sender<HashMap<String, Arc<Catalog>>>,
    configure: Arc<Configure>,
}

/// Owns a module in a registry. Dropping the last handle removes the module
/// or restores the previous version if its owner is still alive.
#[derive(Clone)]
pub struct Registration(Arc<Installed>);

struct Installed {
    registry: Registry,
    name: String,
    catalog: Arc<Catalog>,
    previous: Weak<Installed>,
}

impl Drop for Installed {
    fn drop(&mut self) {
        // Keep the old owner alive until after the registry update.
        let previous = self.previous.upgrade();
        self.registry.catalogs.send_modify(|catalogs| {
            if !catalogs
                .get(&self.name)
                .is_some_and(|c| Arc::ptr_eq(c, &self.catalog))
            {
                return;
            }
            if let Some(owner) = &previous {
                catalogs.insert(self.name.clone(), owner.catalog.clone());
            } else {
                catalogs.remove(&self.name);
            }
        });
    }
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
        let catalog = Arc::new(Catalog::load(name, module, config).await?);
        self.catalogs.send_modify(|catalogs| {
            catalogs.insert(name.to_owned(), catalog);
        });
        Ok(())
    }

    /// Register for the lifetime of the returned handle. Only the current
    /// owner can replace a module. Keep it alive until the new app starts.
    pub async fn register_scoped(
        &self,
        name: &str,
        module: Module,
        config: InstanceConfig,
        previous: Option<&Registration>,
    ) -> Result<Registration> {
        let catalog = Arc::new(Catalog::load(name, module, config).await?);
        let installed = self.catalogs.send_if_modified(|catalogs| {
            let available = match (catalogs.get(name), previous) {
                (None, None) => true,
                (Some(current), Some(owner)) => Arc::ptr_eq(current, &owner.0.catalog),
                _ => false,
            };
            if available {
                catalogs.insert(name.to_owned(), catalog.clone());
            }
            available
        });
        ensure!(installed, "compute module {name} is already registered");
        Ok(Registration(Arc::new(Installed {
            registry: self.clone(),
            name: name.to_owned(),
            catalog,
            previous: previous.map(|r| Arc::downgrade(&r.0)).unwrap_or_default(),
        })))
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
