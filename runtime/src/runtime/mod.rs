mod capabilities;
mod instance;
mod module;
mod vm;

use std::sync::Arc;

use anyhow::Result;
use once_cell::sync::OnceCell;
use tokio::runtime::{self, Builder, Handle};

use crate::native::http::{self, Pool};
use crate::stdlib;
use vm::Libraries;

pub use capabilities::{Capabilities, InstanceContext};
pub use instance::{Instance, InstanceConfig};
pub use module::Module;
pub use vm::{Library, embedded, scheduler};

fn compile_libraries(extra: Vec<(String, Library)>) -> Result<Arc<Libraries>> {
    let standard = ("std".to_owned(), stdlib::library());
    Libraries::compile(std::iter::once(standard).chain(extra))
}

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

/// Shared, immutable configuration and lazily allocated execution resources.
#[derive(Clone, Default)]
pub struct Runtime(Arc<RuntimeInner>);

#[derive(Default)]
struct RuntimeInner {
    libraries: OnceCell<Arc<Libraries>>,
    executor: Arc<Executor>,
    pool: OnceCell<Pool>,
}

impl Runtime {
    /// A runtime with only the standard library.
    pub fn new() -> Self {
        Self::default()
    }

    pub fn builder() -> RuntimeBuilder {
        RuntimeBuilder::default()
    }

    fn libraries(&self) -> Result<Arc<Libraries>> {
        self.0
            .libraries
            .get_or_try_init(|| compile_libraries(Vec::new()))
            .cloned()
    }

    fn http(&self, policy: Box<dyn http::HttpPolicy>) -> Result<http::Client> {
        let pool = self.0.pool.get_or_try_init(Pool::new)?;
        Ok(pool.client(self.0.executor.handle()?, policy))
    }
}

/// Compose libraries once, before loading any modules.
#[derive(Default)]
pub struct RuntimeBuilder {
    libraries: Vec<(String, Library)>,
}

impl RuntimeBuilder {
    /// Register a library under a namespace without the leading @.
    pub fn library(mut self, namespace: &str, library: Library) -> Self {
        self.libraries.push((namespace.to_owned(), library));
        self
    }

    /// Validate all names and compile the library sources.
    pub fn build(self) -> Result<Runtime> {
        Ok(Runtime(Arc::new(RuntimeInner {
            libraries: OnceCell::with_value(compile_libraries(self.libraries)?),
            ..Default::default()
        })))
    }
}
