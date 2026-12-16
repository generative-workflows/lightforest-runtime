use std::path::Path;

use anyhow::Result;

use super::vm::Chunks;
use super::{Instance, InstanceConfig, Runtime, instance};

/// An immutable snapshot of a module bound to its originating runtime.
/// Clones share compiled chunks and can be sent to other workers.
#[derive(Clone)]
pub struct Module {
    runtime: Runtime,
    chunks: Chunks,
}

impl Runtime {
    /// Compile the directory without executing its code. Loading the same path
    /// again leaves existing modules and instances intact.
    pub fn load_module(&self, path: impl AsRef<Path>) -> Result<Module> {
        Ok(Module {
            runtime: self.clone(),
            chunks: Chunks::compile(path.as_ref())?,
        })
    }
}

impl Module {
    /// Evaluate init.luau in a fresh VM on the calling thread. Initialization
    /// must return a table. Each instance has separate globals and tasks.
    pub fn instantiate(&self, config: InstanceConfig) -> Result<Instance> {
        instance::instantiate(&self.runtime, &self.chunks, config)
    }
}
