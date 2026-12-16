use std::path::Path;
use std::sync::Arc;

use anyhow::Result;

use super::vm::{Chunks, Program};
use super::{Capabilities, Runtime, capabilities};

/// An immutable snapshot of a Luau module bound to its originating runtime.
/// Clones share code and libraries. Each call gets its own VM.
#[derive(Clone)]
pub struct Module(Arc<ModuleInner>);

struct ModuleInner {
    runtime: Runtime,
    chunks: Chunks,
    entrypoints: Vec<String>,
}

impl Runtime {
    /// Compile the directory and discover entrypoints by evaluating init.luau.
    /// Loading the same path again leaves existing modules and calls intact.
    pub fn load_module(&self, path: impl AsRef<Path>) -> Result<Module> {
        let chunks = Chunks::compile(path.as_ref())?;
        let entrypoints = Program::load(&chunks, self.libraries()?)?.into_names();
        Ok(Module(Arc::new(ModuleInner {
            runtime: self.clone(),
            chunks,
            entrypoints,
        })))
    }
}

impl Module {
    /// Sorted names exported by init.luau.
    pub fn entrypoints(&self) -> &[String] {
        &self.0.entrypoints
    }

    /// Run a named entrypoint with grants that apply only to this invocation.
    pub fn run(&self, capabilities: Capabilities, entrypoint: &str) -> Result<()> {
        let runtime = &self.0.runtime;
        let program = Program::load(&self.0.chunks, runtime.libraries()?)?;
        program.run(entrypoint, |lua| {
            capabilities::install(lua, runtime, capabilities)
        })
    }
}
