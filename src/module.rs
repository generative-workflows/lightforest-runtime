use std::path::Path;
use std::sync::Arc;

use anyhow::Result;

use crate::chunks::Chunks;
use crate::program::Program;

/// An immutable snapshot of a Luau module. Clones share the same compiled code.
#[derive(Clone)]
pub struct Module(Arc<ModuleInner>);

struct ModuleInner {
    chunks: Chunks,
    entrypoints: Vec<String>,
}

impl Module {
    /// Compile the directory's Luau files and evaluate init.luau in a fresh VM.
    /// Build a replacement from the same path to pick up source changes.
    pub fn new(path: impl AsRef<Path>) -> Result<Self> {
        let chunks = Chunks::compile(path.as_ref())?;
        let entrypoints = Program::load(&chunks)?.into_names();
        Ok(Self(Arc::new(ModuleInner {
            chunks,
            entrypoints,
        })))
    }

    /// Sorted names exported by init.luau.
    pub fn entrypoints(&self) -> &[String] {
        &self.0.entrypoints
    }
}

pub fn instantiate(module: &Module) -> Result<Program> {
    Program::load(&module.0.chunks)
}
