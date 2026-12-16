use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use cap_std::{ambient_authority, fs::Dir};
use mlua::Lua;
use mlua::chunk::{Chunk, ChunkMode, Compiler};

/// Only bytes produced by the compiler may be loaded in binary mode.
pub struct Bytecode(Vec<u8>);

impl Bytecode {
    pub fn compile(source: &[u8]) -> Result<Self> {
        Ok(Self(Compiler::new().compile(source)?))
    }

    pub fn load(&self, lua: &Lua) -> Chunk<'_> {
        lua.load(self.0.as_slice()).set_mode(ChunkMode::Binary)
    }
}

#[derive(Clone)]
pub struct Chunks(Arc<HashMap<String, Bytecode>>);

impl Chunks {
    pub fn compile(path: &Path) -> Result<Self> {
        let root = Dir::open_ambient_dir(path, ambient_authority())
            .with_context(|| format!("opening module {}", path.display()))?;
        let mut chunks = HashMap::new();
        compile_dir(&root, ".", &mut HashSet::new(), &mut chunks)?;
        ensure!(chunks.contains_key("./init.luau"), "missing init.luau");
        Ok(Self(Arc::new(chunks)))
    }

    pub fn init(&self) -> &Bytecode {
        self.0
            .get("./init.luau")
            .expect("construction requires init.luau")
    }

    pub fn resolve(&self, name: &str) -> Option<&Bytecode> {
        self.0
            .get(&format!("{name}.luau"))
            .or_else(|| self.0.get(&format!("{name}/init.luau")))
    }
}

fn compile_dir(
    root: &Dir,
    dir: &str,
    ancestors: &mut HashSet<PathBuf>,
    chunks: &mut HashMap<String, Bytecode>,
) -> Result<()> {
    // Preserve logical import paths through in-tree symlinks. Only the physical
    // directory identity is used for cycle detection.
    let target = root.canonicalize(dir)?;
    ensure!(ancestors.insert(target.clone()), "directory cycle at {dir}");
    for entry in root.read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_str().context("module path is not UTF-8")?;
        let path = format!("{dir}/{name}");
        let mut kind = entry.file_type()?;
        if kind.is_symlink() {
            kind = root
                .metadata(&path)
                .with_context(|| format!("resolving {path}"))?
                .file_type();
        }
        if kind.is_dir() {
            compile_dir(root, &path, ancestors, chunks)?;
        } else if kind.is_file() && name.ends_with(".luau") {
            let source = root
                .read(&path)
                .with_context(|| format!("reading {path}"))?;
            let bytecode =
                Bytecode::compile(&source).with_context(|| format!("compiling {path}"))?;
            chunks.insert(path, bytecode);
        }
    }
    ancestors.remove(&target);
    Ok(())
}
