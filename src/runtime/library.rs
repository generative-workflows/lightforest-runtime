use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use mlua::{Error, Lua, Table};

use crate::stdlib;
use crate::vm::Bytecode;

type Factory = Box<dyn Fn(&Lua) -> mlua::Result<Table> + Send + Sync>;
type Initializer = Box<dyn Fn(&Lua) -> mlua::Result<()> + Send + Sync>;

/// A trusted collection of Luau sources, native factories and per-VM initializers.
/// The embedder chooses its namespace when registering it with a runtime.
#[derive(Default)]
pub struct Library {
    sources: Vec<(String, &'static [u8])>,
    natives: Vec<(String, Factory)>,
    initializers: Vec<Initializer>,
}

impl Library {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register Luau source at a logical import path such as "editor/tools".
    /// Imports starting with @lib/ resolve within this library.
    pub fn source(mut self, path: &str, source: &'static str) -> Self {
        self.sources.push((path.to_owned(), source.as_bytes()));
        self
    }

    /// Build a read-only table on first import in each VM. A source registered
    /// at the same path receives the table as its vararg and supplies the exports.
    pub fn native(
        mut self,
        path: &str,
        factory: impl Fn(&Lua) -> mlua::Result<Table> + Send + Sync + 'static,
    ) -> Self {
        self.natives.push((path.to_owned(), Box::new(factory)));
        self
    }

    /// Install VM-local state before module initialization, including discovery.
    pub fn initialize(
        mut self,
        init: impl Fn(&Lua) -> mlua::Result<()> + Send + Sync + 'static,
    ) -> Self {
        self.initializers.push(Box::new(init));
        self
    }
}

#[derive(Default)]
struct Definition {
    code: Option<Bytecode>,
    native: Option<Factory>,
}

#[derive(Default)]
pub struct Libraries {
    definitions: HashMap<String, Definition>,
    initializers: Vec<Initializer>,
}

pub fn valid_component(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

fn qualified(namespace: &str, path: &str) -> Result<String> {
    ensure!(
        path.split('/').all(valid_component) && path.rsplit('/').next() != Some("init"),
        "invalid library path: {path}"
    );
    Ok(format!("@{namespace}/{path}"))
}

impl Libraries {
    pub fn compile(extra: Vec<(String, Library)>) -> Result<Arc<Self>> {
        let mut libraries = Self::default();
        let mut names = HashSet::new();
        let standard = ("std".to_owned(), stdlib::library());
        for (namespace, library) in std::iter::once(standard).chain(extra) {
            ensure!(
                valid_component(&namespace) && !matches!(namespace.as_str(), "lib" | "self"),
                "invalid library namespace: {namespace}"
            );
            ensure!(
                names.insert(namespace.clone()),
                "duplicate library namespace: {namespace}"
            );
            for (path, source) in library.sources {
                let name = qualified(&namespace, &path)?;
                let def = libraries.definitions.entry(name.clone()).or_default();
                ensure!(def.code.is_none(), "duplicate library source: {name}");
                def.code =
                    Some(Bytecode::compile(source).with_context(|| format!("compiling {name}"))?);
            }
            for (path, factory) in library.natives {
                let name = qualified(&namespace, &path)?;
                let def = libraries.definitions.entry(name.clone()).or_default();
                ensure!(def.native.is_none(), "duplicate native module: {name}");
                def.native = Some(factory);
            }
            libraries.initializers.extend(library.initializers);
        }
        Ok(Arc::new(libraries))
    }

    pub fn initialize(&self, lua: &Lua) -> mlua::Result<()> {
        for init in &self.initializers {
            init(lua)?;
        }
        Ok(())
    }

    pub fn resolve(
        &self,
        lua: &Lua,
        name: &str,
    ) -> mlua::Result<(Option<&Bytecode>, Option<Table>)> {
        let def = self
            .definitions
            .get(name)
            .ok_or_else(|| Error::runtime(format!("unknown module: {name}")))?;
        let native = def
            .native
            .as_ref()
            .map(|factory| factory(lua))
            .transpose()?;
        if let Some(table) = &native {
            table.set_readonly(true);
        }
        Ok((def.code.as_ref(), native))
    }
}

// Implementation of include_library!. Keep the directory representation out
// of the interface used by embedders.
pub mod embedded {
    use super::Library;

    pub use include_dir;

    pub fn library(root: &'static include_dir::Dir<'static>) -> Library {
        let mut library = Library::new();
        let mut dirs = vec![root];
        while let Some(dir) = dirs.pop() {
            dirs.extend(dir.dirs());
            for file in dir.files() {
                let path = file.path().to_string_lossy();
                if let Some(path) = path.strip_suffix(".luau") {
                    let name = path.strip_suffix("/init").unwrap_or(path);
                    library.sources.push((name.to_owned(), file.contents()));
                }
            }
        }
        library
    }
}
