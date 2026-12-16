use std::sync::Arc;

use mlua::{Error, Function, Lua, Result, Table, Value};

use super::Chunks;
use super::library::{Libraries, valid_component};

/// Every VM has one cache shared by local modules and registered libraries.
#[derive(Clone)]
struct Resolver {
    chunks: Chunks,
    libraries: Arc<Libraries>,
    cache: Table,
    loading: Table,
}

pub fn install(lua: &Lua, chunks: Chunks, libraries: Arc<Libraries>) -> Result<()> {
    let resolver = Resolver {
        chunks,
        libraries,
        cache: lua.create_table()?,
        loading: lua.create_table()?,
    };
    lua.globals().set("require", resolver.require(lua, ".")?)
}

fn canonical(base: &str, request: &str) -> Result<String> {
    let invalid = || Error::runtime(format!("invalid module path: {request}"));
    let (root, path) = if request.starts_with("./") {
        (base, request)
    } else {
        let (prefix, path) = request.split_once('/').ok_or_else(invalid)?;
        let namespace = prefix
            .strip_prefix('@')
            .filter(|s| valid_component(s))
            .ok_or_else(invalid)?;
        if namespace == "lib" {
            let root = base
                .split('/')
                .next()
                .filter(|s| s.starts_with('@'))
                .ok_or_else(invalid)?;
            (root, path)
        } else {
            (prefix, path)
        }
    };
    let mut parts = vec![root];
    for part in path.split('/') {
        match part {
            "." => {}
            s if valid_component(s) => parts.push(s),
            _ => return Err(invalid()),
        }
    }
    if parts.len() == 1 || matches!(parts.last(), Some(&"init")) {
        return Err(invalid());
    }
    Ok(parts.join("/"))
}

impl Resolver {
    // Capture the importing directory even for calls after the importer returns.
    fn require(&self, lua: &Lua, base: &str) -> Result<Function> {
        let resolver = self.clone();
        let base = base.to_owned();
        lua.create_function(move |lua, request: String| {
            let path = canonical(&base, &request)?;
            let name = path.as_str();
            let cached: Value = resolver.cache.raw_get(name)?;
            if !cached.is_nil() {
                return Ok(cached);
            }
            if resolver.loading.contains_key(name)? {
                return Err(Error::runtime(format!("circular require: {name}")));
            }
            resolver.loading.raw_set(name, true)?;
            let result = resolver.resolve(lua, name);
            resolver.loading.raw_remove(name)?;
            let module = result?;
            resolver.cache.raw_set(name, &module)?;
            Ok(module)
        })
    }

    fn resolve(&self, lua: &Lua, name: &str) -> Result<Value> {
        let (source, native) = if name.starts_with('@') {
            self.libraries.resolve(lua, name)?
        } else {
            (self.chunks.resolve(name), None)
        };
        let Some(source) = source else {
            return native
                .map(Value::Table)
                .ok_or_else(|| Error::runtime(format!("unknown module: {name}")));
        };
        let (base, _) = name
            .rsplit_once('/')
            .expect("canonical paths include a root");
        let env = lua.create_table()?;
        let meta = lua.create_table()?;
        meta.set("__index", lua.globals())?;
        env.set_metatable(Some(meta))?;
        env.set("require", self.require(lua, base)?)?;
        let chunk = source.load(lua).set_environment(env).set_name(name);
        match native {
            Some(native) => chunk.call(native),
            None => chunk.call(()),
        }
    }
}
