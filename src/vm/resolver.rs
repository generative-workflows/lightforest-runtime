use include_dir::{Dir, include_dir};
use mlua::{Error, Function, Lua, Result, Table, Value, chunk::ChunkMode};

use super::Chunks;
use crate::runtime::Mode;
use crate::stdlib;

static STD: Dir<'_> = include_dir!("$CARGO_MANIFEST_DIR/std");

pub fn install(lua: &Lua, chunks: Chunks, mode: Mode) -> Result<()> {
    lua.set_app_data(chunks);
    let require = make_require(lua, mode, ".", lua.create_table()?, lua.create_table()?)?;
    lua.set_named_registry_value("lightforest/require", &require)?;
    lua.globals().set("require", require)
}

fn canonical(base: &str, request: &str) -> Result<String> {
    let invalid = || Error::runtime(format!("invalid module path: {request}"));
    let (root, path) = if let Some(path) = request.strip_prefix("@std/") {
        ("@std", path)
    } else if request.starts_with("./") {
        (base, request)
    } else {
        return Err(invalid());
    };
    let mut parts: Vec<_> = root.split('/').collect();
    for part in path.split('/') {
        match part {
            "." => {}
            s if !s.is_empty()
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-')) =>
            {
                parts.push(s)
            }
            _ => return Err(invalid()),
        }
    }
    if parts.len() == 1 || matches!(parts.last(), Some(&"init")) {
        return Err(invalid());
    }
    Ok(parts.join("/"))
}

// Capture the importing module's directory even for calls made after it returns.
fn make_require(
    lua: &Lua,
    mode: Mode,
    base: &str,
    cache: Table,
    loading: Table,
) -> Result<Function> {
    let base = base.to_owned();
    lua.create_function(move |lua, request: String| {
        let path = canonical(&base, &request)?;
        let name = path.as_str();
        let cached: Value = cache.raw_get(name)?;
        if !cached.is_nil() {
            return Ok(cached);
        }
        if loading.contains_key(name)? {
            return Err(Error::runtime(format!("circular require: {name}")));
        }
        loading.raw_set(name, true)?;
        let result = resolve(lua, mode, name, &cache, &loading);
        loading.raw_remove(name)?;
        let module = result?;
        cache.raw_set(name, &module)?;
        Ok(module)
    })
}

fn resolve(lua: &Lua, mode: Mode, name: &str, cache: &Table, loading: &Table) -> Result<Value> {
    let chunks;
    let chunk = if let Some(path) = name.strip_prefix("@std/") {
        let unknown = || Error::runtime(format!("unknown standard module: {name}"));
        let library = path.split_once('/').map_or(path, |(root, _)| root);
        if !stdlib::available(mode, library) {
            return Err(unknown());
        }
        let bytes = STD
            .get_file(format!("{path}.luau"))
            .or_else(|| STD.get_file(format!("{path}/init.luau")))
            .ok_or_else(unknown)?
            .contents();
        lua.load(bytes).set_mode(ChunkMode::Text)
    } else {
        chunks = lua
            .app_data_ref::<Chunks>()
            .ok_or_else(|| Error::runtime("missing module chunks"))?
            .clone();
        chunks
            .resolve(name)
            .ok_or_else(|| Error::runtime(format!("unknown module: {name}")))?
            .load(lua)
    };
    let (base, _) = name
        .rsplit_once('/')
        .expect("canonical paths include a root");
    let env = lua.create_table()?;
    let meta = lua.create_table()?;
    meta.set("__index", lua.globals())?;
    env.set_metatable(Some(meta))?;
    env.set(
        "require",
        make_require(lua, mode, base, cache.clone(), loading.clone())?,
    )?;
    let chunk = chunk.set_environment(env).set_name(name);
    match stdlib::module(lua, name)? {
        Some(native) => chunk.call(native),
        None => chunk.call(()),
    }
}
