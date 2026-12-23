use lightforest_runtime::mlua::{Error, Lua, Result, Table, UserDataRef};

use super::execution;
use crate::inference::tensor::{DType, Tensor, kernels::nvfp4::Parts};

type T = UserDataRef<Tensor>;
type LinearArgs = (T, Table, Vec<i64>, Option<T>, String);

fn with_parts<R>(parts: &Table, apply: impl FnOnce(Parts<'_>) -> anyhow::Result<R>) -> Result<R> {
    let data: T = parts.get("data")?;
    let block: T = parts.get("blockScale")?;
    let global: T = parts.get("globalScale")?;
    apply(Parts {
        data: &data,
        block: &block,
        global: &global,
    })
    .map_err(Error::external)
}

pub fn nvfp4(lua: &Lua) -> Result<Table> {
    let fp4 = lua.create_table()?;
    fp4.set(
        "validate",
        lua.create_function(|_, (shape, parts): (Vec<i64>, Table)| {
            with_parts(&parts, |p| p.validate(&shape))
        })?,
    )?;
    fp4.set(
        "dequantize",
        lua.create_function(|lua, (parts, shape, dtype): (Table, Vec<i64>, String)| {
            let ctx = execution(lua)?;
            with_parts(&parts, |p| {
                p.dequantize(&ctx, &shape, DType::parse(&dtype)?)
            })
        })?,
    )?;
    fp4.set(
        "linear",
        lua.create_function(|lua, (x, parts, shape, bias, dtype): LinearArgs| {
            let ctx = execution(lua)?;
            with_parts(&parts, |p| {
                p.linear(&ctx, &x, &shape, bias.as_deref(), DType::parse(&dtype)?)
            })
        })?,
    )?;
    Ok(fp4)
}
