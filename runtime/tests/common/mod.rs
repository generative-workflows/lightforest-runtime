use futures_lite::future::block_on;
use lightforest_runtime::{Capabilities, InstanceConfig, Module};

pub fn call(module: &Module, grants: Capabilities, name: &str) -> anyhow::Result<()> {
    let mut instance = module.instantiate(InstanceConfig::new().capabilities(grants))?;
    let function = instance.exports().get(name)?;
    block_on(instance.call(function, ()))
}
