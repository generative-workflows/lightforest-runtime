use std::env;
use std::path::PathBuf;

use anyhow::Result;
use lightforest_runtime::{InstanceConfig, Runtime};

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let source = args.next().map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/01-hello-world")
    });
    let entrypoint = args.next().unwrap_or_else(|| "main".to_owned());
    let runtime = Runtime::builder()
        .library("inference", lightforest_inference::library())
        .build()?;
    let module = runtime.load_module(source)?;
    let mut instance = module.instantiate(InstanceConfig::new())?;
    let function = instance.exports().get(entrypoint)?;
    futures_lite::future::block_on(instance.call(function, ()))
}
