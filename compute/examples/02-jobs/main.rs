use std::path::Path;

use anyhow::Result;
use futures_lite::future::block_on;
use lightforest_compute::jobs::{self, Registry};
use lightforest_runtime::{
    Capabilities, FilesystemAccess, FilesystemContext, InstanceConfig, Runtime,
};

fn main() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let example = root.join("examples/02-jobs");

    let worker = Runtime::builder()
        .library("compute", lightforest_compute::library())
        .build()?;
    let registry = Registry::default();
    let module = worker.load_module(example.join("worker"))?;
    block_on(registry.register("inspect", module, InstanceConfig::new()))?;

    let app = Runtime::builder()
        .library("compute", jobs::library(registry))
        .build()?;
    let filesystem = FilesystemContext::new().mount(
        "models",
        root.join("tests/fixtures"),
        FilesystemAccess::ReadOnly,
    )?;
    let config = InstanceConfig::new().capabilities(Capabilities::new().filesystem(filesystem));
    let mut vm = app.load_module(example.join("app"))?.instantiate(config)?;
    let main = vm.exports().get("main")?;
    block_on(vm.call(main, ()))
}
