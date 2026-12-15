use std::env;
use std::path::PathBuf;

use anyhow::Result;
use lightforest_runtime::{Context, Mode, Module, Runtime};

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let source = args.next().map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/01-hello-world")
    });
    let entrypoint = args.next().unwrap_or_else(|| "main".to_owned());
    let runtime = Runtime::new();
    let module = Module::new(source, Mode::Inference)?;
    runtime.run(&module, Context::new(), &entrypoint)
}
