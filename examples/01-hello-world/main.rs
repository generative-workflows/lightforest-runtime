use std::env;
use std::path::PathBuf;

use anyhow::Result;
use lightforest_runtime::{Context, Runtime};

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let source = args.next().map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/01-hello-world")
    });
    let entrypoint = args.next().unwrap_or_else(|| "main".to_owned());
    let mut runtime = Runtime::new();
    let (id, _) = runtime.add_module(source)?;
    runtime.module(id)?.run(Context::new(), &entrypoint)
}
