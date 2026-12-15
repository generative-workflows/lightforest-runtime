//! Embed Lightforest modules in fresh Luau VMs.
//!
//! ```no_run
//! use lightforest_runtime::{Context, Runtime};
//!
//! let mut runtime = Runtime::new();
//! let (module, _) = runtime.add_module("./my_module")?;
//! runtime.module(module)?.run(Context::new(), "generate")?;
//! # Ok::<(), anyhow::Error>(())
//! ```

mod bindings;
mod context;
mod filesystem;
mod http;
mod module;
mod program;
mod resolver;
mod runtime;
mod safetensors;
mod scheduler;
mod tensor;

pub use context::Context;
pub use filesystem::FilesystemContext;
pub use http::{HttpAccess, HttpHeaders, HttpPolicy, Origin};
pub use module::Entrypoints;
pub use runtime::{Module, ModuleId, Runtime};
