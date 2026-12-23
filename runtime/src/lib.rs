//! Compile Lightforest modules and instantiate independent Luau VMs.
//!
//! ```no_run
//! use lightforest_runtime::{InstanceConfig, Runtime};
//! # async fn example() -> anyhow::Result<()> {
//!
//! let runtime = Runtime::new();
//! let module = runtime.load_module("./my_module")?;
//! let mut instance = module.instantiate(InstanceConfig::new())?;
//! let generate = instance.exports().get("generate")?;
//! let text = instance.call::<String>(generate, "hello").await?;
//! # Ok(())
//! # }
//! ```

mod native;
mod runtime;
mod stdlib;

pub use mlua;
pub use native::filesystem::{File, FilesystemAccess, FilesystemContext};
pub use native::http::{HttpAccess, HttpHeaders, HttpPolicy, Origin};
pub use native::io::{ReadStream, WriteStream};
pub use native::process::{ProcessPolicy, ProcessRequest};
pub use runtime::{
    Capabilities, Instance, InstanceConfig, InstanceContext, Library, Module, Runtime,
    RuntimeBuilder,
};
pub use stdlib::{JsonShape, JsonValue};

#[doc(hidden)]
pub use runtime::embedded as __embedded;

/// Embed a directory of Luau modules as a [Library]. Both `a.luau` and
/// `a/init.luau` register the logical path `a`. Duplicate paths fail at build.
/// Use `cargo:rerun-if-changed` in build.rs to track directory additions.
///
/// ```
/// let library = lightforest_runtime::include_library!("$CARGO_MANIFEST_DIR/std");
/// ```
#[macro_export]
macro_rules! include_library {
    ($path:tt) => {{
        use $crate::__embedded::include_dir;
        static SOURCES: include_dir::Dir<'static> = include_dir::include_dir!($path);
        $crate::__embedded::library(&SOURCES)
    }};
}
