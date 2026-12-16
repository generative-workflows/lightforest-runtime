use std::sync::Arc;

use mlua::{Error, Lua};

use super::Runtime;
use crate::native::filesystem::FilesystemContext;
use crate::native::http::HttpPolicy;
use crate::native::process::ProcessPolicy;

/// Grants for one VM instance. No access by default.
#[derive(Default)]
pub struct Capabilities {
    filesystem: FilesystemContext,
    http: Option<Box<dyn HttpPolicy>>,
    process: Option<Box<dyn ProcessPolicy>>,
}

impl Capabilities {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn filesystem(mut self, filesystem: FilesystemContext) -> Self {
        self.filesystem = filesystem;
        self
    }

    pub fn http(mut self, policy: Box<dyn HttpPolicy>) -> Self {
        self.http = Some(policy);
        self
    }

    pub fn process(mut self, policy: Box<dyn ProcessPolicy>) -> Self {
        self.process = Some(policy);
        self
    }
}

/// Resources available to trusted native bindings after instance initialization.
pub struct InstanceContext {
    filesystem: Arc<FilesystemContext>,
}

impl InstanceContext {
    /// Get the current filesystem. Unavailable during module initialization.
    pub fn filesystem(lua: &Lua) -> mlua::Result<Arc<FilesystemContext>> {
        lua.app_data_ref::<Self>()
            .map(|context| context.filesystem.clone())
            .ok_or_else(|| Error::runtime("filesystem unavailable during initialization"))
    }
}

pub fn install(lua: &Lua, runtime: &Runtime, grants: Capabilities) -> anyhow::Result<()> {
    lua.set_app_data(runtime.0.executor.clone());
    lua.set_app_data(InstanceContext {
        filesystem: Arc::new(grants.filesystem),
    });
    if let Some(policy) = grants.http {
        lua.set_app_data(runtime.http(policy)?);
    }
    if let Some(policy) = grants.process {
        lua.set_app_data(Arc::<dyn ProcessPolicy>::from(policy));
    }
    Ok(())
}
