use super::{FilesystemContext, http::HttpPolicy};

/// Capabilities granted to a single entrypoint call. No access by default.
#[derive(Default)]
pub struct Context {
    pub filesystem: FilesystemContext,
    pub http: Option<Box<dyn HttpPolicy>>,
}

impl Context {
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
}
