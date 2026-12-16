use std::collections::HashMap;

use async_trait::async_trait;

/// The exact launch parameters supplied by Luau. The program is unresolved
/// and env contains overrides to the host environment. Both run and spawn
/// use the same policy, before any child is launched.
pub struct ProcessRequest {
    pub program: String,
    pub args: Vec<String>,
    pub cwd: Option<String>,
    pub env: HashMap<String, String>,
}

/// Authorizes a child process. An allowed child runs with host permissions,
/// independently of the invocation's filesystem and HTTP grants.
#[async_trait]
pub trait ProcessPolicy: Send + Sync {
    async fn allow(&self, request: &ProcessRequest) -> bool;
}
