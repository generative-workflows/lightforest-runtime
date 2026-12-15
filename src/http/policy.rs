use std::sync::Arc;

use anyhow::{Result, ensure};
use async_trait::async_trait;
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};

pub use url::Origin;

/// Called for each request with its parsed scheme, host and effective port.
#[async_trait]
pub trait HttpPolicy: Send + Sync {
    async fn access(&self, origin: &Origin) -> HttpAccess;
}

pub enum HttpAccess {
    Denied,
    Anonymous,
    Authenticated(HttpHeaders),
}

/// Host-supplied headers. Clones share the same immutable values.
#[derive(Clone, Default)]
pub struct HttpHeaders(Arc<HeaderMap>);

impl HttpHeaders {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn header(mut self, name: &str, value: &str) -> Result<Self> {
        let name = HeaderName::from_bytes(name.as_bytes())?;
        let mut value = HeaderValue::from_str(value)?;
        value.set_sensitive(true);
        Arc::make_mut(&mut self.0).try_insert(name, value)?;
        Ok(self)
    }
}

/// Keep the backing header map and its sensitive values private.
pub fn inject(credentials: &HttpHeaders, headers: &mut HeaderMap) -> Result<()> {
    for (name, value) in credentials.0.iter() {
        ensure!(!headers.contains_key(name), "conflicting HTTP header");
        headers.try_insert(name, value.clone())?;
    }
    Ok(())
}
