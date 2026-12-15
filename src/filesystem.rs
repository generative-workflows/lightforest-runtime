use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Error, ErrorKind};
use std::path::Path;

use cap_std::{ambient_authority, fs::Dir};

/// Read-only directories exposed under absolute virtual paths for one invocation.
#[derive(Default)]
pub struct FilesystemContext {
    mounts: HashMap<String, Dir>,
}

fn valid_component(name: &str) -> bool {
    !matches!(name, "" | "." | "..") && !name.contains(['/', '\\', ':', '\0'])
}

impl FilesystemContext {
    pub fn new() -> Self {
        Self::default()
    }

    /// Mount a host directory at a unique top-level name, such as "models".
    pub fn mount(mut self, name: &str, path: impl AsRef<Path>) -> io::Result<Self> {
        if !valid_component(name) {
            return Err(Error::new(ErrorKind::InvalidInput, "invalid mount name"));
        }
        if self.mounts.contains_key(name) {
            return Err(Error::new(ErrorKind::AlreadyExists, "duplicate mount"));
        }
        let dir = Dir::open_ambient_dir(path, ambient_authority())?;
        self.mounts.insert(name.to_owned(), dir);
        Ok(self)
    }

    /// Open a file such as /models/weights.safetensors relative to its mount.
    pub fn open(&self, path: &str) -> io::Result<File> {
        let invalid = || Error::new(ErrorKind::InvalidInput, "invalid virtual file path");
        let (name, relative) = path
            .strip_prefix('/')
            .and_then(|p| p.split_once('/'))
            .ok_or_else(invalid)?;
        if !relative.split('/').all(valid_component) {
            return Err(invalid());
        }
        let dir = self
            .mounts
            .get(name)
            .ok_or_else(|| Error::new(ErrorKind::PermissionDenied, "unknown mount"))?;
        Ok(dir.open(relative)?.into_std())
    }
}
