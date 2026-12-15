use std::io::{self, ErrorKind};
use std::path::Path;

use cap_std::{ambient_authority, fs::Dir};

/// Sorted names discovered from the module's returned table.
pub type Entrypoints = Vec<String>;

pub struct Source(Dir);

impl Source {
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        Ok(Self(Dir::open_ambient_dir(path, ambient_authority())?))
    }

    pub fn init(&self) -> io::Result<Vec<u8>> {
        self.0.read("init.luau")
    }

    pub fn resolve(&self, name: &str) -> io::Result<Vec<u8>> {
        match self.0.read(format!("{name}.luau")) {
            Err(e) if e.kind() == ErrorKind::NotFound => self.0.read(format!("{name}/init.luau")),
            result => result,
        }
    }
}
