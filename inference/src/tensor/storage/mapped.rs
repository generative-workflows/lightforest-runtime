use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::rc::Rc;

use anyhow::Result;

/// A logical mapping keeps the opened file alive without borrowing mutable
/// file contents as a Rust slice. Reads run synchronously on the VM thread.
#[derive(Clone)]
pub struct Region {
    file: Rc<File>,
    offset: u64,
    length: usize,
}

impl Region {
    pub fn new(file: Rc<File>, offset: u64, length: usize) -> Self {
        Self {
            file,
            offset,
            length,
        }
    }

    pub fn read(&self) -> Result<Vec<u8>> {
        let mut file = self.file.as_ref();
        file.seek(SeekFrom::Start(self.offset))?;
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(self.length)?;
        bytes.resize(self.length, 0);
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }
}
