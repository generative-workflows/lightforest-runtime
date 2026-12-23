use std::rc::Rc;

use anyhow::Result;
use positioned_io::ReadAt;

/// A logical mapping keeps the opened file alive without borrowing mutable
/// file contents as a Rust slice. Reads run synchronously on the VM thread.
#[derive(Clone)]
pub struct Region {
    file: Rc<dyn ReadAt>,
    offset: u64,
    length: usize,
}

impl Region {
    pub fn new(file: Rc<dyn ReadAt>, offset: u64, length: usize) -> Self {
        Self {
            file,
            offset,
            length,
        }
    }

    pub fn read(&self) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(self.length)?;
        bytes.resize(self.length, 0);
        self.file.read_exact_at(self.offset, &mut bytes)?;
        Ok(bytes)
    }
}
