#![cfg_attr(not(test), expect(dead_code, reason = "no native File producer yet"))]

use std::fs;
use std::io::{self, Error, ErrorKind};
use std::sync::Arc;

/// An open file shared by its owners. Reads never depend on a shared cursor.
#[derive(Clone)]
pub struct File(Arc<fs::File>);

impl File {
    pub fn new(file: fs::File) -> Self {
        Self(Arc::new(file))
    }

    pub fn len(&self) -> io::Result<u64> {
        Ok(self.0.metadata()?.len())
    }

    /// Resolve the range and enforce the caller's allocation limit before reading.
    pub fn read(&self, offset: u64, length: Option<usize>, limit: usize) -> io::Result<Vec<u8>> {
        let outside = || Error::new(ErrorKind::UnexpectedEof, "read range exceeds file size");
        let remaining = self.len()?.checked_sub(offset).ok_or_else(outside)?;
        let size = length.map_or(remaining, |n| n as u64);
        if size > remaining {
            return Err(outside());
        }
        if size > limit as u64 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "read exceeds buffer size limit",
            ));
        }

        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size as usize)
            .map_err(Error::other)?;
        bytes.resize(size as usize, 0);
        read_exact_at(&self.0, &mut bytes, offset)?;
        Ok(bytes)
    }
}

#[cfg(unix)]
fn read_exact_at(file: &fs::File, bytes: &mut [u8], offset: u64) -> io::Result<()> {
    use std::os::unix::fs::FileExt;

    file.read_exact_at(bytes, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &fs::File, mut bytes: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;

    while !bytes.is_empty() {
        match file.seek_read(bytes, offset) {
            Ok(0) => return Err(ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                offset += n as u64;
                bytes = &mut bytes[n..];
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::File;

    #[test]
    fn positional_reads_are_independent_of_the_cursor_and_other_handles() {
        let mut source = tempfile::tempfile().unwrap();
        source.write_all(b"abcdefgh").unwrap();
        let file = File::new(source);
        let other = file.clone();

        assert_eq!(file.len().unwrap(), 8);
        assert_eq!(file.read(4, Some(2), 8).unwrap(), b"ef");
        assert_eq!(other.read(0, None, 8).unwrap(), b"abcdefgh");
        assert_eq!(file.read(2, None, 8).unwrap(), b"cdefgh");
        drop(file);
        assert_eq!(other.read(8, Some(0), 8).unwrap(), b"");
        assert_eq!(other.read(8, None, 8).unwrap(), b"");
    }

    #[test]
    fn reads_reject_ranges_outside_the_file_or_buffer_limit() {
        let source = tempfile::tempfile().unwrap();
        source.set_len(8).unwrap();
        let file = File::new(source);
        assert!(file.read(7, Some(2), 8).is_err());
        assert!(file.read(9, Some(0), 8).is_err());
        assert!(file.read(u64::MAX, Some(2), 8).is_err());
        assert!(file.read(0, None, 7).is_err());
        assert!(file.read(1, Some(7), 6).is_err());
    }
}
