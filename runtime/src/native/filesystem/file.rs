use std::fs;
use std::io::{self, Error, ErrorKind, Write};
use std::sync::Arc;

use cap_std::fs::OpenOptions;
use either::Either;
use positioned_io::{Cursor, ReadAt, Size, WriteAt};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OpenMode {
    Read,
    Update,
    Write,
    WriteRead,
    Append,
    AppendRead,
    CreateNew,
    CreateNewRead,
}

impl OpenMode {
    pub fn options(self) -> OpenOptions {
        let mut options = OpenOptions::new();
        options.read(self.readable());
        match self {
            Self::Read => &mut options,
            Self::Update => options.write(true),
            Self::Write | Self::WriteRead => options.write(true).create(true).truncate(true),
            Self::Append | Self::AppendRead => options.append(true).create(true),
            Self::CreateNew | Self::CreateNewRead => options.write(true).create_new(true),
        };
        options
    }

    fn readable(self) -> bool {
        !matches!(self, Self::Write | Self::Append | Self::CreateNew)
    }

    fn append(self) -> bool {
        matches!(self, Self::Append | Self::AppendRead)
    }
}

/// An open file and the access granted by its owner. Clones share the OS
/// handle but never depend on its current position.
#[derive(Clone)]
pub struct File {
    inner: Arc<fs::File>,
    mode: OpenMode,
}

impl From<fs::File> for File {
    fn from(file: fs::File) -> Self {
        Self::new(file, OpenMode::Read)
    }
}

impl File {
    /// Grant only writes, even if the host opened the file for reading too.
    pub fn writable(file: fs::File) -> Self {
        Self::new(file, OpenMode::Write)
    }

    pub fn is_empty(&self) -> io::Result<bool> {
        Ok(self.len()? == 0)
    }

    pub fn new(file: fs::File, mode: OpenMode) -> Self {
        Self {
            inner: Arc::new(file),
            mode,
        }
    }

    pub fn len(&self) -> io::Result<u64> {
        Ok(self.inner.metadata()?.len())
    }

    /// Resolve the range and enforce the caller's allocation limit before reading.
    pub fn read(&self, offset: u64, length: Option<usize>, limit: usize) -> io::Result<Vec<u8>> {
        self.require_read()?;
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
        self.read_exact_at(offset, &mut bytes)?;
        Ok(bytes)
    }

    fn require_read(&self) -> io::Result<()> {
        if !self.mode.readable() {
            return Err(Error::new(
                ErrorKind::PermissionDenied,
                "file is write-only",
            ));
        }
        Ok(())
    }

    fn require_random_write(&self) -> io::Result<()> {
        if self.mode == OpenMode::Read || self.mode.append() {
            return Err(Error::new(
                ErrorKind::PermissionDenied,
                "file does not allow positional writes",
            ));
        }
        Ok(())
    }

    pub fn set_len(&self, length: u64) -> io::Result<()> {
        self.require_random_write()?;
        self.inner.set_len(length)
    }
}

impl ReadAt for File {
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        self.require_read()?;
        #[cfg(unix)]
        return self.inner.read_at(offset, buf);
        #[cfg(windows)]
        return std::os::windows::fs::FileExt::seek_read(self.inner.as_ref(), buf, offset);
    }
}

impl WriteAt for File {
    fn write_at(&mut self, offset: u64, buf: &[u8]) -> io::Result<usize> {
        self.require_random_write()?;
        #[cfg(unix)]
        return std::os::unix::fs::FileExt::write_at(self.inner.as_ref(), buf, offset);
        #[cfg(windows)]
        return std::os::windows::fs::FileExt::seek_write(self.inner.as_ref(), buf, offset);
    }

    fn write_all_at(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
        // A read-only or append handle must reject even a zero-length write.
        self.require_random_write()?;
        Cursor::new_pos(self, offset).write_all(bytes)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Size for File {
    fn size(&self) -> io::Result<Option<u64>> {
        self.inner.size()
    }
}

/// A sequential writer preserves partial progress if a later write fails.
/// Append mode delegates placement to the OS.
pub fn writer(file: File) -> io::Result<impl Write> {
    match file.mode {
        OpenMode::Read => Err(Error::new(ErrorKind::PermissionDenied, "file is read-only")),
        OpenMode::Append | OpenMode::AppendRead => Ok(Either::Left(file.inner)),
        _ => Ok(Either::Right(Cursor::new(file))),
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Seek, SeekFrom, Write};

    use positioned_io::{SizeCursor, WriteAt};

    use super::{File, OpenMode};

    #[test]
    fn positional_reads_are_independent_of_the_cursor_and_other_handles() {
        let mut source = tempfile::tempfile().unwrap();
        source.write_all(b"abcdefgh").unwrap();
        let file = File::new(source, OpenMode::Read);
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
        let file = File::new(source, OpenMode::Read);
        assert!(file.read(7, Some(2), 8).is_err());
        assert!(file.read(9, Some(0), 8).is_err());
        assert!(file.read(u64::MAX, Some(2), 8).is_err());
        assert!(file.read(0, None, 7).is_err());
        assert!(file.read(1, Some(7), 6).is_err());
    }

    #[test]
    fn cursors_have_independent_positions_and_preserve_grants() -> std::io::Result<()> {
        let handle = tempfile::tempfile()?;
        let mut output = SizeCursor::new(File::writable(handle.try_clone()?));
        output.write_all(b"wave")?;
        output.seek(SeekFrom::End(-2))?;
        output.write_all(b"ll")?;
        output.rewind()?;
        assert!(output.read_exact(&mut [0]).is_err());

        let mut file = File::from(handle);
        assert!(file.write_all_at(0, b"").is_err());
        let mut first = SizeCursor::new(file.clone());
        let mut second = SizeCursor::new(file);
        assert!(first.write_all(b"x").is_err());
        first.seek(SeekFrom::Start(1))?;
        let mut data = String::new();
        second.read_to_string(&mut data)?;
        first.read_to_string(&mut data)?;
        assert_eq!(data, "wallall");
        Ok(())
    }
}
