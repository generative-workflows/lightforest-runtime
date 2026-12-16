use std::fs;
use std::io::{self, Error, ErrorKind, Write};
use std::sync::Arc;

use cap_std::fs::OpenOptions;
use once_cell::sync::OnceCell;
use tokio::runtime::Handle;
use tokio::sync::{mpsc, oneshot};
use tokio::task::spawn_blocking;
use tokio_util::sync::CancellationToken;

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

/// The logical write position belongs to the sequential writer. In particular,
/// positional I/O on Windows changes the OS cursor, which we never rely on.
#[derive(Clone)]
pub struct File(Arc<FileInner>);

struct FileInner {
    file: fs::File,
    mode: OpenMode,
    writes: OnceCell<mpsc::UnboundedSender<WriteRequest>>,
}

impl File {
    pub fn new(file: fs::File, mode: OpenMode) -> Self {
        Self(Arc::new(FileInner {
            file,
            mode,
            writes: OnceCell::new(),
        }))
    }

    pub fn len(&self) -> io::Result<u64> {
        Ok(self.0.file.metadata()?.len())
    }

    /// Resolve the range and enforce the caller's allocation limit before reading.
    pub fn read(&self, offset: u64, length: Option<usize>, limit: usize) -> io::Result<Vec<u8>> {
        if !self.0.mode.readable() {
            return Err(Error::new(
                ErrorKind::PermissionDenied,
                "file is write-only",
            ));
        }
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
        read_exact_at(&self.0.file, &mut bytes, offset)?;
        Ok(bytes)
    }

    fn require_random_write(&self) -> io::Result<()> {
        if self.0.mode == OpenMode::Read || self.0.mode.append() {
            return Err(Error::new(
                ErrorKind::PermissionDenied,
                "file does not allow positional writes",
            ));
        }
        Ok(())
    }

    pub fn write_at(&self, bytes: &[u8], mut offset: u64) -> io::Result<()> {
        self.require_random_write()?;
        write_all_at(&self.0.file, bytes, &mut offset)
    }

    pub fn set_len(&self, length: u64) -> io::Result<()> {
        self.require_random_write()?;
        self.0.file.set_len(length)
    }

    pub async fn write(
        self,
        runtime: &Handle,
        bytes: Vec<u8>,
        cancel: CancellationToken,
    ) -> io::Result<()> {
        if self.0.mode == OpenMode::Read {
            return Err(Error::new(ErrorKind::PermissionDenied, "file is read-only"));
        }
        let writer = self.0.writes.get_or_init(|| {
            let (tx, rx) = mpsc::unbounded_channel();
            runtime.spawn(write_loop(rx));
            tx
        });
        let (done, result) = oneshot::channel();
        writer
            .send(WriteRequest {
                file: self.clone(),
                bytes,
                cancel,
                done,
            })
            .map_err(|_| Error::other("file writer stopped"))?;
        // A cancelled Luau future can live until GC. Leave ownership with the job.
        drop(self);
        result.await.map_err(Error::other)?
    }
}

// Only pending requests retain the file. The idle task owns just its cursor
// and exits when the last handle drops.
struct WriteRequest {
    file: File,
    bytes: Vec<u8>,
    cancel: CancellationToken,
    done: oneshot::Sender<io::Result<()>>,
}

async fn write_loop(mut requests: mpsc::UnboundedReceiver<WriteRequest>) {
    let mut offset = 0;
    while let Some(request) = requests.recv().await {
        let job = spawn_blocking(move || {
            let WriteRequest {
                file,
                bytes,
                cancel,
                done,
            } = request;
            let result = if cancel.is_cancelled() {
                Err(ErrorKind::Interrupted.into())
            } else if file.0.mode.append() {
                (&file.0.file).write_all(&bytes)
            } else {
                write_all_at(&file.0.file, &bytes, &mut offset)
            };
            drop(file);
            let _ = done.send(result);
            offset
        });
        let Ok(next) = job.await else { break };
        offset = next;
    }
}

// Advance even on a subsequent failure, preserving any partial progress.
fn write_all_at(file: &fs::File, mut bytes: &[u8], offset: &mut u64) -> io::Result<()> {
    while !bytes.is_empty() {
        #[cfg(unix)]
        let result = std::os::unix::fs::FileExt::write_at(file, bytes, *offset);
        #[cfg(windows)]
        let result = std::os::windows::fs::FileExt::seek_write(file, bytes, *offset);
        match result {
            Ok(0) => return Err(ErrorKind::WriteZero.into()),
            Ok(n) => {
                *offset += n as u64;
                bytes = &bytes[n..];
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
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
}
