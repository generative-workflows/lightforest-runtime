use std::io::{self, Error, ErrorKind};

use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};

pub struct ReadStream(BufReader<Box<dyn AsyncRead + Send + Unpin>>);

impl ReadStream {
    pub fn new(reader: impl AsyncRead + Send + Unpin + 'static) -> Self {
        Self(BufReader::new(Box::new(reader)))
    }

    pub async fn read(&mut self, max: usize) -> io::Result<Option<Vec<u8>>> {
        if max == 0 {
            return Ok(Some(Vec::new()));
        }
        let available = self.0.fill_buf().await?;
        if available.is_empty() {
            return Ok(None);
        }
        let bytes = available[..max.min(available.len())].to_vec();
        self.0.consume(bytes.len());
        Ok(Some(bytes))
    }

    pub async fn read_exactly(&mut self, len: usize) -> io::Result<Vec<u8>> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len).map_err(Error::other)?;
        bytes.resize(len, 0);
        self.0.read_exact(&mut bytes).await?;
        Ok(bytes)
    }

    pub async fn read_line(&mut self) -> io::Result<Option<Vec<u8>>> {
        // Luau strings can contain arbitrary bytes, including invalid UTF-8.
        let mut bytes = Vec::new();
        if self.0.read_until(b'\n', &mut bytes).await? == 0 {
            return Ok(None);
        }
        if bytes.last() == Some(&b'\n') {
            bytes.pop();
            if bytes.last() == Some(&b'\r') {
                bytes.pop();
            }
        }
        Ok(Some(bytes))
    }
}

pub struct WriteStream(Option<Box<dyn AsyncWrite + Send + Unpin>>);

impl WriteStream {
    pub fn new(writer: impl AsyncWrite + Send + Unpin + 'static) -> Self {
        Self(Some(Box::new(writer)))
    }

    pub async fn write(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.0
            .as_mut()
            .ok_or_else(|| Error::new(ErrorKind::BrokenPipe, "stream is closed"))?
            .write_all(bytes)
            .await
    }

    pub async fn close(&mut self) -> io::Result<()> {
        if let Some(writer) = &mut self.0 {
            writer.shutdown().await?;
            self.0 = None;
        }
        Ok(())
    }
}
