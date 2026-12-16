mod policy;

use std::io::{self, Error};
use std::process::{ExitStatus, Stdio};
use std::sync::Arc;
use std::time::Duration;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{self, Command as TokioCommand};
use tokio::sync::watch;
use tokio::time;
use tokio_util::sync::CancellationToken;

use super::io::{ReadStream, WriteStream};

pub use policy::{ProcessPolicy, ProcessRequest};

pub struct Command {
    pub request: ProcessRequest,
    pub policy: Arc<dyn ProcessPolicy>,
}

pub struct Output {
    pub status: ExitStatus,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub timed_out: bool,
}

impl Command {
    async fn launch(self) -> io::Result<process::Child> {
        if !self.policy.allow(&self.request).await {
            return Err(Error::new(
                io::ErrorKind::PermissionDenied,
                "process access denied",
            ));
        }
        let mut command = TokioCommand::new(self.request.program);
        if let Some(cwd) = self.request.cwd {
            command.current_dir(cwd);
        }
        command
            .args(self.request.args)
            .envs(self.request.env)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
    }

    pub async fn run(self, input: Vec<u8>, timeout: Option<Duration>) -> io::Result<Output> {
        let mut child = self.launch().await?;
        let mut stdin = child.stdin.take().expect("launch pipes stdin");
        let mut stdout = child.stdout.take().expect("launch pipes stdout");
        let mut stderr = child.stderr.take().expect("launch pipes stderr");
        let mut out = Vec::new();
        let mut err = Vec::new();

        // Drain both pipes while supplying input. Closing stdin signals EOF.
        let communicate = async {
            let (status, _, _, _) = tokio::try_join!(
                child.wait(),
                async move { stdin.write_all(&input).await },
                stdout.read_to_end(&mut out),
                stderr.read_to_end(&mut err),
            )?;
            Ok::<_, Error>(status)
        };
        let (status, timed_out) = match timeout {
            None => (communicate.await?, false),
            Some(limit) => match time::timeout(limit, communicate).await {
                Ok(status) => (status?, false),
                Err(_) => (terminate(&mut child).await?, true),
            },
        };
        Ok(Output {
            status,
            stdout: out,
            stderr: err,
            timed_out,
        })
    }

    pub async fn spawn(self) -> io::Result<Spawned> {
        let mut child = self.launch().await?;
        let stdin = WriteStream::new(child.stdin.take().expect("launch pipes stdin"));
        let stdout = ReadStream::new(child.stdout.take().expect("launch pipes stdout"));
        let stderr = ReadStream::new(child.stderr.take().expect("launch pipes stderr"));
        let (done, status) = watch::channel(None);
        let kill = CancellationToken::new();
        let requested = kill.clone();

        // One task owns the OS child. Waiters share its final result and can
        // request termination even while another coroutine is waiting.
        tokio::spawn(async move {
            let result = tokio::select! {
                result = child.wait() => result,
                _ = requested.cancelled() => terminate(&mut child).await,
                // No handles remain. Dropping the child triggers kill_on_drop.
                _ = done.closed() => return,
            };
            let _ = done.send(Some(result));
        });
        Ok(Spawned {
            child: Child { kill, status },
            stdin,
            stdout,
            stderr,
        })
    }
}

async fn terminate(child: &mut process::Child) -> io::Result<ExitStatus> {
    child.start_kill()?;
    child.wait().await
}

pub struct Spawned {
    pub child: Child,
    pub stdin: WriteStream,
    pub stdout: ReadStream,
    pub stderr: ReadStream,
}

pub struct Child {
    kill: CancellationToken,
    status: watch::Receiver<Option<io::Result<ExitStatus>>>,
}

impl Child {
    pub async fn wait(&self) -> io::Result<ExitStatus> {
        let mut status = self.status.clone();
        let result = status
            .wait_for(Option::is_some)
            .await
            .map_err(|_| Error::other("process monitor stopped"))?;
        match result.as_ref().expect("wait_for requires a result") {
            Ok(status) => Ok(*status),
            Err(error) => Err(Error::new(error.kind(), error.to_string())),
        }
    }

    pub async fn kill(&self) -> io::Result<ExitStatus> {
        self.kill.cancel();
        self.wait().await
    }
}
