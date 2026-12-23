//! Each discovery or invocation owns its VM for the lifetime of one worker.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::thread;

use anyhow::{Context, Result, ensure};
use futures_lite::future::block_on;
use lightforest_runtime::mlua::{Function, InterruptHandle};
use lightforest_runtime::{Instance, InstanceConfig, JsonValue, Module};
use serde_json::Value as Json;
use tokio::io::DuplexStream;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

use super::abi::{Descriptor, Fields, Output, Request, Socket, Value};

fn spawn<T: Send + 'static>(
    name: &str,
    task: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<oneshot::Receiver<Result<T>>> {
    let (send, receive) = oneshot::channel();
    thread::Builder::new().name(name.into()).spawn(move || {
        let _ = send.send(task());
    })?;
    Ok(receive)
}

pub enum Discovery {
    Single(Descriptor),
    Named(HashMap<String, Descriptor>),
}

pub async fn discover(module: Module, config: InstanceConfig) -> Result<Discovery> {
    spawn("compute-discover", move || {
        block_on(inspect(module.instantiate(config)?))
    })?
    .await
    .context("discovery worker stopped")?
}

async fn inspect(mut vm: Instance) -> Result<Discovery> {
    let exports = vm.exports();
    let init = exports.raw_get::<Option<Function>>("init")?;
    let run = exports.raw_get::<Option<Function>>("run")?;
    ensure!(
        init.is_some() != run.is_some(),
        "export exactly one of init or run"
    );

    if let Some(discover) = exports.raw_get::<Option<Function>>("discover")? {
        let JsonValue(catalog) = vm.call(discover, ()).await.context("calling discover")?;
        let entries =
            serde_json::from_value(catalog).context("expected a map of operation descriptors")?;
        return Ok(Discovery::Named(entries));
    }

    let schema = |key| -> Result<Option<Json>> {
        Ok(exports.raw_get::<Option<JsonValue>>(key)?.map(|v| v.0))
    };
    let descriptor = Descriptor {
        name: exports.raw_get("name")?,
        description: exports.raw_get("description")?,
        config: schema("config")?,
        input: schema("input")?,
        output: schema("output")?,
    };
    Ok(Discovery::Single(descriptor))
}

/// A single invocation. Dropping an unfinished job requests cancellation.
pub struct Job {
    result: oneshot::Receiver<Result<Fields>>,
    cancel: CancelHandle,
}

impl Job {
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    pub fn cancel_handle(&self) -> CancelHandle {
        self.cancel.clone()
    }

    pub async fn result(mut self) -> Result<Fields> {
        (&mut self.result).await.context("compute worker stopped")?
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        if !self.result.is_terminated() {
            self.cancel();
        }
    }
}

/// Can still be used while another task awaits the job.
#[derive(Clone, Default)]
pub struct CancelHandle {
    token: CancellationToken,
    interrupt: Arc<OnceLock<InterruptHandle>>,
}

impl CancelHandle {
    pub fn cancel(&self) {
        // Wake suspended calls and interrupt running Luau at a safepoint.
        self.token.cancel();
        if let Some(interrupt) = self.interrupt.get() {
            interrupt.arm();
        }
    }
}

pub fn start(
    id: &str,
    module: Module,
    key: Option<&str>,
    grants: InstanceConfig,
    request: Request,
    socket: Option<DuplexStream>,
) -> Result<Job> {
    let id = id.to_owned();
    let key = key.map(str::to_owned);
    let cancel = CancelHandle::default();
    let worker = cancel.clone();
    let result = spawn("compute", move || {
        let run = async {
            ensure!(!worker.token.is_cancelled(), "job cancelled");
            let vm = module.instantiate(grants)?;
            worker.interrupt.get_or_init(|| vm.interrupt_handle());
            let call = execute(vm, key.as_deref(), request, socket);
            let output = worker.token.run_until_cancelled(call).await;
            ensure!(!worker.token.is_cancelled(), "job cancelled");
            output.context("job cancelled")?
        };
        block_on(run).with_context(|| format!("running {id}"))
    })?;
    Ok(Job { result, cancel })
}

async fn initialize(vm: &mut Instance, config: Fields, key: Option<&str>) -> Result<Function> {
    let exports = vm.exports();
    if let Some(init) = exports.raw_get::<Option<Function>>("init")? {
        return vm
            .call(init, (Value::Object(config), key))
            .await
            .context("calling init");
    }
    ensure!(config.is_empty(), "config requires an init function");
    Ok(exports.raw_get("run")?)
}

async fn execute(
    mut vm: Instance,
    key: Option<&str>,
    request: Request,
    socket: Option<DuplexStream>,
) -> Result<Fields> {
    let run = initialize(&mut vm, request.config, key).await?;
    let Output(fields) = vm
        .call(run, (Value::Object(request.input), socket.map(Socket), key))
        .await?;
    Ok(fields)
}
