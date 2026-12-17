use super::io::input;
use crate::native::process::{self, Command, Output, ProcessPolicy, ProcessRequest, Spawned};
use crate::runtime::Executor;
use lightforest_scheduler::cancellation_token;
use mlua::{
    AnyUserData, Error, IntoLua, Lua, MetaMethod, Result, Table, UserData, UserDataFields,
    UserDataMethods, Value,
};
use std::collections::HashMap;
use std::io;
use std::process::ExitStatus;
use std::sync::Arc;
use std::time::Duration;

fn string(value: Value) -> Result<String> {
    let Value::String(s) = value else {
        return Err(Error::runtime("expected a string"));
    };
    Ok(s.to_str()?.to_owned())
}

fn request(args: Table, options: &Table) -> Result<ProcessRequest> {
    let len = args.raw_len();
    if len == 0 {
        return Err(Error::runtime("expected a non-empty argument array"));
    }
    for pair in args.pairs::<Value, Value>() {
        let (key, _) = pair?;
        if !key.as_usize().is_some_and(|i| (1..=len).contains(&i)) {
            return Err(Error::runtime("expected a dense argument array"));
        }
    }
    let program = string(args.raw_get(1)?)?;
    let args = (2..=len)
        .map(|i| string(args.raw_get(i)?))
        .collect::<Result<_>>()?;
    let cwd = options
        .raw_get::<Option<Value>>("cwd")?
        .map(string)
        .transpose()?;
    let mut env = HashMap::new();
    if let Some(vars) = options.raw_get::<Option<Table>>("env")? {
        for pair in vars.pairs::<Value, Value>() {
            let (key, value) = pair?;
            let name = string(key)?;
            if name.is_empty() || name.contains('=') {
                return Err(Error::runtime("invalid environment variable name"));
            }
            env.insert(name, string(value)?);
        }
    }
    Ok(ProcessRequest {
        program,
        args,
        cwd,
        env,
    })
}

fn timeout(value: Value) -> Result<Option<Duration>> {
    let invalid = || Error::runtime("expected a non-negative timeout in seconds");
    let seconds = match value {
        Value::Nil => return Ok(None),
        Value::Integer(n) => n as f64,
        Value::Number(n) => n,
        _ => return Err(invalid()),
    };
    Duration::try_from_secs_f64(seconds)
        .map(Some)
        .map_err(|_| invalid())
}

async fn execute<T, F>(
    lua: Lua,
    request: ProcessRequest,
    start: impl FnOnce(Command) -> F,
) -> Result<T>
where
    T: Send + 'static,
    F: Future<Output = io::Result<T>> + Send + 'static,
{
    let executor = lua
        .app_data_ref::<Arc<Executor>>()
        .ok_or_else(|| Error::runtime("processes unavailable during initialization"))?
        .clone();
    let policy = lua
        .app_data_ref::<Arc<dyn ProcessPolicy>>()
        .ok_or_else(|| Error::runtime("process access denied"))?
        .clone();
    let operation = start(Command { request, policy });
    let token = cancellation_token(&lua)?;
    drop(lua);
    // Cancelling a Luau task can stop polling its future. Observe cancellation
    // on Tokio itself so a pending run drops its child promptly.
    let task = executor
        .handle()?
        .spawn(async move { token.run_until_cancelled(operation).await });
    let result = task
        .await
        .map_err(Error::external)?
        .ok_or_else(|| Error::runtime("process operation cancelled"))?;
    Ok(result?)
}

struct Status(ExitStatus);

impl Status {
    fn table(self, lua: &Lua) -> Result<Table> {
        let table = lua.create_table()?;
        table.set("ok", self.0.success())?;
        table.set("exitCode", self.0.code())?;
        Ok(table)
    }
}

impl IntoLua for Status {
    fn into_lua(self, lua: &Lua) -> Result<Value> {
        Ok(Value::Table(self.table(lua)?))
    }
}

impl IntoLua for Output {
    fn into_lua(self, lua: &Lua) -> Result<Value> {
        let result = Status(self.status).table(lua)?;
        if self.timed_out {
            result.set("ok", false)?;
        }
        result.set("timedOut", self.timed_out)?;
        result.set("stdout", lua.create_string(self.stdout)?)?;
        result.set("stderr", lua.create_string(self.stderr)?)?;
        Ok(Value::Table(result))
    }
}

struct Child {
    process: process::Child,
    stdin: AnyUserData,
    stdout: AnyUserData,
    stderr: AnyUserData,
}

impl IntoLua for Spawned {
    fn into_lua(self, lua: &Lua) -> Result<Value> {
        Child {
            process: self.child,
            stdin: lua.create_userdata(self.stdin)?,
            stdout: lua.create_userdata(self.stdout)?,
            stderr: lua.create_userdata(self.stderr)?,
        }
        .into_lua(lua)
    }
}

impl UserData for Child {
    fn add_fields<F: UserDataFields<Self>>(fields: &mut F) {
        fields.add_meta_field(MetaMethod::Type, "Child");
        fields.add_field_method_get("stdin", |_, child| Ok(child.stdin.clone()));
        fields.add_field_method_get("stdout", |_, child| Ok(child.stdout.clone()));
        fields.add_field_method_get("stderr", |_, child| Ok(child.stderr.clone()));
    }

    fn add_methods<M: UserDataMethods<Self>>(methods: &mut M) {
        methods.add_async_method("wait", |_, child, ()| async move {
            Ok(Status(child.process.wait().await?))
        });
        methods.add_async_method("kill", |_, child, ()| async move {
            Ok(Status(child.process.kill().await?))
        });
    }
}

pub fn module(lua: &Lua) -> Result<Table> {
    let module = lua.create_table()?;
    module.set(
        "run",
        lua.create_async_function(|lua, (args, opts): (Table, Table)| async move {
            let request = request(args, &opts)?;
            let stdin = opts
                .raw_get::<Option<Value>>("stdin")?
                .map(input)
                .transpose()?
                .unwrap_or_default();
            let timeout = timeout(opts.raw_get("timeout")?)?;
            execute(lua, request, |command| command.run(stdin, timeout)).await
        })?,
    )?;
    module.set(
        "spawn",
        lua.create_async_function(|lua, (args, opts): (Table, Table)| async move {
            let request = request(args, &opts)?;
            execute(lua, request, Command::spawn).await
        })?,
    )?;
    Ok(module)
}
