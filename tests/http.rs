use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use lightforest_runtime::{
    Context, HttpAccess, HttpHeaders, HttpPolicy, Mode, Module, Origin, Runtime,
};
use tempfile::tempdir;
use url::Url;

#[derive(Clone)]
struct Policy {
    origin: Origin,
    headers: HttpHeaders,
}

#[async_trait]
impl HttpPolicy for Policy {
    async fn access(&self, origin: &Origin) -> HttpAccess {
        if origin == &self.origin {
            HttpAccess::Authenticated(self.headers.clone())
        } else {
            HttpAccess::Denied
        }
    }
}

#[test]
fn authenticated_request_uses_invocation_policy() {
    for mode in [Mode::Inference, Mode::Extension] {
        check_authenticated_request("send", mode);
    }
}

#[test]
fn request_snapshots_buffer_before_yielding() {
    check_authenticated_request("sendBuffer", Mode::Inference);
}

fn check_authenticated_request(entrypoint: &str, mode: Mode) {
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/models", server.local_addr().unwrap());
    let context = Context::new().http(Box::new(Policy {
        origin: Url::parse(&url).unwrap().origin(),
        headers: HttpHeaders::new()
            .header("Authorization", "Bearer key")
            .unwrap(),
    }));
    let root = tempdir().unwrap();
    let script = r#"
        local http = require("@std/http")
        local task = require("@std/task")
        local payload = "a\0\xff"
        local req = { method = "POST", url = "$URL", headers = { Accept = "text/plain" }, body = payload }
        local function disabled()
            assert(not pcall(http.request, req))
        end
        disabled()
        local function check(res)
            assert(res.status == 201 and res.body == payload)
            assert(res:header("X-Test") == "ok" and res:header("absent") == nil)
            assert(req.headers.Authorization == nil)
        end
        return {
            disabled = disabled,
            send = function() check(http.request(req)) end,
            sendBuffer = function()
                req.body = buffer.fromstring(payload)
                local upload = task.spawn(http.request, req)
                buffer.fill(req.body, 0, 0)
                check(task.join(upload))
            end,
        }
    "#;
    fs::write(root.path().join("init.luau"), script.replace("$URL", &url)).unwrap();
    let runtime = Runtime::new();
    let module = Module::new(root.path(), mode).unwrap();
    let worker = thread::spawn(move || {
        let (mut stream, _) = server.accept().unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut reader = BufReader::new(&stream);
        let mut lines = Vec::new();
        for line in reader.by_ref().lines() {
            let line = line.unwrap();
            if line.is_empty() {
                break;
            }
            lines.push(line);
        }
        let mut body = [0; 3];
        reader.read_exact(&mut body).unwrap();
        assert_eq!(&body, b"a\0\xff");
        assert_eq!(lines[0], "POST /models HTTP/1.1");
        assert!(lines.iter().any(|line| line == "authorization: Bearer key"));
        assert!(lines.iter().any(|line| line == "accept: text/plain"));
        stream
            .write_all(b"HTTP/1.1 201 Created\r\nContent-Length: 3\r\nX-Test: ok\r\n\r\na\0\xff")
            .unwrap();
    });
    runtime.run(&module, context, entrypoint).unwrap();
    worker.join().unwrap();
    runtime.run(&module, Context::new(), "disabled").unwrap();
}

#[test]
fn denied_and_conflicting_requests_never_reach_the_server() {
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let other = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", server.local_addr().unwrap());
    let denied = format!("http://{}", other.local_addr().unwrap());
    let policy = Policy {
        origin: Url::parse(&url).unwrap().origin(),
        headers: HttpHeaders::new()
            .header("Authorization", "Bearer key")
            .unwrap(),
    };
    let root = tempdir().unwrap();
    let script = r#"
        local http = require("@std/http")
        local function reject(method, url, headers, reason)
            local req = { method = method, url = url, headers = headers }
            local ok, err = pcall(http.request, req)
            assert(not ok and string.find(tostring(err), reason, 1, true), tostring(err))
            assert(not string.find(tostring(err), "Bearer key", 1, true))
        end
        return { run = function()
            reject("GET", "$DENIED", {}, "denied")
            reject("GET", "$URL", { aUtHoRiZaTiOn = "override" }, "conflicting")
            reject("GET", "$URL", { Host = "example.com" }, "reserved")
            reject("GET", "$URL", { ["Content-Length"] = "1" }, "reserved")
            reject("GET", "http://user:password@example.com", {}, "invalid HTTP destination")
            reject("TRACE", "$URL", {}, "unsupported")
            reject("trace", "$URL", {}, "unsupported")
            reject("CONNECT", "$URL", {}, "unsupported")
        end }
    "#;
    fs::write(
        root.path().join("init.luau"),
        script.replace("$URL", &url).replace("$DENIED", &denied),
    )
    .unwrap();
    let runtime = Runtime::new();
    for mode in [Mode::Inference, Mode::Extension] {
        let module = Module::new(root.path(), mode).unwrap();
        runtime
            .run(
                &module,
                Context::new().http(Box::new(policy.clone())),
                "run",
            )
            .unwrap();
    }
    for listener in [server, other] {
        listener.set_nonblocking(true).unwrap();
        assert_eq!(
            listener.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
    }
}

struct Anonymous;

#[async_trait]
impl HttpPolicy for Anonymous {
    async fn access(&self, _: &Origin) -> HttpAccess {
        HttpAccess::Anonymous
    }
}

#[test]
fn one_runtime_runs_same_and_different_modules_concurrently() {
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", server.local_addr().unwrap());
    let root = tempdir().unwrap();
    let runtime = Runtime::new();
    let compile = |entrypoint: &str| {
        let dir = root.path().join(entrypoint);
        fs::create_dir(&dir).unwrap();
        let script = r#"
            local http = require("@std/http")
            local called = false
            return { $ENTRY = function()
                assert(not called)
                called = true
                local response = http.request({ method = "GET", url = "$URL/$ENTRY" })
                assert(response.status == 200)
            end }
        "#;
        fs::write(
            dir.join("init.luau"),
            script.replace("$ENTRY", entrypoint).replace("$URL", &url),
        )
        .unwrap();
        Module::new(dir, Mode::Inference).unwrap()
    };
    let remote = compile("generate");
    let local = compile("inference");
    let context = || Context::new().http(Box::new(Anonymous));

    thread::scope(|scope| {
        let a = scope.spawn(|| runtime.run(&remote, context(), "generate"));
        let b = scope.spawn(|| runtime.run(&remote, context(), "generate"));
        let c = scope.spawn(|| runtime.run(&local, context(), "inference"));

        respond_when_all_arrive(
            server,
            &[
                "GET /generate HTTP/1.1",
                "GET /generate HTTP/1.1",
                "GET /inference HTTP/1.1",
            ],
        );

        a.join().unwrap().unwrap();
        b.join().unwrap().unwrap();
        c.join().unwrap().unwrap();
    });
}

fn respond_when_all_arrive(server: TcpListener, expected: &[&str]) {
    server.set_nonblocking(true).unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut requests = Vec::new();
    let mut streams = Vec::new();
    while streams.len() < expected.len() {
        let stream = match server.accept() {
            Ok((stream, _)) => stream,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                assert!(
                    Instant::now() < deadline,
                    "invocations did not overlap: {requests:?}"
                );
                thread::sleep(Duration::from_millis(5));
                continue;
            }
            Err(e) => panic!("{e}"),
        };
        stream.set_nonblocking(false).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut lines = BufReader::new(&stream).lines();
        requests.push(lines.next().unwrap().unwrap());
        while !lines.next().unwrap().unwrap().is_empty() {}
        streams.push(stream);
    }
    requests.sort();
    assert_eq!(requests, expected);
    for mut stream in streams {
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
            .unwrap();
    }
}

#[test]
fn async_requests_overlap_and_redirects_are_returned_to_luau() {
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", server.local_addr().unwrap());
    let root = tempdir().unwrap();
    let script = include_str!("luau/http.luau");
    fs::write(root.path().join("init.luau"), script.replace("$URL", &url)).unwrap();
    let runtime = Runtime::new();
    let module = Module::new(root.path(), Mode::Inference).unwrap();
    let worker = thread::spawn(move || {
        // Neither request can complete until both have reached the server.
        let mut connections = [server.accept().unwrap().0, server.accept().unwrap().0];
        for stream in &mut connections {
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut lines = BufReader::new(&*stream).lines();
            let response = match lines.next().unwrap().unwrap().as_str() {
                "GET /one HTTP/1.1" => "404 Not Found",
                "GET /two HTTP/1.1" => "302 Found\r\nLocation: /next",
                line => panic!("unexpected request: {line}"),
            };
            for line in lines {
                let line = line.unwrap();
                if line.is_empty() {
                    break;
                }
                assert!(!line.to_lowercase().starts_with("authorization:"));
            }
            write!(
                stream,
                "HTTP/1.1 {response}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            )
            .unwrap();
        }
    });
    runtime
        .run(&module, Context::new().http(Box::new(Anonymous)), "run")
        .unwrap();
    worker.join().unwrap();
}

// The second policy lookup synchronizes with the first, so every cancellation
// is exercised with a real pending future and no network timing assumptions.
struct PendingPolicy {
    started: tokio::sync::Notify,
    stopped: std::sync::mpsc::Sender<&'static str>,
}

struct Lookup<'a>(&'a PendingPolicy);

impl Drop for Lookup<'_> {
    fn drop(&mut self) {
        let _ = self.0.stopped.send("lookup");
    }
}

impl Drop for PendingPolicy {
    fn drop(&mut self) {
        let _ = self.stopped.send("policy");
    }
}

#[async_trait]
impl HttpPolicy for PendingPolicy {
    async fn access(&self, origin: &Origin) -> HttpAccess {
        if origin.ascii_serialization() == "https://late.example" {
            let _ = self.stopped.send("late");
            return HttpAccess::Denied;
        }
        if origin.ascii_serialization() == "https://slow.example" {
            let _lookup = Lookup(self);
            self.started.notify_one();
            std::future::pending().await
        } else {
            self.started.notified().await;
            HttpAccess::Denied
        }
    }
}

#[test]
fn cancellation_releases_pending_work_and_invocation_state() {
    let root = tempdir().unwrap();
    fs::write(
        root.path().join("init.luau"),
        r#"
        local task = require("@std/task")
        local http = require("@std/http")
        local function start()
            local request = task.spawn(http.request, {method = "GET", url = "https://slow.example"})
            local waiter = task.spawn(task.join, request)
            local ok, err = pcall(http.request, {method = "GET", url = "https://sync.example"})
            assert(not ok and string.find(tostring(err), "denied", 1, true))
            return request, waiter
        end
        return {
            cancel = function()
                local request, waiter = start()
                task.cancel(request)
                local ok, err = pcall(task.join, waiter)
                assert(not ok and string.find(tostring(err), "cancelled", 1, true), tostring(err))
                assert(task.join(task.spawn(function() return 42 end)) == 42)
            end,
            finish = function() start() end,
            ready = function()
                local suspended = task.spawn(function() coroutine.yield() end)
                task.spawn(function()
                    pcall(task.join, suspended)
                    http.request({method = "GET", url = "https://late.example"})
                end)
                task.cancel(suspended)
            end,
            fail = function() start() error("root failed") end,
        }
    "#,
    )
    .unwrap();

    let runtime = Runtime::new();
    let module = Module::new(root.path(), Mode::Inference).unwrap();
    for entrypoint in ["ready", "cancel", "finish", "fail"] {
        let (stopped, receiver) = std::sync::mpsc::channel();
        let policy = PendingPolicy {
            started: tokio::sync::Notify::new(),
            stopped,
        };
        let result = runtime.run(&module, Context::new().http(Box::new(policy)), entrypoint);
        if entrypoint == "fail" {
            assert!(result.unwrap_err().to_string().contains("root failed"));
        } else {
            result.unwrap();
        }
        for expected in if entrypoint == "ready" {
            vec!["policy"]
        } else {
            vec!["lookup", "policy"]
        } {
            assert_eq!(
                receiver
                    .recv_timeout(Duration::from_secs(2))
                    .unwrap_or("timeout"),
                expected,
                "{entrypoint}"
            );
        }
    }
}
