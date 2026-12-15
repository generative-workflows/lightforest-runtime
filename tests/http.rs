use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::Duration;

use async_trait::async_trait;
use lightforest_runtime::{Context, HttpAccess, HttpHeaders, HttpPolicy, Origin, Runtime};
use tempfile::tempdir;
use url::Url;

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
        local req = { method = "POST", url = "$URL", headers = { Accept = "text/plain" }, body = "a\0b" }
        local function disabled()
            assert(not pcall(http.request, req))
        end
        disabled()
        return { disabled = disabled, send = function()
            local res = http.request(req)
            assert(res.status == 201 and res.body == "a\0b")
            assert(res:header("X-Test") == "ok" and res:header("absent") == nil)
            assert(req.headers.Authorization == nil)
        end }
    "#;
    fs::write(root.path().join("init.luau"), script.replace("$URL", &url)).unwrap();
    let mut runtime = Runtime::new();
    let (id, _) = runtime.add_module(root.path()).unwrap();
    let module = runtime.module(id).unwrap();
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
        assert_eq!(&body, b"a\0b");
        assert_eq!(lines[0], "POST /models HTTP/1.1");
        assert!(lines.iter().any(|line| line == "authorization: Bearer key"));
        assert!(lines.iter().any(|line| line == "accept: text/plain"));
        stream
            .write_all(b"HTTP/1.1 201 Created\r\nContent-Length: 3\r\nX-Test: ok\r\n\r\na\0b")
            .unwrap();
    });
    module.run(context, "send").unwrap();
    worker.join().unwrap();
    module.run(Context::new(), "disabled").unwrap();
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
            local pending = http.requestAsync({ method = method, url = url, headers = headers })
            local ok, err = pcall(function() return pending:wait() end)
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
    let mut runtime = Runtime::new();
    let (id, _) = runtime.add_module(root.path()).unwrap();
    runtime
        .module(id)
        .unwrap()
        .run(Context::new().http(Box::new(policy)), "run")
        .unwrap();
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
fn async_requests_overlap_and_redirects_are_returned_to_luau() {
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", server.local_addr().unwrap());
    let root = tempdir().unwrap();
    let script = include_str!("luau/http.luau");
    fs::write(root.path().join("init.luau"), script.replace("$URL", &url)).unwrap();
    let mut runtime = Runtime::new();
    let (id, _) = runtime.add_module(root.path()).unwrap();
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
        .module(id)
        .unwrap()
        .run(Context::new().http(Box::new(Anonymous)), "run")
        .unwrap();
    worker.join().unwrap();
}
