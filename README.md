# Lightforest Runtime

Lightforest's script runtime, written in Rust and C++.
This provides a small SDK for writing machine learning and media processing functions, 
along with the ability to make network calls.

ML functionality is powered by LibTorch and CUDA.
Scripts are written in Luau.

`lightforest-runtime` runs Luau programs in Rust with CPU and CUDA tensors.

## Why Luau?

[Luau](https://luau.org/) is a variant of Lua with additional sandboxing and type-checking
features.

Lightforest is designed with several properties in mind:
  * **Isolation:** Scripts, or even distinct invocations of the same script, should be isolated from others.
  * **Hot-Reloading:** Script reloads should be ~instantaneous.
  * **Embeddability:** Scripts are fast to run because a host process already owns the CUDA context and preloaded kernels.

The reason for these goals is to enable **liquid computing**: the ability to work with a coding agent to modify software in place.

Our torch/cuda interface is NOT designed to be **memory safe**.

## Embedding modules

Each module is a directory with an `init.luau` that returns a table of named
functions. Run the included example with `cargo run --example 01-hello-world`.

```luau
local http = require("@std/http")

local function generate()
    local request = {
        method = "GET",
        url = "https://api.example.com/models",
        headers = { Accept = "application/json" },
    }
    local pending = http.requestAsync(request)
    local response = pending:wait()
    print(response.status, response:header("content-type"), response.body)
end

return { generate = generate }
```

Registration evaluates the module once to discover sorted entrypoint names.
Every call re-reads the source and initializes a fresh VM before granting
invocation capabilities. Keep initialization cheap and deterministic. A change
to the set of entrypoint names requires registering the module again.

```rust
use async_trait::async_trait;
use lightforest_runtime::{
    Context, FilesystemContext, HttpAccess, HttpHeaders, HttpPolicy, Origin, Runtime,
};

struct Provider(HttpHeaders);

#[async_trait]
impl HttpPolicy for Provider {
    async fn access(&self, origin: &Origin) -> HttpAccess {
        match origin.ascii_serialization().as_str() {
            "https://api.example.com" => HttpAccess::Authenticated(self.0.clone()),
            _ => HttpAccess::Denied,
        }
    }
}

fn run(key: &str) -> anyhow::Result<()> {
    let mut runtime = Runtime::new();
    let (id, _) = runtime.add_module("./my_module")?;
    let headers = HttpHeaders::new().header("Authorization", &format!("Bearer {key}"))?;
    let filesystem = FilesystemContext::new().mount("models", "/opt/models")?;
    let context = Context::new()
        .filesystem(filesystem)
        .http(Box::new(Provider(headers)));
    runtime.module(id)?.run(context, "generate")
}
```

`Context::new()` grants no HTTP or data file access. Source imports such as
`require("./utils")` stay within the registered directory. SDK file reads use
absolute virtual paths such as `/models/model.safetensors` under explicit
read-only mounts. Source files are never mounted implicitly.

`http.request(request)` is shorthand for `http.requestAsync(request):wait()`.
The pending handle is single-use. Dropping it cancels unfinished work.
Request and response bodies are binary Luau strings. Responses are buffered,
and header lookup is case-insensitive. HTTP errors such as 404 and redirects
return responses. Policy and transport failures raise Luau errors.

The first HTTP-enabled call starts the runtime's shared Tokio executor and
reqwest pool. Each request checks the exact origin against the invocation's
policy. Anonymous access adds no host headers. Authenticated access injects
the provided headers and rejects conflicts. Grant credentials only to origins
whose endpoints can be trusted with them, since scripts can read responses
that echo credentials. Automatic redirects and proxy discovery are disabled.
The transport timeout is 30 seconds. URL credentials, TRACE, CONNECT and
script-supplied routing or framing headers such as Host and Content-Length
are rejected.

## Portable Distribution

`lfo-dist` produces a portable distribution of libtorch and other libraries needed to run
Lightforest locally.
