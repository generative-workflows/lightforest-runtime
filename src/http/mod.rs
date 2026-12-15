mod policy;

use std::sync::{Arc, mpsc};
use std::time::Duration;

use anyhow::{Context as _, Result, bail, ensure};
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use reqwest::{Method, Url, redirect};
use tokio::runtime::Handle;
use tokio::task::JoinHandle;

pub use policy::{HttpAccess, HttpHeaders, HttpPolicy, Origin};

pub struct Request {
    pub method: String,
    pub url: String,
    pub headers: Vec<(String, Vec<u8>)>,
    pub body: Option<Vec<u8>>,
}

pub struct Response {
    status: u16,
    headers: HeaderMap,
    body: Vec<u8>,
}

impl Response {
    pub fn status(&self) -> u16 {
        self.status
    }

    pub fn header(&self, name: &str) -> Option<&[u8]> {
        self.headers.get(name).map(HeaderValue::as_bytes)
    }

    pub fn body(&self) -> &[u8] {
        &self.body
    }
}

pub struct Pool(reqwest::Client);

impl Pool {
    pub fn new() -> Result<Self> {
        Ok(Self(
            reqwest::Client::builder()
                .redirect(redirect::Policy::none())
                .no_proxy()
                .timeout(Duration::from_secs(30))
                .build()?,
        ))
    }

    pub fn client(&self, executor: &Handle, policy: Box<dyn HttpPolicy>) -> Client {
        Client {
            executor: executor.clone(),
            transport: self.0.clone(),
            policy: policy.into(),
        }
    }
}

pub struct Client {
    executor: Handle,
    transport: reqwest::Client,
    policy: Arc<dyn HttpPolicy>,
}

impl Client {
    pub fn submit(&self, request: Request) -> Pending {
        let transport = self.transport.clone();
        let policy = self.policy.clone();
        let (send, result) = mpsc::channel();
        let task = self.executor.spawn(async move {
            let _ = send.send(dispatch(transport, policy.as_ref(), request).await);
        });
        Pending { task, result }
    }
}

pub struct Pending {
    task: JoinHandle<()>,
    result: mpsc::Receiver<Result<Response>>,
}

impl Pending {
    pub fn wait(self) -> Result<Response> {
        self.result.recv().context("HTTP request cancelled")?
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn dispatch(
    transport: reqwest::Client,
    policy: &dyn HttpPolicy,
    request: Request,
) -> Result<Response> {
    let url = Url::parse(&request.url)?;
    ensure!(
        matches!(url.scheme(), "http" | "https")
            && url.username().is_empty()
            && url.password().is_none(),
        "invalid HTTP destination"
    );
    let method = Method::from_bytes(request.method.as_bytes())?;
    // TRACE can reflect injected credentials. CONNECT establishes a tunnel.
    ensure!(
        !method.as_str().eq_ignore_ascii_case("TRACE")
            && !method.as_str().eq_ignore_ascii_case("CONNECT"),
        "unsupported HTTP method"
    );
    let mut headers = HeaderMap::new();
    for (name, value) in request.headers {
        let name = HeaderName::from_bytes(name.as_bytes())?;
        // The transport controls routing and message framing.
        ensure!(
            !matches!(
                name.as_str(),
                "host"
                    | "connection"
                    | "transfer-encoding"
                    | "content-length"
                    | "upgrade"
                    | "proxy-authorization"
                    | "proxy-connection"
                    | "te"
                    | "trailer"
            ),
            "reserved HTTP header"
        );
        ensure!(
            headers
                .try_insert(name, HeaderValue::from_bytes(&value)?)?
                .is_none(),
            "duplicate HTTP header"
        );
    }
    match policy.access(&url.origin()).await {
        HttpAccess::Denied => bail!("HTTP access denied"),
        HttpAccess::Anonymous => {}
        HttpAccess::Authenticated(credentials) => policy::inject(&credentials, &mut headers)?,
    }
    let mut builder = transport.request(method, url).headers(headers);
    if let Some(body) = request.body {
        builder = builder.body(body);
    }
    let mut response = builder.send().await?;
    let status = response.status().as_u16();
    let headers = std::mem::take(response.headers_mut());
    let body = response.bytes().await?.to_vec();
    Ok(Response {
        status,
        headers,
        body,
    })
}
