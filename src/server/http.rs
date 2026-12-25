//! Pure `std::net` + `httparse` HTTP/1.1 framing, limits, and security checks.
//!
//! Enforces strict header/body caps, total request deadlines (Slowloris protection),
//! bounded concurrency (`503 Service Unavailable`), `Host` DNS-rebinding checks,
//! `Origin` CSRF checks, constant-time Bearer auth, and privacy-safe access logging.

use std::io::{ErrorKind, Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use serde_json::json;

use super::{ServerConfig, ServerState, handle_systemone};

/// Maximum bytes accepted for the HTTP request line + all headers.
pub const MAX_HEADER_BYTES: usize = 16 * 1024;
/// Maximum number of HTTP headers accepted per request.
pub const MAX_HEADERS: usize = 64;
/// Short write timeout used when rejecting excess connections with `503`.
const BUSY_WRITE_TIMEOUT: Duration = Duration::from_millis(250);

/// Bounded atomic concurrency counter with RAII permit release.
#[derive(Debug)]
pub struct ConcurrencyLimiter {
    active: AtomicUsize,
    max: usize,
}

pub struct ConcurrencyPermit {
    limiter: Arc<ConcurrencyLimiter>,
}

impl ConcurrencyLimiter {
    pub fn new(max: usize) -> Arc<Self> {
        Arc::new(Self {
            active: AtomicUsize::new(0),
            max: max.max(1),
        })
    }

    pub fn try_acquire(self: &Arc<Self>) -> Option<ConcurrencyPermit> {
        let mut current = self.active.load(Ordering::Acquire);
        loop {
            if current >= self.max {
                return None;
            }
            match self.active.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(ConcurrencyPermit {
                        limiter: Arc::clone(self),
                    });
                }
                Err(actual) => current = actual,
            }
        }
    }
}

impl Drop for ConcurrencyPermit {
    fn drop(&mut self) {
        self.limiter.active.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Drains any already-buffered unread peer bytes without blocking, then sends TCP FIN so the
/// kernel does not emit a TCP RST that could discard early error responses (`413`, `431`, `503`).
fn drain_and_half_close(stream: &mut TcpStream) {
    if stream.set_nonblocking(true).is_ok() {
        let mut drain = [0u8; 4096];
        for _ in 0..8 {
            match stream.read(&mut drain) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
        }
        let _ = stream.set_nonblocking(false);
    }
    let _ = stream.shutdown(std::net::Shutdown::Write);
}

/// Immediately rejects an excess connection with `503 Service Unavailable` without spawning.
pub fn reject_busy(mut stream: TcpStream) {
    let _ = stream.set_write_timeout(Some(BUSY_WRITE_TIMEOUT));
    let _ = stream.set_nodelay(true);
    let resp = Response::json(503, json!({"error": "server busy; retry shortly"}))
        .with_header("Retry-After", "1");
    let _ = write_response(&mut stream, &resp, false);
    drain_and_half_close(&mut stream);
    log_access("CONN", "<busy>", 503, 0.0, None, Some("concurrency_cap"));
}

/// Handles one accepted HTTP/1.1 connection end to end.
pub(crate) fn handle_connection(mut stream: TcpStream, state: &ServerState) {
    let started = Instant::now();
    let _ = stream.set_nodelay(true);
    let local_addr = stream.local_addr().unwrap_or(state.local_addr);
    let deadline = started + state.config.timeout;

    match read_and_dispatch(&mut stream, local_addr, deadline, state) {
        DispatchOutcome::EmptyClose => {}
        DispatchOutcome::Responded {
            method,
            route,
            response,
            head_only,
            questions,
            reason,
        } => {
            let status = response.status;
            let _ = stream.set_write_timeout(Some(state.config.timeout));
            let _ = write_response(&mut stream, &response, head_only);
            drain_and_half_close(&mut stream);
            let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
            log_access(&method, route, status, elapsed_ms, questions, reason);
        }
    }
}

enum DispatchOutcome {
    EmptyClose,
    Responded {
        method: String,
        route: &'static str,
        response: Response,
        head_only: bool,
        questions: Option<usize>,
        reason: Option<&'static str>,
    },
}

fn respond(
    method: &str,
    route: &'static str,
    response: Response,
    head_only: bool,
    questions: Option<usize>,
    reason: Option<&'static str>,
) -> DispatchOutcome {
    DispatchOutcome::Responded {
        method: sanitize_method(method),
        route,
        response,
        head_only,
        questions,
        reason,
    }
}

fn sanitize_method(method: &str) -> String {
    if !method.is_empty() && method.len() <= 16 && method.bytes().all(|b| b.is_ascii_uppercase()) {
        method.to_string()
    } else {
        "BAD".to_string()
    }
}

fn remaining_until(deadline: Instant) -> Option<Duration> {
    let now = Instant::now();
    if now >= deadline {
        None
    } else {
        Some(deadline - now)
    }
}

fn read_and_dispatch(
    stream: &mut TcpStream,
    local_addr: SocketAddr,
    deadline: Instant,
    state: &ServerState,
) -> DispatchOutcome {
    let mut buf = Vec::with_capacity(2048);
    let mut chunk = [0u8; 4096];

    let header_len = loop {
        let Some(rem) = remaining_until(deadline) else {
            return respond(
                "REQ",
                "<timeout>",
                Response::json(408, json!({"error": "request timeout"})),
                false,
                None,
                Some("header_timeout"),
            );
        };
        let _ = stream.set_read_timeout(Some(rem));
        let max_more = MAX_HEADER_BYTES.saturating_sub(buf.len()).min(chunk.len());
        if max_more == 0 {
            return respond(
                "REQ",
                "<headers>",
                Response::json(431, json!({"error": "request headers too large"})),
                false,
                None,
                Some("headers_too_large"),
            );
        }
        match stream.read(&mut chunk[..max_more]) {
            Ok(0) => {
                if buf.is_empty() {
                    return DispatchOutcome::EmptyClose;
                }
                return respond(
                    "REQ",
                    "<eof>",
                    Response::json(400, json!({"error": "incomplete HTTP request"})),
                    false,
                    None,
                    Some("truncated_headers"),
                );
            }
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                let mut headers_storage = [httparse::EMPTY_HEADER; MAX_HEADERS];
                let mut req = httparse::Request::new(&mut headers_storage);
                match req.parse(&buf) {
                    Ok(httparse::Status::Complete(len)) => break len,
                    Ok(httparse::Status::Partial) => {
                        if buf.len() >= MAX_HEADER_BYTES {
                            return respond(
                                "REQ",
                                "<headers>",
                                Response::json(431, json!({"error": "request headers too large"})),
                                false,
                                None,
                                Some("headers_too_large"),
                            );
                        }
                    }
                    Err(httparse::Error::TooManyHeaders) => {
                        return respond(
                            "REQ",
                            "<headers>",
                            Response::json(431, json!({"error": "too many request headers"})),
                            false,
                            None,
                            Some("too_many_headers"),
                        );
                    }
                    Err(_) => {
                        return respond(
                            "REQ",
                            "<parse>",
                            Response::json(400, json!({"error": "malformed HTTP request"})),
                            false,
                            None,
                            Some("malformed_http"),
                        );
                    }
                }
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {
                return respond(
                    "REQ",
                    "<timeout>",
                    Response::json(408, json!({"error": "request timeout"})),
                    false,
                    None,
                    Some("header_timeout"),
                );
            }
            Err(_) => return DispatchOutcome::EmptyClose,
        }
    };

    // Parse completed header section.
    let mut headers_storage = [httparse::EMPTY_HEADER; MAX_HEADERS];
    let mut req = httparse::Request::new(&mut headers_storage);
    let parsed = match req.parse(&buf[..header_len]) {
        Ok(httparse::Status::Complete(_)) => req,
        _ => {
            return respond(
                "REQ",
                "<parse>",
                Response::json(400, json!({"error": "malformed HTTP request"})),
                false,
                None,
                Some("malformed_http"),
            );
        }
    };

    let method = parsed.method.unwrap_or_default().to_string();
    let raw_path = parsed.path.unwrap_or_default().to_string();
    if parsed.version.is_some_and(|v| v > 1) {
        return respond(
            &method,
            "<version>",
            Response::json(505, json!({"error": "HTTP version not supported"})),
            false,
            None,
            Some("http_version"),
        );
    }

    // Extract single-occurrence security & framing headers.
    let mut host: Option<String> = None;
    let mut origin: Option<String> = None;
    let mut content_length: Option<String> = None;
    let mut content_type: Option<String> = None;
    let mut authorization: Option<String> = None;
    let mut expect_100 = false;
    let mut has_transfer_encoding = false;

    for h in parsed.headers.iter() {
        let Ok(val) = std::str::from_utf8(h.value) else {
            return respond(
                &method,
                "<headers>",
                Response::json(400, json!({"error": "invalid header encoding"})),
                false,
                None,
                Some("bad_header_utf8"),
            );
        };
        if val.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
            return respond(
                &method,
                "<headers>",
                Response::json(400, json!({"error": "invalid control byte in header"})),
                false,
                None,
                Some("bad_header_ctl"),
            );
        }
        let val = val.trim();
        if h.name.eq_ignore_ascii_case("host") {
            if host.is_some() {
                return respond(
                    &method,
                    "<host>",
                    Response::json(400, json!({"error": "duplicate Host header"})),
                    false,
                    None,
                    Some("duplicate_host"),
                );
            }
            host = Some(val.to_string());
        } else if h.name.eq_ignore_ascii_case("origin") {
            if origin.is_some() {
                return respond(
                    &method,
                    "<origin>",
                    Response::json(403, json!({"error": "duplicate Origin header"})),
                    false,
                    None,
                    Some("duplicate_origin"),
                );
            }
            origin = Some(val.to_string());
        } else if h.name.eq_ignore_ascii_case("content-length") {
            if content_length.is_some() {
                return respond(
                    &method,
                    "<framing>",
                    Response::json(400, json!({"error": "duplicate Content-Length header"})),
                    false,
                    None,
                    Some("duplicate_cl"),
                );
            }
            content_length = Some(val.to_string());
        } else if h.name.eq_ignore_ascii_case("content-type") {
            if content_type.is_some() {
                return respond(
                    &method,
                    "<framing>",
                    Response::json(400, json!({"error": "duplicate Content-Type header"})),
                    false,
                    None,
                    Some("duplicate_ct"),
                );
            }
            content_type = Some(val.to_string());
        } else if h.name.eq_ignore_ascii_case("authorization") {
            if authorization.is_some() {
                return respond(
                    &method,
                    "<auth>",
                    Response::json(400, json!({"error": "duplicate Authorization header"})),
                    false,
                    None,
                    Some("duplicate_auth"),
                );
            }
            authorization = Some(val.to_string());
        } else if h.name.eq_ignore_ascii_case("transfer-encoding") {
            has_transfer_encoding = true;
        } else if h.name.eq_ignore_ascii_case("expect") && val.eq_ignore_ascii_case("100-continue")
        {
            expect_100 = true;
        }
    }

    // Reject HTTP/1.1 smuggling combinations immediately.
    if has_transfer_encoding {
        let code = if content_length.is_some() { 400 } else { 501 };
        let msg = if content_length.is_some() {
            "conflicting Transfer-Encoding and Content-Length headers"
        } else {
            "Transfer-Encoding is not supported; send Content-Length"
        };
        return respond(
            &method,
            "<framing>",
            Response::json(code, json!({"error": msg})),
            false,
            None,
            Some("transfer_encoding"),
        );
    }

    // Validate Host header on every request to prevent DNS rebinding.
    let Some(host_val) = host.filter(|h| !h.is_empty()) else {
        return respond(
            &method,
            "<host>",
            Response::json(400, json!({"error": "missing Host header"})),
            false,
            None,
            Some("missing_host"),
        );
    };
    if !is_valid_host_syntax(&host_val) {
        return respond(
            &method,
            "<host>",
            Response::json(400, json!({"error": "malformed Host header"})),
            false,
            None,
            Some("malformed_host"),
        );
    }
    if !is_allowed_host(&host_val, local_addr, &state.config) {
        return respond(
            &method,
            "<host>",
            Response::json(403, json!({"error": "Host header not allowed"})),
            false,
            None,
            Some("disallowed_host"),
        );
    }

    // Parse Content-Length if present and enforce body limit BEFORE reading or routing.
    let declared_len: Option<usize> = match content_length {
        Some(raw) => {
            if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
                return respond(
                    &method,
                    "<framing>",
                    Response::json(400, json!({"error": "invalid Content-Length header"})),
                    false,
                    None,
                    Some("invalid_cl"),
                );
            }
            match raw.parse::<usize>() {
                Ok(n) if n <= state.config.max_body_bytes => Some(n),
                _ => {
                    return respond(
                        &method,
                        "<body_limit>",
                        Response::json(
                            413,
                            json!({
                                "error": format!(
                                    "request body exceeds limit of {} bytes",
                                    state.config.max_body_bytes
                                )
                            }),
                        ),
                        false,
                        None,
                        Some("body_too_large"),
                    );
                }
            }
        }
        None => None,
    };

    // Route matching (strip optional query string safely).
    let path_only = raw_path.split('?').next().unwrap_or_default();
    let head_only = method == "HEAD";
    match path_only {
        "/" => {
            if method != "GET" && method != "HEAD" {
                return respond(
                    &method,
                    "/",
                    Response::json(405, json!({"error": "method not allowed"}))
                        .with_header("Allow", "GET, HEAD"),
                    false,
                    None,
                    Some("method_not_allowed"),
                );
            }
            let resp = Response::html(200, state.index_html.clone())
                .with_header("Content-Security-Policy", &state.index_csp);
            respond(&method, "/", resp, head_only, None, None)
        }
        "/healthz" => {
            if method != "GET" && method != "HEAD" {
                return respond(
                    &method,
                    "/healthz",
                    Response::json(405, json!({"error": "method not allowed"}))
                        .with_header("Allow", "GET, HEAD"),
                    false,
                    None,
                    Some("method_not_allowed"),
                );
            }
            let resp = Response::json(
                200,
                json!({
                    "status": "ok",
                    "model": state.config.model_id,
                }),
            );
            respond(&method, "/healthz", resp, head_only, None, None)
        }
        "/v1/systemone" => {
            if method != "POST" {
                return respond(
                    &method,
                    "/v1/systemone",
                    Response::json(405, json!({"error": "method not allowed"}))
                        .with_header("Allow", "POST"),
                    false,
                    None,
                    Some("method_not_allowed"),
                );
            }

            // CSRF check: if Origin is sent by a browser, require exact same-origin match.
            if let Some(ref origin_val) = origin
                && !is_allowed_origin(origin_val, local_addr, &state.config)
            {
                return respond(
                    &method,
                    "/v1/systemone",
                    Response::json(403, json!({"error": "cross-origin request refused"})),
                    false,
                    None,
                    Some("disallowed_origin"),
                );
            }

            // Bearer API key check (constant-time HMAC verification).
            if let Some(ref api_key) = state.config.api_key {
                let authorized = authorization
                    .as_deref()
                    .and_then(|v| v.strip_prefix("Bearer "))
                    .is_some_and(|token| !token.is_empty() && api_key.verify(token));
                if !authorized {
                    return respond(
                        &method,
                        "/v1/systemone",
                        Response::json(401, json!({"error": "unauthorized"}))
                            .with_header("WWW-Authenticate", "Bearer"),
                        false,
                        None,
                        Some("unauthorized"),
                    );
                }
            }

            // Require application/json Content-Type (also blocks browser simple-POST CSRF).
            let is_json_ct = content_type
                .as_deref()
                .and_then(|ct| ct.split(';').next())
                .is_some_and(|mime| mime.trim().eq_ignore_ascii_case("application/json"));
            if !is_json_ct {
                return respond(
                    &method,
                    "/v1/systemone",
                    Response::json(
                        415,
                        json!({"error": "Content-Type must be application/json"}),
                    ),
                    false,
                    None,
                    Some("unsupported_media_type"),
                );
            }

            let Some(body_len) = declared_len else {
                return respond(
                    &method,
                    "/v1/systemone",
                    Response::json(411, json!({"error": "Content-Length header is required"})),
                    false,
                    None,
                    Some("length_required"),
                );
            };

            // Honor Expect: 100-continue only after all security, auth, and size checks pass.
            if expect_100 {
                let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                if stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").is_err() {
                    return DispatchOutcome::EmptyClose;
                }
            }

            // Read exact `body_len` bytes before `deadline` (protects against Slowloris drip).
            let body = match read_exact_body(stream, &buf[header_len..], body_len, deadline) {
                Ok(b) => b,
                Err(BodyReadError::Timeout) => {
                    return respond(
                        &method,
                        "/v1/systemone",
                        Response::json(408, json!({"error": "request body timeout"})),
                        false,
                        None,
                        Some("body_timeout"),
                    );
                }
                Err(BodyReadError::Truncated) => {
                    return respond(
                        &method,
                        "/v1/systemone",
                        Response::json(400, json!({"error": "incomplete request body"})),
                        false,
                        None,
                        Some("truncated_body"),
                    );
                }
                Err(BodyReadError::Io) => return DispatchOutcome::EmptyClose,
            };

            let (resp, q_count, reason) = handle_systemone(&body, state);
            respond(&method, "/v1/systemone", resp, false, q_count, reason)
        }
        _ => respond(
            &method,
            "<not_found>",
            Response::json(404, json!({"error": "not found"})),
            head_only,
            None,
            Some("not_found"),
        ),
    }
}

enum BodyReadError {
    Timeout,
    Truncated,
    Io,
}

fn read_exact_body(
    stream: &mut TcpStream,
    already: &[u8],
    body_len: usize,
    deadline: Instant,
) -> Result<Vec<u8>, BodyReadError> {
    if already.len() >= body_len {
        return Ok(already[..body_len].to_vec());
    }
    // Cap initial capacity so a stalled client claiming a large Content-Length cannot force a
    // full-size upfront allocation.
    let mut body = Vec::with_capacity(body_len.min(64 * 1024));
    body.extend_from_slice(already);
    let mut tmp = [0u8; 8192];

    while body.len() < body_len {
        let rem = remaining_until(deadline).ok_or(BodyReadError::Timeout)?;
        let _ = stream.set_read_timeout(Some(rem));
        let want = (body_len - body.len()).min(tmp.len());
        match stream.read(&mut tmp[..want]) {
            Ok(0) => return Err(BodyReadError::Truncated),
            Ok(n) => body.extend_from_slice(&tmp[..n]),
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {
                return Err(BodyReadError::Timeout);
            }
            Err(_) => return Err(BodyReadError::Io),
        }
    }
    Ok(body)
}

fn is_valid_host_syntax(host: &str) -> bool {
    !host.is_empty()
        && host.len() <= 255
        && !host.bytes().any(|b| {
            b.is_ascii_whitespace()
                || b.is_ascii_control()
                || matches!(b, b'/' | b'\\' | b'@' | b'?' | b'#')
        })
}

fn format_ip_host(ip: IpAddr, port: u16, include_port: bool) -> String {
    match (ip, include_port) {
        (IpAddr::V4(v4), true) => format!("{v4}:{port}"),
        (IpAddr::V4(v4), false) => v4.to_string(),
        (IpAddr::V6(v6), true) => format!("[{v6}]:{port}"),
        (IpAddr::V6(v6), false) => format!("[{v6}]"),
    }
}

/// Returns whether `host` matches this server's bound/socket address, loopback aliases (when
/// bound to loopback or unspecified), or an explicitly configured `--allow-host`.
pub fn is_allowed_host(host: &str, local_addr: SocketAddr, config: &ServerConfig) -> bool {
    if !is_valid_host_syntax(host) {
        return false;
    }
    let h = host.to_ascii_lowercase();
    let port = local_addr.port();

    let matches_addr = |ip: IpAddr| -> bool {
        if h == format_ip_host(ip, port, true) {
            return true;
        }
        if port == 80 && h == format_ip_host(ip, port, false) {
            return true;
        }
        if let IpAddr::V6(v6) = ip
            && let Some(v4) = v6.to_ipv4_mapped()
            && (h == format!("{v4}:{port}") || (port == 80 && h == v4.to_string()))
        {
            return true;
        }
        false
    };

    if matches_addr(local_addr.ip()) {
        return true;
    }
    if !config.bind.ip().is_unspecified() && matches_addr(config.bind.ip()) {
        return true;
    }
    if config.bind.ip().is_loopback() || config.bind.ip().is_unspecified() {
        for name in ["127.0.0.1", "localhost", "[::1]"] {
            if h == format!("{name}:{port}") || (port == 80 && h == name) {
                return true;
            }
        }
    }
    matches_extra_allow_host(&h, port, &config.allow_hosts)
}

fn matches_extra_allow_host(host_lower: &str, port: u16, allow_hosts: &[String]) -> bool {
    for allowed in allow_hosts {
        let a = allowed.trim().to_ascii_lowercase();
        if a.is_empty() {
            continue;
        }
        if host_lower == a {
            return true;
        }
        // If `--allow-host` gave a bare hostname without a port, allow `<host>:<port>` too.
        let has_port = if a.starts_with('[') {
            a.contains("]:")
        } else {
            a.contains(':')
        };
        if !has_port && host_lower == format!("{a}:{port}") {
            return true;
        }
    }
    false
}

/// Validates the browser `Origin` header against this server's own origin (blocks CSRF).
pub fn is_allowed_origin(origin: &str, local_addr: SocketAddr, config: &ServerConfig) -> bool {
    let origin = origin.trim();
    if origin.is_empty() || origin.eq_ignore_ascii_case("null") {
        return false;
    }
    if let Some(rest) = origin.strip_prefix("http://") {
        return is_allowed_host(rest, local_addr, config);
    }
    if let Some(rest) = origin.strip_prefix("https://") {
        // HTTPS origin is allowed only for explicit reverse-proxy `--allow-host` names.
        if !is_valid_host_syntax(rest) {
            return false;
        }
        return matches_extra_allow_host(
            &rest.to_ascii_lowercase(),
            local_addr.port(),
            &config.allow_hosts,
        );
    }
    false
}

/// An HTTP/1.1 response ready to serialize over a [`TcpStream`].
#[derive(Debug, Clone)]
pub struct Response {
    pub status: u16,
    content_type: &'static str,
    body: Vec<u8>,
    extra_headers: Vec<(&'static str, String)>,
}

impl Response {
    pub fn json(status: u16, value: serde_json::Value) -> Self {
        Self {
            status,
            content_type: "application/json",
            body: serde_json::to_vec(&value).unwrap_or_else(|_| b"{}".to_vec()),
            extra_headers: Vec::new(),
        }
    }

    pub fn html(status: u16, html: String) -> Self {
        Self {
            status,
            content_type: "text/html; charset=utf-8",
            body: html.into_bytes(),
            extra_headers: Vec::new(),
        }
    }

    pub fn with_header(mut self, name: &'static str, value: impl Into<String>) -> Self {
        self.extra_headers.push((name, value.into()));
        self
    }
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        _ => "Error",
    }
}

fn write_response(stream: &mut TcpStream, resp: &Response, head_only: bool) -> std::io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {} {}\r\n\
         Content-Type: {}\r\n\
         Content-Length: {}\r\n\
         X-Content-Type-Options: nosniff\r\n\
         X-Frame-Options: DENY\r\n\
         Referrer-Policy: no-referrer\r\n\
         Cache-Control: no-store\r\n\
         Connection: close\r\n",
        resp.status,
        reason_phrase(resp.status),
        resp.content_type,
        resp.body.len(),
    );
    for (k, v) in &resp.extra_headers {
        head.push_str(k);
        head.push_str(": ");
        head.push_str(v);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    stream.write_all(head.as_bytes())?;
    if !head_only && !resp.body.is_empty() {
        stream.write_all(&resp.body)?;
    }
    stream.flush()
}

/// Privacy-safe request log line: records ONLY method, matched route label, status, latency,
/// question count, and static reason codes — NEVER input text, bodies, or Authorization headers.
fn log_access(
    method: &str,
    route: &'static str,
    status: u16,
    latency_ms: f64,
    questions: Option<usize>,
    reason: Option<&'static str>,
) {
    let mut line = format!("[serve] {method} {route} {status} {latency_ms:.1}ms");
    if let Some(q) = questions {
        line.push_str(&format!(" questions={q}"));
    }
    if let Some(r) = reason {
        line.push_str(&format!(" reason={r}"));
    }
    eprintln!("{line}");
}
