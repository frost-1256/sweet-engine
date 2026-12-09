//! Minimal HTTP/1.1 server primitives supporting keep-alive, Content-Length,
//! chunked transfer decoding, JSON responses, and SSE streaming.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;

pub const MAX_HEADER_BYTES: usize = 32 * 1024;
pub const MAX_BODY_BYTES: usize = 4 * 1024 * 1024;

pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub keep_alive: bool,
    pub authorization: Option<String>,
    pub body: Vec<u8>,
}

pub enum ReadOutcome {
    Request(HttpRequest),
    Eof,
    Error(u16, &'static str),
}

pub fn read_request(reader: &mut BufReader<TcpStream>) -> ReadOutcome {
    let mut request_line = String::new();
    match read_bounded_line(reader, MAX_HEADER_BYTES, &mut request_line) {
        Ok(0) => return ReadOutcome::Eof,
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::InvalidData => {
            return ReadOutcome::Error(431, "request header too large");
        }
        Err(_) => return ReadOutcome::Eof,
    }

    let trimmed = request_line.trim_end_matches(['\r', '\n']);
    let mut parts = trimmed.split_whitespace();
    let Some(method) = parts.next() else {
        return ReadOutcome::Error(400, "malformed request line");
    };
    let Some(raw_target) = parts.next() else {
        return ReadOutcome::Error(400, "malformed request line");
    };
    let Some(version) = parts.next() else {
        return ReadOutcome::Error(400, "malformed request line");
    };
    let mut keep_alive = version.eq_ignore_ascii_case("HTTP/1.1");

    // Strip query string from path.
    let path = raw_target
        .split_once('?')
        .map_or(raw_target, |(p, _)| p)
        .to_string();

    let mut content_length: Option<usize> = None;
    let mut chunked = false;
    let mut authorization: Option<String> = None;
    let mut total_header_bytes = request_line.len();

    let mut line = String::new();
    loop {
        line.clear();
        let remaining = MAX_HEADER_BYTES.saturating_sub(total_header_bytes);
        if remaining == 0 {
            return ReadOutcome::Error(431, "request headers too large");
        }
        match read_bounded_line(reader, remaining, &mut line) {
            Ok(0) => return ReadOutcome::Eof,
            Ok(n) => total_header_bytes += n,
            Err(e) if e.kind() == io::ErrorKind::InvalidData => {
                return ReadOutcome::Error(431, "request headers too large");
            }
            Err(_) => return ReadOutcome::Eof,
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        let Some((name, val)) = trimmed.split_once(':') else {
            return ReadOutcome::Error(400, "malformed header");
        };
        let val = val.trim();
        if name.eq_ignore_ascii_case("content-length") {
            match val.parse::<usize>() {
                Ok(n) if n <= MAX_BODY_BYTES => content_length = Some(n),
                Ok(_) => return ReadOutcome::Error(413, "request body too large"),
                Err(_) => return ReadOutcome::Error(400, "invalid content-length"),
            }
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            if val.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            }
        } else if name.eq_ignore_ascii_case("connection") {
            let lower = val.to_ascii_lowercase();
            if lower.contains("close") {
                keep_alive = false;
            } else if lower.contains("keep-alive") {
                keep_alive = true;
            }
        } else if name.eq_ignore_ascii_case("authorization") {
            authorization = Some(val.to_string());
        }
    }

    let body = if chunked {
        match read_chunked_body(reader) {
            Ok(b) => b,
            Err((code, msg)) => return ReadOutcome::Error(code, msg),
        }
    } else if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        if reader.read_exact(&mut buf).is_err() {
            return ReadOutcome::Error(400, "incomplete request body");
        }
        buf
    } else {
        Vec::new()
    };

    ReadOutcome::Request(HttpRequest {
        method: method.to_string(),
        path,
        keep_alive,
        authorization,
        body,
    })
}

fn read_bounded_line(
    reader: &mut BufReader<TcpStream>,
    max_bytes: usize,
    out: &mut String,
) -> io::Result<usize> {
    let mut total = 0;
    let mut bytes = Vec::new();
    loop {
        let avail = reader.fill_buf()?;
        if avail.is_empty() {
            break;
        }
        if let Some(nl) = avail.iter().position(|&b| b == b'\n') {
            let take = nl + 1;
            if total + take > max_bytes {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "line too long"));
            }
            bytes.extend_from_slice(&avail[..take]);
            reader.consume(take);
            total += take;
            break;
        } else {
            let take = avail.len();
            if total + take > max_bytes {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "line too long"));
            }
            bytes.extend_from_slice(avail);
            reader.consume(take);
            total += take;
        }
    }
    if total == 0 {
        return Ok(0);
    }
    let s = String::from_utf8(bytes)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-utf8 header"))?;
    out.push_str(&s);
    Ok(total)
}

fn read_chunked_body(reader: &mut BufReader<TcpStream>) -> Result<Vec<u8>, (u16, &'static str)> {
    let mut body = Vec::new();
    let mut line = String::new();
    loop {
        line.clear();
        let n = read_bounded_line(reader, 1024, &mut line)
            .map_err(|_| (400u16, "invalid chunked encoding"))?;
        if n == 0 {
            return Err((400, "truncated chunked body"));
        }
        let size_str = line
            .trim_end_matches(['\r', '\n'])
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_len = usize::from_str_radix(size_str, 16)
            .map_err(|_| (400u16, "invalid chunk size"))?;
        if chunk_len == 0 {
            // Drain trailer lines up to the terminating CRLF.
            loop {
                line.clear();
                let m = read_bounded_line(reader, 1024, &mut line)
                    .map_err(|_| (400u16, "invalid chunk trailer"))?;
                if m == 0 || line.trim_end_matches(['\r', '\n']).is_empty() {
                    break;
                }
            }
            return Ok(body);
        }
        if body.len().saturating_add(chunk_len) > MAX_BODY_BYTES {
            return Err((413, "request body too large"));
        }
        let start = body.len();
        body.resize(start + chunk_len, 0);
        reader
            .read_exact(&mut body[start..])
            .map_err(|_| (400u16, "truncated chunk data"))?;
        let mut crlf = [0u8; 2];
        reader
            .read_exact(&mut crlf)
            .map_err(|_| (400u16, "missing chunk CRLF"))?;
    }
}

pub fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Error",
    }
}

pub fn write_json(
    stream: &mut TcpStream,
    status: u16,
    body: &[u8],
    keep_alive: bool,
) -> io::Result<()> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let head = format!(
        "HTTP/1.1 {} {}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Connection: {}\r\n\r\n",
        status,
        reason_phrase(status),
        body.len(),
        conn
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

pub fn write_error(
    stream: &mut TcpStream,
    status: u16,
    message: &str,
    keep_alive: bool,
) -> io::Result<()> {
    let payload = serde_json::json!({
        "error": {
            "code": status,
            "message": message,
            "type": reason_phrase(status).to_ascii_lowercase().replace(' ', "_"),
        }
    });
    let bytes = serde_json::to_vec(&payload).unwrap_or_default();
    write_json(stream, status, &bytes, keep_alive)
}

pub fn write_cors_preflight(stream: &mut TcpStream, keep_alive: bool) -> io::Result<()> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let head = format!(
        "HTTP/1.1 204 No Content\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Content-Length: 0\r\n\
         Connection: {}\r\n\r\n",
        conn
    );
    stream.write_all(head.as_bytes())?;
    stream.flush()
}

pub fn write_sse_headers(stream: &mut TcpStream) -> io::Result<()> {
    let head = "\
        HTTP/1.1 200 OK\r\n\
        Content-Type: text/event-stream; charset=utf-8\r\n\
        Cache-Control: no-cache\r\n\
        Access-Control-Allow-Origin: *\r\n\
        Connection: close\r\n\r\n";
    stream.write_all(head.as_bytes())?;
    stream.flush()
}

pub fn write_sse_data(stream: &mut TcpStream, payload: &[u8]) -> io::Result<()> {
    stream.write_all(b"data: ")?;
    stream.write_all(payload)?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}
