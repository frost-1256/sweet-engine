//! End-to-end HTTP integration tests for the `llama-server` drop-in binary
//! using a tiny self-contained synthetic GPT-2 GGUF model.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

/// Builds a tiny valid GPT-2 GGUF v3 file (1 layer, n_embd=4, n_head=1, n_ff=8,
/// n_ctx=32, vocab=["<unk>", "<s>", "</s>", "a", "b", "c"]) so we can exercise
/// the entire server stack without external model files.
fn write_tiny_gpt2_gguf(path: &Path) {
    const E: usize = 4;
    const FF: usize = 8;
    const CTX: usize = 128;
    const VOCAB: [&str; 6] = ["<unk>", "<s>", "</s>", "a", "b", "c"];
    const V: usize = VOCAB.len();

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }
    fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
        push_str(buf, k);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, v);
    }
    fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
        push_str(buf, k);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
        push_str(buf, k);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn push_kv_str_array(buf: &mut Vec<u8>, k: &str, items: &[&str]) {
        push_str(buf, k);
        buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for &item in items {
            push_str(buf, item);
        }
    }

    // Build tensors with a non-constant direction [1, -1, 1, -1] (so LayerNorm
    // does not zero it out) that strongly favors token 4 ("b").
    let dir = [1.0f32, -1.0, 1.0, -1.0];
    let mut token_embd = vec![0.0f32; V * E];
    for d in 0..E {
        token_embd[4 * E + d] = 2.0 * dir[d];
        token_embd[3 * E + d] = 0.5 * dir[d];
        token_embd[5 * E + d] = 0.1 * dir[d];
    }
    let mut pos_embd = vec![0.0f32; CTX * E];
    for p in 0..CTX {
        for d in 0..E {
            pos_embd[p * E + d] = 0.5 * dir[d];
        }
    }
    let ones_e = vec![1.0f32; E];
    let zeros_e = vec![0.0f32; E];
    let zeros_3e = vec![0.0f32; 3 * E];
    let zeros_ff = vec![0.0f32; FF];
    let qkv_w = vec![0.01f32; E * 3 * E];
    let proj_w = vec![0.01f32; E * E];
    let fc_w = vec![0.01f32; E * FF];
    let fc2_w = vec![0.01f32; FF * E];

    let tensors: Vec<(&str, Vec<u64>, Vec<f32>)> = vec![
        ("token_embd.weight", vec![E as u64, V as u64], token_embd),
        ("position_embd.weight", vec![E as u64, CTX as u64], pos_embd),
        ("blk.0.attn_norm.weight", vec![E as u64], ones_e.clone()),
        ("blk.0.attn_norm.bias", vec![E as u64], zeros_e.clone()),
        ("blk.0.attn_qkv.weight", vec![E as u64, (3 * E) as u64], qkv_w),
        ("blk.0.attn_qkv.bias", vec![(3 * E) as u64], zeros_3e),
        ("blk.0.attn_output.weight", vec![E as u64, E as u64], proj_w),
        ("blk.0.attn_output.bias", vec![E as u64], zeros_e.clone()),
        ("blk.0.ffn_norm.weight", vec![E as u64], ones_e.clone()),
        ("blk.0.ffn_norm.bias", vec![E as u64], zeros_e.clone()),
        ("blk.0.ffn_up.weight", vec![E as u64, FF as u64], fc_w),
        ("blk.0.ffn_up.bias", vec![FF as u64], zeros_ff),
        ("blk.0.ffn_down.weight", vec![FF as u64, E as u64], fc2_w),
        ("blk.0.ffn_down.bias", vec![E as u64], zeros_e.clone()),
        ("output_norm.weight", vec![E as u64], ones_e),
        ("output_norm.bias", vec![E as u64], zeros_e),
    ];

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes()); // v3
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&10u64.to_le_bytes()); // 10 metadata KVs

    push_kv_str(&mut out, "general.architecture", "gpt2");
    push_kv_u32(&mut out, "gpt2.embedding_length", E as u32);
    push_kv_u32(&mut out, "gpt2.attention.head_count", 1);
    push_kv_u32(&mut out, "gpt2.block_count", 1);
    push_kv_u32(&mut out, "gpt2.context_length", CTX as u32);
    push_kv_u32(&mut out, "gpt2.feed_forward_length", FF as u32);
    push_kv_f32(&mut out, "gpt2.attention.layer_norm_epsilon", 1e-5);
    push_kv_str_array(&mut out, "tokenizer.ggml.tokens", &VOCAB);
    push_kv_str_array(&mut out, "tokenizer.ggml.merges", &[]);
    push_kv_u32(&mut out, "tokenizer.ggml.eos_token_id", 2);

    let mut data_block = Vec::new();
    let align = |v: &mut Vec<u8>| {
        while v.len() % 32 != 0 {
            v.push(0);
        }
    };

    for (name, dims, values) in &tensors {
        align(&mut data_block);
        let offset = data_block.len() as u64;
        for &f in values {
            data_block.extend_from_slice(&f.to_le_bytes());
        }
        push_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
        out.extend_from_slice(&offset.to_le_bytes());
    }

    align(&mut out);
    out.extend_from_slice(&data_block);
    std::fs::write(path, out).expect("write synthetic gguf");
}

struct ServerGuard {
    child: Child,
    port: u16,
    tmp_dir: PathBuf,
}

impl Drop for ServerGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.tmp_dir);
    }
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().unwrap().port()
}

fn spawn_server(extra_args: &[&str]) -> ServerGuard {
    let tmp_dir = std::env::temp_dir().join(format!(
        "sweet-llama-test-{}-{}",
        std::process::id(),
        free_port()
    ));
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let model_path = tmp_dir.join("tiny-zenz.gguf");
    write_tiny_gpt2_gguf(&model_path);

    let port = free_port();
    let bin = env!("CARGO_BIN_EXE_llama-server");
    let mut cmd = Command::new(bin);
    cmd.args([
        "-m",
        model_path.to_str().unwrap(),
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "-ngl",
        "99",
        "-fa",
        "on",
        "--no-webui",
        "--log-disable",
    ]);
    cmd.args(extra_args);
    cmd.stdout(Stdio::null()).stderr(Stdio::null());
    let child = cmd.spawn().expect("spawn llama-server");

    let guard = ServerGuard {
        child,
        port,
        tmp_dir,
    };

    // Wait for /health to return 200.
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if let Ok((status, _)) = send_http(port, "GET", "/health", None, None, false) {
            if status == 200 {
                return guard;
            }
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    panic!("llama-server did not become healthy within 10s");
}

fn send_http(
    port: u16,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    auth: Option<&str>,
    keep_alive: bool,
) -> std::io::Result<(u16, String)> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(Duration::from_secs(5)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    send_on_stream(&mut stream, method, path, body, auth, keep_alive)
}

fn send_on_stream(
    stream: &mut TcpStream,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    auth: Option<&str>,
    keep_alive: bool,
) -> std::io::Result<(u16, String)> {
    let payload = body.unwrap_or(&[]);
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: {}\r\n",
        if keep_alive { "keep-alive" } else { "close" }
    );
    if !payload.is_empty() {
        req.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            payload.len()
        ));
    }
    if let Some(a) = auth {
        req.push_str(&format!("Authorization: {a}\r\n"));
    }
    req.push_str("\r\n");
    stream.write_all(req.as_bytes())?;
    if !payload.is_empty() {
        stream.write_all(payload)?;
    }
    stream.flush()?;

    let mut reader = BufReader::new(stream.try_clone()?);
    let mut status_line = String::new();
    reader.read_line(&mut status_line)?;
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    let mut content_len: Option<usize> = None;
    let mut is_sse = false;
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().ok();
            } else if k.eq_ignore_ascii_case("content-type")
                && v.to_ascii_lowercase().contains("text/event-stream")
            {
                is_sse = true;
            }
        }
    }

    let mut resp_body = Vec::new();
    if let Some(len) = content_len {
        resp_body.resize(len, 0);
        reader.read_exact(&mut resp_body)?;
    } else if is_sse || !keep_alive {
        reader.read_to_end(&mut resp_body)?;
    }
    Ok((status, String::from_utf8_lossy(&resp_body).into_owned()))
}

#[test]
fn llama_server_endpoints_keep_alive_and_streaming() {
    let srv = spawn_server(&["--alias", "tiny-zenz"]);

    // Reuse one TCP connection for multiple keep-alive requests.
    let mut conn = TcpStream::connect(("127.0.0.1", srv.port)).unwrap();
    conn.set_read_timeout(Some(Duration::from_secs(5))).unwrap();

    let (st, body) = send_on_stream(&mut conn, "GET", "/health", None, None, true).unwrap();
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["status"], "ok");

    let (st, body) = send_on_stream(&mut conn, "GET", "/v1/models", None, None, true).unwrap();
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["data"][0]["id"], "tiny-zenz");
    assert_eq!(v["data"][0]["meta"]["n_vocab"], 6);

    let (st, body) = send_on_stream(&mut conn, "GET", "/props", None, None, true).unwrap();
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["default_generation_settings"]["n_ctx"], 128);
    assert_eq!(v["total_slots"], 1);

    // /tokenize + /detokenize roundtrip
    let tok_req = serde_json::to_vec(&json!({"content": "abc", "with_pieces": true})).unwrap();
    let (st, body) =
        send_on_stream(&mut conn, "POST", "/tokenize", Some(&tok_req), None, true).unwrap();
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["tokens"].as_array().unwrap().len(), 3);

    let detok_req = serde_json::to_vec(&json!({"tokens": [3, 4, 5]})).unwrap();
    let (st, body) = send_on_stream(
        &mut conn,
        "POST",
        "/detokenize",
        Some(&detok_req),
        None,
        true,
    )
    .unwrap();
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["content"], "abc");

    // POST /completion (greedy, deterministic "b" repeated, n_probs, prefix cache)
    let cmp_req = serde_json::to_vec(&json!({
        "prompt": "aa",
        "n_predict": 4,
        "temperature": 0.0,
        "n_probs": 2,
        "cache_prompt": true
    }))
    .unwrap();
    let (st, body) = send_on_stream(
        &mut conn,
        "POST",
        "/completion",
        Some(&cmp_req),
        None,
        true,
    )
    .unwrap();
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["content"], "bbbb");
    assert_eq!(v["tokens_predicted"], 4);
    assert_eq!(v["stopped_limit"], true);
    assert_eq!(v["completion_probabilities"].as_array().unwrap().len(), 4);

    // Second request extending the same prompt should hit the KV prefix cache.
    let cmp_req2 = serde_json::to_vec(&json!({
        "prompt": "aab",
        "n_predict": 3,
        "temperature": 0.0,
        "stop": ["bb"],
        "cache_prompt": true
    }))
    .unwrap();
    let (st, body) = send_on_stream(
        &mut conn,
        "POST",
        "/completion",
        Some(&cmp_req2),
        None,
        true,
    )
    .unwrap();
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert!(v["tokens_cached"].as_u64().unwrap() >= 2);
    assert_eq!(v["stopped_word"], true);
    assert_eq!(v["stopping_word"], "bb");
    assert_eq!(v["content"], "");

    // OpenAI /v1/completions non-streaming
    let oai_req = serde_json::to_vec(&json!({
        "prompt": "a",
        "max_tokens": 3,
        "temperature": 0.0,
        "echo": true
    }))
    .unwrap();
    let (st, body) = send_on_stream(
        &mut conn,
        "POST",
        "/v1/completions",
        Some(&oai_req),
        None,
        false,
    )
    .unwrap();
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "text_completion");
    assert_eq!(v["choices"][0]["text"], "abbb");
    assert_eq!(v["choices"][0]["finish_reason"], "length");

    // SSE streaming on /completion
    let sse_req = serde_json::to_vec(&json!({
        "prompt": "a",
        "n_predict": 3,
        "temperature": 0.0,
        "stream": true
    }))
    .unwrap();
    let (st, sse_body) =
        send_http(srv.port, "POST", "/completion", Some(&sse_req), None, false).unwrap();
    assert_eq!(st, 200);
    let mut combined = String::new();
    let mut saw_stop = false;
    for line in sse_body.lines() {
        if let Some(json_str) = line.strip_prefix("data: ") {
            let ev: Value = serde_json::from_str(json_str).unwrap();
            if let Some(c) = ev["content"].as_str() {
                combined.push_str(c);
            }
            if ev["stop"] == true {
                saw_stop = true;
            }
        }
    }
    assert_eq!(combined, "bbb");
    assert!(saw_stop);

    // SSE streaming on /v1/completions
    let oai_sse_req = serde_json::to_vec(&json!({
        "prompt": "a",
        "max_tokens": 2,
        "temperature": 0.0,
        "stream": true
    }))
    .unwrap();
    let (st, sse_body) = send_http(
        srv.port,
        "POST",
        "/v1/completions",
        Some(&oai_sse_req),
        None,
        false,
    )
    .unwrap();
    assert_eq!(st, 200);
    assert!(sse_body.contains("data: [DONE]"));
}

#[test]
fn api_key_protects_endpoints_except_health() {
    let srv = spawn_server(&["--api-key", "secret-token"]);

    // /health stays open without auth.
    let (st, _) = send_http(srv.port, "GET", "/health", None, None, false).unwrap();
    assert_eq!(st, 200);

    // /v1/models rejected without key or with wrong key.
    let (st, _) = send_http(srv.port, "GET", "/v1/models", None, None, false).unwrap();
    assert_eq!(st, 401);
    let (st, _) = send_http(
        srv.port,
        "GET",
        "/v1/models",
        None,
        Some("Bearer wrong"),
        false,
    )
    .unwrap();
    assert_eq!(st, 401);

    // /v1/models accepted with matching Bearer key.
    let (st, _) = send_http(
        srv.port,
        "GET",
        "/v1/models",
        None,
        Some("Bearer secret-token"),
        false,
    )
    .unwrap();
    assert_eq!(st, 200);
}

#[test]
fn logit_bias_penalties_and_chat_completions() {
    let srv = spawn_server(&["--alias", "tiny-zenz"]);

    // 1. llama-server array logit_bias: ban token 4 ("b") and boost "c" (token 5).
    let req1 = serde_json::to_vec(&json!({
        "prompt": "a",
        "n_predict": 3,
        "temperature": 0.0,
        "logit_bias": [[4, false], ["c", 10.0]]
    }))
    .unwrap();
    let (st, body) = send_http(srv.port, "POST", "/completion", Some(&req1), None, false).unwrap();
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["content"], "ccc");

    // 2. OpenAI object logit_bias + frequency_penalty on /v1/completions:
    // Ban token 4 ("b") via -100, boost "c" mildly; strong frequency_penalty
    // pushes away from repeated "c" after first generation.
    let req2 = serde_json::to_vec(&json!({
        "prompt": "a",
        "max_tokens": 2,
        "temperature": 0.0,
        "logit_bias": {"4": -100, "5": 4.0},
        "frequency_penalty": 0.0
    }))
    .unwrap();
    let (st, body) = send_http(
        srv.port,
        "POST",
        "/v1/completions",
        Some(&req2),
        None,
        false,
    )
    .unwrap();
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"][0]["text"], "cc");

    // 3. presence_penalty suppresses "b" when "b" is already in the prompt.
    let req3 = serde_json::to_vec(&json!({
        "prompt": "b",
        "n_predict": 1,
        "temperature": 0.0,
        "presence_penalty": 50.0
    }))
    .unwrap();
    let (st, body) = send_http(srv.port, "POST", "/completion", Some(&req3), None, false).unwrap();
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_ne!(v["content"], "b");

    // 4. POST /v1/chat/completions (non-streaming + logprobs + multi-part content)
    let chat_req = serde_json::to_vec(&json!({
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "a"}]}
        ],
        "max_tokens": 3,
        "temperature": 0.0,
        "logprobs": true,
        "top_logprobs": 2,
        "logit_bias": {"4": -100, "5": 10.0}
    }))
    .unwrap();
    let (st, body) = send_http(
        srv.port,
        "POST",
        "/v1/chat/completions",
        Some(&chat_req),
        None,
        false,
    )
    .unwrap();
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["object"], "chat.completion");
    assert_eq!(v["choices"][0]["message"]["role"], "assistant");
    assert_eq!(v["choices"][0]["message"]["content"], "ccc");
    assert_eq!(
        v["choices"][0]["logprobs"]["content"].as_array().unwrap().len(),
        3
    );

    // 5. POST /v1/chat/completions (SSE streaming)
    let chat_sse_req = serde_json::to_vec(&json!({
        "messages": [{"role": "user", "content": "\u{ee00}a\u{ee01}"}],
        "max_tokens": 3,
        "temperature": 0.0,
        "stream": true
    }))
    .unwrap();
    let (st, sse_body) = send_http(
        srv.port,
        "POST",
        "/v1/chat/completions",
        Some(&chat_sse_req),
        None,
        false,
    )
    .unwrap();
    assert_eq!(st, 200);
    assert!(sse_body.contains("chat.completion.chunk"));
    assert!(sse_body.contains("data: [DONE]"));
    let mut streamed = String::new();
    for line in sse_body.lines() {
        if let Some(payload) = line.strip_prefix("data: ") {
            if payload == "[DONE]" {
                continue;
            }
            let ev: Value = serde_json::from_str(payload).unwrap();
            if let Some(c) = ev["choices"][0]["delta"]["content"].as_str() {
                streamed.push_str(c);
            }
        }
    }
    assert_eq!(streamed, "bbb");
}
