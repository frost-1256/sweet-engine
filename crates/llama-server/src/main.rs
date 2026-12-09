//! Drop-in `llama-server` replacement powered by `sweet-engine-core` for Zenz
//! (GPT-2 / Llama) kana-kanji conversion models.

mod cli;
mod http;

use std::io::BufReader;
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sweet_engine_core::{
    Engine, GenerateOutput, GenerateParams, GeneratedTokenProbs, SamplerConfig,
};

const MAX_CONNECTIONS: usize = 32;
static REQUEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct ServerState {
    engine: Engine,
    model_path: String,
    model_alias: String,
    default_cache_prompt: bool,
    api_key: Option<String>,
    timeout: Duration,
    verbose: bool,
    created_at: u64,
    active_conns: AtomicUsize,
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn main() {
    let args = match cli::parse_env_args() {
        Ok(cli::ParseOutcome::Run(a)) => a,
        Ok(cli::ParseOutcome::Help) => {
            print!("{}", cli::usage());
            return;
        }
        Ok(cli::ParseOutcome::Version) => {
            println!("sweet-engine llama-server {}", env!("CARGO_PKG_VERSION"));
            return;
        }
        Err(msg) => {
            eprintln!("error: {msg}");
            std::process::exit(2);
        }
    };

    if let Some(threads) = args.threads {
        sweet_engine_core::kernels::set_num_threads(threads);
    }

    if !args.quiet {
        eprintln!(
            "sweet-engine llama-server {}: loading {}",
            env!("CARGO_PKG_VERSION"),
            args.model.display()
        );
    }

    let engine = match Engine::load(&args.model, args.cache_dir.as_deref(), args.ctx_size) {
        Ok(e) => e,
        Err(err) => {
            eprintln!(
                "error: failed to load model '{}': {err}",
                args.model.display()
            );
            std::process::exit(1);
        }
    };

    let model_alias = args.alias.unwrap_or_else(|| {
        args.model
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("zenz")
            .to_string()
    });
    let model_path = args.model.display().to_string();

    let bind_addr = format!("{}:{}", args.host, args.port);
    let listener = match TcpListener::bind(&bind_addr) {
        Ok(l) => l,
        Err(err) => {
            eprintln!("error: failed to bind {bind_addr}: {err}");
            std::process::exit(1);
        }
    };

    if !args.quiet {
        eprintln!(
            "main: model loaded (arch={:?}, layers={}, embd={}, ff={}, vocab={}, n_ctx={})",
            engine.model.cfg.arch,
            engine.model.cfg.n_layer,
            engine.model.cfg.n_embd,
            engine.model.cfg.n_ff,
            engine.model.cfg.vocab_size,
            engine.n_ctx,
        );
        eprintln!("main: server is listening on http://{bind_addr}");
    }

    let state = Arc::new(ServerState {
        engine,
        model_path,
        model_alias,
        default_cache_prompt: args.cache_prompt,
        api_key: args.api_key,
        timeout: Duration::from_secs(args.timeout_secs),
        verbose: args.verbose,
        created_at: unix_secs(),
        active_conns: AtomicUsize::new(0),
    });

    for incoming in listener.incoming() {
        let Ok(stream) = incoming else {
            continue;
        };
        let prev = state.active_conns.fetch_add(1, Ordering::AcqRel);
        if prev >= MAX_CONNECTIONS {
            state.active_conns.fetch_sub(1, Ordering::AcqRel);
            let mut s = stream;
            let _ = s.set_write_timeout(Some(Duration::from_secs(2)));
            let _ = http::write_error(&mut s, 503, "too many concurrent connections", false);
            let _ = s.shutdown(Shutdown::Both);
            continue;
        }
        let st = Arc::clone(&state);
        std::thread::spawn(move || {
            handle_connection(stream, &st);
            st.active_conns.fetch_sub(1, Ordering::AcqRel);
        });
    }
}

fn handle_connection(stream: TcpStream, state: &ServerState) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(state.timeout));
    let _ = stream.set_write_timeout(Some(state.timeout));
    let Ok(mut writer) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(stream);

    loop {
        let req = match http::read_request(&mut reader) {
            http::ReadOutcome::Request(r) => r,
            http::ReadOutcome::Eof => break,
            http::ReadOutcome::Error(code, msg) => {
                let _ = http::write_error(&mut writer, code, msg, false);
                break;
            }
        };

        if state.verbose {
            eprintln!("http: {} {}", req.method, req.path);
        }

        if req.method.eq_ignore_ascii_case("OPTIONS") {
            if http::write_cors_preflight(&mut writer, req.keep_alive).is_err() || !req.keep_alive {
                break;
            }
            continue;
        }

        // `/health` is intentionally unauthenticated (matches upstream llama-server).
        if req.path != "/health"
            && !check_auth(state.api_key.as_deref(), req.authorization.as_deref())
        {
            let _ = http::write_error(&mut writer, 401, "invalid api key", req.keep_alive);
            if !req.keep_alive {
                break;
            }
            continue;
        }

        let keep_alive = dispatch(&req, &mut writer, state);
        if !keep_alive {
            break;
        }
    }
    let _ = writer.shutdown(Shutdown::Both);
}

fn check_auth(expected: Option<&str>, header: Option<&str>) -> bool {
    let Some(expected) = expected else {
        return true;
    };
    let Some(header) = header else {
        return false;
    };
    let token = header
        .strip_prefix("Bearer ")
        .or_else(|| header.strip_prefix("bearer "))
        .unwrap_or(header);
    http::constant_time_eq(token.as_bytes(), expected.as_bytes())
}

/// Dispatches one HTTP request. Returns `true` if the connection may be kept alive.
fn dispatch(req: &http::HttpRequest, writer: &mut TcpStream, state: &ServerState) -> bool {
    let ka = req.keep_alive;
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let body = br#"{"status":"ok"}"#;
            http::write_json(writer, 200, body, ka).is_ok() && ka
        }
        ("GET", "/v1/models" | "/models") => {
            let cfg = &state.engine.model.cfg;
            let body = serde_json::to_vec(&json!({
                "object": "list",
                "data": [{
                    "id": state.model_alias,
                    "object": "model",
                    "created": state.created_at,
                    "owned_by": "sweet-engine",
                    "meta": {
                        "vocab_type": 2,
                        "n_vocab": cfg.vocab_size,
                        "n_ctx_train": cfg.n_positions,
                        "n_embd": cfg.n_embd,
                        "n_layer": cfg.n_layer,
                    }
                }]
            }))
            .unwrap_or_default();
            http::write_json(writer, 200, &body, ka).is_ok() && ka
        }
        ("GET", "/props") => {
            let body = serde_json::to_vec(&json!({
                "default_generation_settings": {
                    "n_ctx": state.engine.n_ctx,
                    "params": {
                        "n_predict": -1,
                        "temperature": 0.0,
                        "top_k": 40,
                        "top_p": 0.95,
                        "min_p": 0.05,
                        "repeat_penalty": 1.0,
                        "repeat_last_n": 64,
                        "presence_penalty": 0.0,
                        "frequency_penalty": 0.0,
                        "cache_prompt": state.default_cache_prompt,
                    }
                },
                "total_slots": 1,
                "model_path": state.model_path,
                "model_alias": state.model_alias,
            }))
            .unwrap_or_default();
            http::write_json(writer, 200, &body, ka).is_ok() && ka
        }
        ("POST", "/tokenize") => handle_tokenize(req, writer, state),
        ("POST", "/detokenize") => handle_detokenize(req, writer, state),
        ("POST", "/completion" | "/completions") => handle_completion(req, writer, state),
        ("POST", "/v1/completions") => handle_oai_completion(req, writer, state),
        ("POST", "/v1/chat/completions" | "/chat/completions") => {
            handle_chat_completion(req, writer, state)
        }
        (
            "GET",
            "/tokenize" | "/detokenize" | "/completion" | "/completions" | "/v1/completions"
            | "/v1/chat/completions" | "/chat/completions",
        ) => http::write_error(writer, 405, "method not allowed", ka).is_ok() && ka,
        _ => http::write_error(writer, 404, "not found", ka).is_ok() && ka,
    }
}

#[derive(Deserialize)]
struct TokenizeReq {
    content: String,
    #[serde(default)]
    add_special: bool,
    #[serde(default)]
    parse_special: bool,
    #[serde(default)]
    with_pieces: bool,
}

fn handle_tokenize(req: &http::HttpRequest, writer: &mut TcpStream, state: &ServerState) -> bool {
    let ka = req.keep_alive;
    let parsed: TokenizeReq = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => {
            return http::write_error(writer, 400, &format!("invalid JSON: {e}"), ka).is_ok() && ka;
        }
    };
    let add_bos = parsed.add_special && state.engine.add_bos;
    let tokens = state
        .engine
        .tokenizer
        .encode_options(&parsed.content, add_bos, parsed.parse_special);
    let body = if parsed.with_pieces {
        let items: Vec<Value> = tokens
            .into_iter()
            .map(|id| {
                let piece = String::from_utf8_lossy(state.engine.tokenizer.token_bytes(id));
                json!({ "id": id, "piece": piece })
            })
            .collect();
        serde_json::to_vec(&json!({ "tokens": items })).unwrap_or_default()
    } else {
        serde_json::to_vec(&json!({ "tokens": tokens })).unwrap_or_default()
    };
    http::write_json(writer, 200, &body, ka).is_ok() && ka
}

#[derive(Deserialize)]
struct DetokenizeReq {
    tokens: Vec<u32>,
}

fn handle_detokenize(req: &http::HttpRequest, writer: &mut TcpStream, state: &ServerState) -> bool {
    let ka = req.keep_alive;
    let parsed: DetokenizeReq = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => {
            return http::write_error(writer, 400, &format!("invalid JSON: {e}"), ka).is_ok() && ka;
        }
    };
    let content = state.engine.tokenizer.decode(&parsed.tokens);
    let body = serde_json::to_vec(&json!({ "content": content })).unwrap_or_default();
    http::write_json(writer, 200, &body, ka).is_ok() && ka
}

#[derive(Deserialize)]
#[serde(untagged)]
enum PromptInput {
    Text(String),
    Tokens(Vec<u32>),
    Mixed(Vec<PromptPart>),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum PromptPart {
    Token(u32),
    Text(String),
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StopInput {
    One(String),
    Many(Vec<String>),
}

impl StopInput {
    fn into_vec(self) -> Vec<String> {
        match self {
            StopInput::One(s) => vec![s],
            StopInput::Many(v) => v,
        }
    }
}

/// Parses `logit_bias` in either `llama-server` array format
/// (`[[token_id_or_text, bias_or_false], ...]`) or OpenAI map format
/// (`{"token_id": bias_or_false}`).
fn parse_logit_bias(engine: &Engine, raw: Option<&Value>) -> Result<Vec<(u32, f32)>, String> {
    let Some(val) = raw else {
        return Ok(Vec::new());
    };
    if val.is_null() {
        return Ok(Vec::new());
    }
    let parse_bias_val = |v: &Value| -> Result<f32, String> {
        if let Some(b) = v.as_bool() {
            if !b {
                return Ok(f32::NEG_INFINITY);
            }
            return Err("logit_bias boolean must be false (to ban token)".to_string());
        }
        if let Some(f) = v.as_f64() {
            if !f.is_finite() {
                return Err("logit_bias value must be finite".to_string());
            }
            return Ok(f as f32);
        }
        Err("logit_bias value must be a number or false".to_string())
    };

    let mut out = Vec::new();
    match val {
        Value::Array(items) => {
            for item in items {
                let Some(pair) = item.as_array() else {
                    return Err("logit_bias array entries must be [token, bias] pairs".to_string());
                };
                if pair.len() != 2 {
                    return Err("logit_bias entry must have exactly 2 elements".to_string());
                }
                let bias = parse_bias_val(&pair[1])?;
                if let Some(id) = pair[0].as_u64() {
                    if let Ok(tok) = u32::try_from(id) {
                        out.push((tok, bias));
                    }
                } else if let Some(text) = pair[0].as_str() {
                    for tok in engine.tokenizer.encode_options(text, false, true) {
                        out.push((tok, bias));
                    }
                } else {
                    return Err(
                        "logit_bias token target must be a non-negative integer or string"
                            .to_string(),
                    );
                }
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                let tok = k
                    .parse::<u32>()
                    .map_err(|_| format!("invalid logit_bias token id: {k}"))?;
                let bias = parse_bias_val(v)?;
                out.push((tok, bias));
            }
        }
        _ => {
            return Err("logit_bias must be an array or object".to_string());
        }
    }
    Ok(out)
}

#[derive(Deserialize)]
struct CompletionReq {
    #[serde(default)]
    prompt: Option<PromptInput>,
    #[serde(alias = "max_tokens")]
    n_predict: Option<isize>,
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    repeat_penalty: Option<f32>,
    repeat_last_n: Option<usize>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    logit_bias: Option<Value>,
    seed: Option<i64>,
    stop: Option<StopInput>,
    #[serde(default)]
    ignore_eos: bool,
    cache_prompt: Option<bool>,
    #[serde(default)]
    n_probs: usize,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    parse_special: bool,
}

fn resolve_prompt(engine: &Engine, prompt: Option<PromptInput>, parse_special: bool) -> Vec<u32> {
    match prompt {
        None => Vec::new(),
        Some(PromptInput::Text(s)) => engine.tokenize_prompt(&s, parse_special),
        Some(PromptInput::Tokens(ids)) => ids,
        Some(PromptInput::Mixed(parts)) => {
            let mut out = Vec::new();
            if engine.add_bos {
                out.push(engine.tokenizer.bos);
            }
            for part in parts {
                match part {
                    PromptPart::Token(id) => out.push(id),
                    PromptPart::Text(s) => {
                        out.extend(engine.tokenizer.encode_options(&s, false, parse_special));
                    }
                }
            }
            out
        }
    }
}

fn build_params(
    engine: &Engine,
    req: &CompletionReq,
    default_cache_prompt: bool,
) -> Result<GenerateParams, String> {
    let seed = req.seed.and_then(|s| if s < 0 { None } else { Some(s as u64) });
    let logit_bias = parse_logit_bias(engine, req.logit_bias.as_ref())?;
    Ok(GenerateParams {
        n_predict: req.n_predict.unwrap_or(-1),
        sampler: SamplerConfig {
            temperature: req.temperature.unwrap_or(0.0),
            top_k: req.top_k.unwrap_or(40),
            top_p: req.top_p.unwrap_or(0.95),
            min_p: req.min_p.unwrap_or(0.05),
            repeat_penalty: req.repeat_penalty.unwrap_or(1.0),
            repeat_last_n: req.repeat_last_n.unwrap_or(64),
            presence_penalty: req.presence_penalty.unwrap_or(0.0),
            frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
            logit_bias,
        },
        seed,
        stop: req.stop.as_ref().map_or_else(Vec::new, |s| match s {
            StopInput::One(v) => vec![v.clone()],
            StopInput::Many(v) => v.clone(),
        }),
        ignore_eos: req.ignore_eos,
        cache_prompt: req.cache_prompt.unwrap_or(default_cache_prompt),
        n_probs: req.n_probs.min(64),
    })
}

#[derive(Serialize)]
struct Timings {
    prompt_n: usize,
    prompt_ms: f64,
    prompt_per_token_ms: f64,
    prompt_per_second: f64,
    predicted_n: usize,
    predicted_ms: f64,
    predicted_per_token_ms: f64,
    predicted_per_second: f64,
    cache_n: usize,
}

fn make_timings(out: &GenerateOutput) -> Timings {
    let prompt_per_token_ms = if out.tokens_evaluated > 0 {
        out.prompt_ms / out.tokens_evaluated as f64
    } else {
        0.0
    };
    let prompt_per_second = if out.prompt_ms > 0.0 {
        out.tokens_evaluated as f64 * 1000.0 / out.prompt_ms
    } else {
        0.0
    };
    let predicted_per_token_ms = if out.tokens_predicted > 0 {
        out.predicted_ms / out.tokens_predicted as f64
    } else {
        0.0
    };
    let predicted_per_second = if out.predicted_ms > 0.0 {
        out.tokens_predicted as f64 * 1000.0 / out.predicted_ms
    } else {
        0.0
    };
    Timings {
        prompt_n: out.tokens_evaluated,
        prompt_ms: out.prompt_ms,
        prompt_per_token_ms,
        prompt_per_second,
        predicted_n: out.tokens_predicted,
        predicted_ms: out.predicted_ms,
        predicted_per_token_ms,
        predicted_per_second,
        cache_n: out.tokens_cached,
    }
}

fn stop_type_str(out: &GenerateOutput) -> &'static str {
    if out.stopped_eos {
        "eos"
    } else if out.stopped_word {
        "word"
    } else if out.stopped_limit {
        "limit"
    } else {
        "none"
    }
}

fn finish_reason_str(out: &GenerateOutput) -> &'static str {
    if out.stopped_limit && !out.stopped_eos && !out.stopped_word {
        "length"
    } else {
        "stop"
    }
}

fn format_probs(items: &[GeneratedTokenProbs]) -> Value {
    let arr: Vec<Value> = items
        .iter()
        .map(|entry| {
            let top: Vec<Value> = entry
                .top
                .iter()
                .map(|(id, tok, prob)| json!({ "id": id, "token": tok, "prob": prob }))
                .collect();
            json!({
                "id": entry.id,
                "token": entry.token,
                "top_probs": top,
            })
        })
        .collect();
    Value::Array(arr)
}

fn format_chat_logprobs(items: &[GeneratedTokenProbs]) -> Value {
    if items.is_empty() {
        return Value::Null;
    }
    let content: Vec<Value> = items
        .iter()
        .map(|entry| {
            let chosen_prob = entry
                .top
                .iter()
                .find(|(id, _, _)| *id == entry.id)
                .map_or(0.0, |(_, _, p)| *p);
            let logprob = if chosen_prob > 0.0 {
                chosen_prob.ln()
            } else {
                -100.0
            };
            let top_logprobs: Vec<Value> = entry
                .top
                .iter()
                .map(|(_, tok, prob)| {
                    let lp = if *prob > 0.0 { prob.ln() } else { -100.0 };
                    json!({
                        "token": tok,
                        "logprob": lp,
                        "bytes": tok.as_bytes(),
                    })
                })
                .collect();
            json!({
                "token": entry.token,
                "logprob": logprob,
                "bytes": entry.token.as_bytes(),
                "top_logprobs": top_logprobs,
            })
        })
        .collect();
    json!({ "content": content })
}

fn completion_response_json(
    state: &ServerState,
    params: &GenerateParams,
    out: &GenerateOutput,
) -> Value {
    let mut obj = json!({
        "content": out.content,
        "tokens": out.tokens,
        "stop": true,
        "stop_type": stop_type_str(out),
        "stopping_word": out.stopping_word,
        "stopped_eos": out.stopped_eos,
        "stopped_limit": out.stopped_limit,
        "stopped_word": out.stopped_word,
        "tokens_predicted": out.tokens_predicted,
        "tokens_evaluated": out.tokens_evaluated,
        "tokens_cached": out.tokens_cached,
        "truncated": out.truncated,
        "model": state.model_alias,
        "generation_settings": {
            "n_ctx": state.engine.n_ctx,
            "n_predict": params.n_predict,
            "temperature": params.sampler.temperature,
            "top_k": params.sampler.top_k,
            "top_p": params.sampler.top_p,
            "min_p": params.sampler.min_p,
            "repeat_penalty": params.sampler.repeat_penalty,
            "repeat_last_n": params.sampler.repeat_last_n,
            "presence_penalty": params.sampler.presence_penalty,
            "frequency_penalty": params.sampler.frequency_penalty,
            "cache_prompt": params.cache_prompt,
        },
        "timings": make_timings(out),
    });
    if !out.completion_probabilities.is_empty() {
        obj["completion_probabilities"] = format_probs(&out.completion_probabilities);
    }
    obj
}

fn handle_completion(req: &http::HttpRequest, writer: &mut TcpStream, state: &ServerState) -> bool {
    let ka = req.keep_alive;
    let parsed: CompletionReq = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => {
            return http::write_error(writer, 400, &format!("invalid JSON: {e}"), ka).is_ok() && ka;
        }
    };
    let params = match build_params(&state.engine, &parsed, state.default_cache_prompt) {
        Ok(p) => p,
        Err(e) => return http::write_error(writer, 400, &e, ka).is_ok() && ka,
    };
    let prompt_tokens = resolve_prompt(&state.engine, parsed.prompt, parsed.parse_special);

    if !parsed.stream {
        let out = match state.engine.generate(&prompt_tokens, &params) {
            Ok(o) => o,
            Err(e) => {
                return http::write_error(writer, 400, &e.to_string(), ka).is_ok() && ka;
            }
        };
        let payload = completion_response_json(state, &params, &out);
        let bytes = serde_json::to_vec(&payload).unwrap_or_default();
        return http::write_json(writer, 200, &bytes, ka).is_ok() && ka;
    }

    if http::write_sse_headers(writer).is_err() {
        return false;
    }

    let mut write_failed = false;
    let out = match state.engine.generate_stream(&prompt_tokens, &params, |chunk| {
        let mut ev = json!({
            "content": chunk.content,
            "tokens": [chunk.token],
            "stop": false,
        });
        if let Some(p) = chunk.probs {
            ev["completion_probabilities"] = format_probs(std::slice::from_ref(p));
        }
        let bytes = serde_json::to_vec(&ev).unwrap_or_default();
        if http::write_sse_data(writer, &bytes).is_err() {
            write_failed = true;
            return false;
        }
        true
    }) {
        Ok(o) => o,
        Err(e) => {
            let err_json =
                serde_json::to_vec(&json!({ "error": e.to_string() })).unwrap_or_default();
            let _ = http::write_sse_data(writer, &err_json);
            return false;
        }
    };

    if !write_failed {
        let mut final_ev = completion_response_json(state, &params, &out);
        final_ev["content"] = Value::String(String::new());
        let bytes = serde_json::to_vec(&final_ev).unwrap_or_default();
        let _ = http::write_sse_data(writer, &bytes);
    }
    false
}

#[derive(Deserialize)]
struct OaiCompletionReq {
    #[serde(default)]
    prompt: Option<PromptInput>,
    #[serde(alias = "n_predict")]
    max_tokens: Option<isize>,
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    repeat_penalty: Option<f32>,
    repeat_last_n: Option<usize>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    logit_bias: Option<Value>,
    seed: Option<i64>,
    stop: Option<StopInput>,
    #[serde(default)]
    ignore_eos: bool,
    cache_prompt: Option<bool>,
    #[serde(default)]
    logprobs: Option<usize>,
    #[serde(default)]
    echo: bool,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    parse_special: bool,
}

fn handle_oai_completion(
    req: &http::HttpRequest,
    writer: &mut TcpStream,
    state: &ServerState,
) -> bool {
    let ka = req.keep_alive;
    let parsed: OaiCompletionReq = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => {
            return http::write_error(writer, 400, &format!("invalid JSON: {e}"), ka).is_ok() && ka;
        }
    };

    let echo_prefix = if parsed.echo {
        match &parsed.prompt {
            Some(PromptInput::Text(s)) => s.clone(),
            _ => String::new(),
        }
    } else {
        String::new()
    };

    let logit_bias = match parse_logit_bias(&state.engine, parsed.logit_bias.as_ref()) {
        Ok(b) => b,
        Err(e) => return http::write_error(writer, 400, &e, ka).is_ok() && ka,
    };
    let seed = parsed
        .seed
        .and_then(|s| if s < 0 { None } else { Some(s as u64) });
    let params = GenerateParams {
        n_predict: parsed.max_tokens.unwrap_or(-1),
        sampler: SamplerConfig {
            temperature: parsed.temperature.unwrap_or(0.0),
            top_k: parsed.top_k.unwrap_or(40),
            top_p: parsed.top_p.unwrap_or(0.95),
            min_p: parsed.min_p.unwrap_or(0.05),
            repeat_penalty: parsed.repeat_penalty.unwrap_or(1.0),
            repeat_last_n: parsed.repeat_last_n.unwrap_or(64),
            presence_penalty: parsed.presence_penalty.unwrap_or(0.0),
            frequency_penalty: parsed.frequency_penalty.unwrap_or(0.0),
            logit_bias,
        },
        seed,
        stop: parsed.stop.map_or_else(Vec::new, StopInput::into_vec),
        ignore_eos: parsed.ignore_eos,
        cache_prompt: parsed.cache_prompt.unwrap_or(state.default_cache_prompt),
        n_probs: parsed.logprobs.unwrap_or(0).min(64),
    };
    let prompt_tokens = resolve_prompt(&state.engine, parsed.prompt, parsed.parse_special);
    let id = format!("cmpl-{}", REQUEST_SEQ.fetch_add(1, Ordering::Relaxed));
    let created = unix_secs();

    if !parsed.stream {
        let out = match state.engine.generate(&prompt_tokens, &params) {
            Ok(o) => o,
            Err(e) => {
                return http::write_error(writer, 400, &e.to_string(), ka).is_ok() && ka;
            }
        };
        let finish_reason = finish_reason_str(&out);
        let text = if echo_prefix.is_empty() {
            out.content.clone()
        } else {
            format!("{echo_prefix}{}", out.content)
        };
        let logprobs_val = if out.completion_probabilities.is_empty() {
            Value::Null
        } else {
            let tokens: Vec<&str> = out
                .completion_probabilities
                .iter()
                .map(|p| p.token.as_str())
                .collect();
            let top_logprobs: Vec<Value> = out
                .completion_probabilities
                .iter()
                .map(|p| {
                    let mut map = serde_json::Map::new();
                    for (_, tok, prob) in &p.top {
                        let lp = if *prob > 0.0 { prob.ln() } else { -100.0 };
                        map.insert(tok.clone(), json!(lp));
                    }
                    Value::Object(map)
                })
                .collect();
            json!({
                "tokens": tokens,
                "top_logprobs": top_logprobs,
            })
        };
        let prompt_total = out.tokens_evaluated + out.tokens_cached;
        let payload = json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": state.model_alias,
            "choices": [{
                "text": text,
                "index": 0,
                "logprobs": logprobs_val,
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": prompt_total,
                "completion_tokens": out.tokens_predicted,
                "total_tokens": prompt_total + out.tokens_predicted,
            },
            "timings": make_timings(&out),
        });
        let bytes = serde_json::to_vec(&payload).unwrap_or_default();
        return http::write_json(writer, 200, &bytes, ka).is_ok() && ka;
    }

    if http::write_sse_headers(writer).is_err() {
        return false;
    }

    if !echo_prefix.is_empty() {
        let ev = json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": state.model_alias,
            "choices": [{
                "text": echo_prefix,
                "index": 0,
                "logprobs": null,
                "finish_reason": null,
            }],
        });
        let bytes = serde_json::to_vec(&ev).unwrap_or_default();
        if http::write_sse_data(writer, &bytes).is_err() {
            return false;
        }
    }

    let mut write_failed = false;
    let out = match state.engine.generate_stream(&prompt_tokens, &params, |chunk| {
        let ev = json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": state.model_alias,
            "choices": [{
                "text": chunk.content,
                "index": 0,
                "logprobs": null,
                "finish_reason": null,
            }],
        });
        let bytes = serde_json::to_vec(&ev).unwrap_or_default();
        if http::write_sse_data(writer, &bytes).is_err() {
            write_failed = true;
            return false;
        }
        true
    }) {
        Ok(o) => o,
        Err(e) => {
            let err_json =
                serde_json::to_vec(&json!({ "error": e.to_string() })).unwrap_or_default();
            let _ = http::write_sse_data(writer, &err_json);
            return false;
        }
    };

    if !write_failed {
        let prompt_total = out.tokens_evaluated + out.tokens_cached;
        let final_ev = json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": state.model_alias,
            "choices": [{
                "text": "",
                "index": 0,
                "logprobs": null,
                "finish_reason": finish_reason_str(&out),
            }],
            "usage": {
                "prompt_tokens": prompt_total,
                "completion_tokens": out.tokens_predicted,
                "total_tokens": prompt_total + out.tokens_predicted,
            },
            "timings": make_timings(&out),
        });
        let bytes = serde_json::to_vec(&final_ev).unwrap_or_default();
        let _ = http::write_sse_data(writer, &bytes);
        let _ = http::write_sse_data(writer, b"[DONE]");
    }
    false
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ChatContent {
    Text(String),
    Parts(Vec<ChatContentPart>),
}

#[derive(Deserialize)]
struct ChatContentPart {
    #[serde(default)]
    text: String,
}

impl ChatContent {
    fn into_text(self) -> String {
        match self {
            ChatContent::Text(s) => s,
            ChatContent::Parts(parts) => {
                let mut out = String::new();
                for p in parts {
                    out.push_str(&p.text);
                }
                out
            }
        }
    }
}

#[derive(Deserialize)]
struct ChatMessage {
    role: String,
    #[serde(default)]
    content: Option<ChatContent>,
}

#[derive(Deserialize)]
struct ChatCompletionReq {
    messages: Vec<ChatMessage>,
    #[serde(alias = "max_completion_tokens", alias = "n_predict")]
    max_tokens: Option<isize>,
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    repeat_penalty: Option<f32>,
    repeat_last_n: Option<usize>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    logit_bias: Option<Value>,
    seed: Option<i64>,
    stop: Option<StopInput>,
    #[serde(default)]
    ignore_eos: bool,
    cache_prompt: Option<bool>,
    #[serde(default)]
    logprobs: bool,
    #[serde(default)]
    top_logprobs: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    parse_special: bool,
}

/// Formats OpenAI `messages` into a prompt string.
///
/// If there is a single user message that already contains Zenz control tags
/// (`\u{EE00}` / `\u{EE01}` / `\u{EE02}`), passes it through verbatim so
/// OpenAI Chat SDKs can drive Zenz models directly. Otherwise formats with
/// ChatML and returns `true` to signal that `<|im_end|>` should be added as
/// an implicit stop string.
fn format_chat_prompt(messages: Vec<ChatMessage>) -> (String, bool) {
    if messages.len() == 1 && messages[0].role == "user" {
        let text = messages
            .into_iter()
            .next()
            .and_then(|m| m.content)
            .map_or_else(String::new, ChatContent::into_text);
        if text.contains(['\u{EE00}', '\u{EE01}', '\u{EE02}']) {
            return (text, false);
        }
        let formatted = format!("<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n");
        return (formatted, true);
    }
    let mut prompt = String::new();
    for msg in messages {
        let text = msg.content.map_or_else(String::new, ChatContent::into_text);
        prompt.push_str("<|im_start|>");
        prompt.push_str(&msg.role);
        prompt.push('\n');
        prompt.push_str(&text);
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>assistant\n");
    (prompt, true)
}

fn handle_chat_completion(
    req: &http::HttpRequest,
    writer: &mut TcpStream,
    state: &ServerState,
) -> bool {
    let ka = req.keep_alive;
    let parsed: ChatCompletionReq = match serde_json::from_slice(&req.body) {
        Ok(r) => r,
        Err(e) => {
            return http::write_error(writer, 400, &format!("invalid JSON: {e}"), ka).is_ok() && ka;
        }
    };
    if parsed.messages.is_empty() {
        return http::write_error(writer, 400, "messages must not be empty", ka).is_ok() && ka;
    }

    let logit_bias = match parse_logit_bias(&state.engine, parsed.logit_bias.as_ref()) {
        Ok(b) => b,
        Err(e) => return http::write_error(writer, 400, &e, ka).is_ok() && ka,
    };

    let (prompt_text, add_im_end_stop) = format_chat_prompt(parsed.messages);
    let mut stops = parsed.stop.map_or_else(Vec::new, StopInput::into_vec);
    if add_im_end_stop && !stops.iter().any(|s| s == "<|im_end|>") {
        stops.push("<|im_end|>".to_string());
    }

    let n_probs = if parsed.logprobs {
        parsed.top_logprobs.unwrap_or(1).clamp(1, 20)
    } else {
        0
    };
    let seed = parsed
        .seed
        .and_then(|s| if s < 0 { None } else { Some(s as u64) });
    let params = GenerateParams {
        n_predict: parsed.max_tokens.unwrap_or(-1),
        sampler: SamplerConfig {
            temperature: parsed.temperature.unwrap_or(0.0),
            top_k: parsed.top_k.unwrap_or(40),
            top_p: parsed.top_p.unwrap_or(0.95),
            min_p: parsed.min_p.unwrap_or(0.05),
            repeat_penalty: parsed.repeat_penalty.unwrap_or(1.0),
            repeat_last_n: parsed.repeat_last_n.unwrap_or(64),
            presence_penalty: parsed.presence_penalty.unwrap_or(0.0),
            frequency_penalty: parsed.frequency_penalty.unwrap_or(0.0),
            logit_bias,
        },
        seed,
        stop: stops,
        ignore_eos: parsed.ignore_eos,
        cache_prompt: parsed.cache_prompt.unwrap_or(state.default_cache_prompt),
        n_probs,
    };

    let prompt_tokens = state
        .engine
        .tokenize_prompt(&prompt_text, parsed.parse_special);
    let id = format!("chatcmpl-{}", REQUEST_SEQ.fetch_add(1, Ordering::Relaxed));
    let created = unix_secs();

    if !parsed.stream {
        let out = match state.engine.generate(&prompt_tokens, &params) {
            Ok(o) => o,
            Err(e) => {
                return http::write_error(writer, 400, &e.to_string(), ka).is_ok() && ka;
            }
        };
        let prompt_total = out.tokens_evaluated + out.tokens_cached;
        let payload = json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": state.model_alias,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": out.content,
                },
                "logprobs": format_chat_logprobs(&out.completion_probabilities),
                "finish_reason": finish_reason_str(&out),
            }],
            "usage": {
                "prompt_tokens": prompt_total,
                "completion_tokens": out.tokens_predicted,
                "total_tokens": prompt_total + out.tokens_predicted,
            },
            "timings": make_timings(&out),
        });
        let bytes = serde_json::to_vec(&payload).unwrap_or_default();
        return http::write_json(writer, 200, &bytes, ka).is_ok() && ka;
    }

    if http::write_sse_headers(writer).is_err() {
        return false;
    }

    // Initial role chunk matching OpenAI chat streaming spec.
    let role_ev = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": state.model_alias,
        "choices": [{
            "index": 0,
            "delta": { "role": "assistant", "content": "" },
            "logprobs": null,
            "finish_reason": null,
        }],
    });
    if http::write_sse_data(writer, &serde_json::to_vec(&role_ev).unwrap_or_default()).is_err() {
        return false;
    }

    let mut write_failed = false;
    let out = match state.engine.generate_stream(&prompt_tokens, &params, |chunk| {
        let logprobs = chunk
            .probs
            .map(|p| format_chat_logprobs(std::slice::from_ref(p)))
            .unwrap_or(Value::Null);
        let ev = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": state.model_alias,
            "choices": [{
                "index": 0,
                "delta": { "content": chunk.content },
                "logprobs": logprobs,
                "finish_reason": null,
            }],
        });
        let bytes = serde_json::to_vec(&ev).unwrap_or_default();
        if http::write_sse_data(writer, &bytes).is_err() {
            write_failed = true;
            return false;
        }
        true
    }) {
        Ok(o) => o,
        Err(e) => {
            let err_json =
                serde_json::to_vec(&json!({ "error": e.to_string() })).unwrap_or_default();
            let _ = http::write_sse_data(writer, &err_json);
            return false;
        }
    };

    if !write_failed {
        let prompt_total = out.tokens_evaluated + out.tokens_cached;
        let final_ev = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": state.model_alias,
            "choices": [{
                "index": 0,
                "delta": {},
                "logprobs": null,
                "finish_reason": finish_reason_str(&out),
            }],
            "usage": {
                "prompt_tokens": prompt_total,
                "completion_tokens": out.tokens_predicted,
                "total_tokens": prompt_total + out.tokens_predicted,
            },
            "timings": make_timings(&out),
        });
        let bytes = serde_json::to_vec(&final_ev).unwrap_or_default();
        let _ = http::write_sse_data(writer, &bytes);
        let _ = http::write_sse_data(writer, b"[DONE]");
    }
    false
}
