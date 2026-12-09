//! `llama-server`-compatible CLI argument parser.

use std::env;
use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct Args {
    pub model: PathBuf,
    pub alias: Option<String>,
    pub host: String,
    pub port: u16,
    pub ctx_size: Option<usize>,
    pub threads: Option<usize>,
    pub cache_dir: Option<PathBuf>,
    pub cache_prompt: bool,
    pub api_key: Option<String>,
    pub timeout_secs: u64,
    pub verbose: bool,
    pub quiet: bool,
}

pub enum ParseOutcome {
    Run(Args),
    Help,
    Version,
}

pub fn usage() -> &'static str {
    "\
sweet-engine llama-server (Zenz drop-in replacement)

Usage:
  llama-server -m <MODEL> [OPTIONS]

Required:
  -m, --model <PATH>          Path to .gguf, .swz, or Hugging Face model directory
                              (also reads LLAMA_ARG_MODEL)

Options:
  -a, --alias <NAME>          Model alias reported by /v1/models and /props
      --host <ADDR>           Bind address (default: 127.0.0.1, env: LLAMA_ARG_HOST)
      --port <PORT>           Listen port (default: 8080, env: LLAMA_ARG_PORT)
  -c, --ctx-size <N>          Context window cap (default: model n_ctx, env: LLAMA_ARG_CTX_SIZE)
  -t, --threads <N>           CPU worker threads (default: logical cores, env: LLAMA_ARG_THREADS)
      --cache-dir <DIR>       Cache directory for packed .swz Q8 weights
      --cache-prompt          Enable prompt KV prefix caching by default (default)
      --no-cache-prompt       Disable prompt KV prefix caching by default
      --api-key <KEY>         Require Authorization: Bearer <KEY> (env: LLAMA_ARG_API_KEY)
      --timeout <SECS>        HTTP read/write timeout in seconds (default: 60)
  -v, --verbose               Verbose request logging
  -q, --quiet, --log-disable  Suppress info logs
  -h, --help                  Print this help message
      --version               Print version

Compatibility flags accepted and ignored (CPU-only single-slot engine):
  -ngl/--n-gpu-layers, -np/--parallel, -b/--batch-size, -ub/--ubatch-size,
  -tb/--threads-batch, --threads-http, -fa/--flash-attn, --mlock, --no-mmap,
  --cont-batching, --no-cont-batching, --jinja, --warmup, --no-warmup,
  --no-webui, --webui, --cache-type-k, --cache-type-v, --metrics
"
}

pub fn parse_env_args() -> Result<ParseOutcome, String> {
    let raw: Vec<String> = env::args().skip(1).collect();
    parse_args(&raw, |k| env::var(k).ok())
}

pub fn parse_args<F>(raw: &[String], get_env: F) -> Result<ParseOutcome, String>
where
    F: Fn(&str) -> Option<String>,
{
    let mut model: Option<PathBuf> = get_env("LLAMA_ARG_MODEL").filter(|s| !s.is_empty()).map(PathBuf::from);
    let mut alias: Option<String> = None;
    let mut host = get_env("LLAMA_ARG_HOST")
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "127.0.0.1".to_string());
    let mut port: u16 = match get_env("LLAMA_ARG_PORT").filter(|s| !s.is_empty()) {
        Some(v) => v
            .parse::<u16>()
            .map_err(|_| format!("invalid LLAMA_ARG_PORT: {v}"))?,
        None => 8080,
    };
    let mut ctx_size: Option<usize> = match get_env("LLAMA_ARG_CTX_SIZE").filter(|s| !s.is_empty()) {
        Some(v) => Some(
            v.parse::<usize>()
                .map_err(|_| format!("invalid LLAMA_ARG_CTX_SIZE: {v}"))?,
        ),
        None => None,
    };
    let mut threads: Option<usize> = match get_env("LLAMA_ARG_THREADS").filter(|s| !s.is_empty()) {
        Some(v) => Some(
            v.parse::<usize>()
                .map_err(|_| format!("invalid LLAMA_ARG_THREADS: {v}"))?,
        ),
        None => None,
    };
    let mut cache_dir: Option<PathBuf> = None;
    let mut cache_prompt = true;
    let mut api_key: Option<String> = get_env("LLAMA_ARG_API_KEY").filter(|s| !s.is_empty());
    let mut timeout_secs: u64 = 60;
    let mut verbose = false;
    let mut quiet = false;

    let mut i = 0;
    while i < raw.len() {
        let arg = &raw[i];
        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) if k.starts_with('-') => (k, Some(v)),
            _ => (arg.as_str(), None),
        };

        let mut next_val = |flag_name: &str| -> Result<String, String> {
            if let Some(v) = inline_val {
                return Ok(v.to_string());
            }
            i += 1;
            raw.get(i)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag_name}"))
        };

        match flag {
            "-h" | "--help" => return Ok(ParseOutcome::Help),
            "--version" => return Ok(ParseOutcome::Version),
            "-m" | "--model" => {
                model = Some(PathBuf::from(next_val(flag)?));
            }
            "-a" | "--alias" => {
                alias = Some(next_val(flag)?);
            }
            "--host" => {
                host = next_val(flag)?;
            }
            "--port" => {
                let v = next_val(flag)?;
                port = v
                    .parse::<u16>()
                    .map_err(|_| format!("invalid port: {v}"))?;
            }
            "-c" | "--ctx-size" => {
                let v = next_val(flag)?;
                let n = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid ctx-size: {v}"))?;
                ctx_size = if n == 0 { None } else { Some(n) };
            }
            "-t" | "--threads" => {
                let v = next_val(flag)?;
                let n = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid threads: {v}"))?;
                if n == 0 {
                    return Err("threads must be >= 1".to_string());
                }
                threads = Some(n);
            }
            "--cache-dir" => {
                cache_dir = Some(PathBuf::from(next_val(flag)?));
            }
            "--cache-prompt" => {
                cache_prompt = true;
            }
            "--no-cache-prompt" => {
                cache_prompt = false;
            }
            "--api-key" => {
                api_key = Some(next_val(flag)?);
            }
            "--timeout" => {
                let v = next_val(flag)?;
                timeout_secs = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid timeout: {v}"))?;
            }
            "-v" | "--verbose" => {
                verbose = true;
            }
            "-q" | "--quiet" | "--log-disable" => {
                quiet = true;
            }
            // llama-server compatibility flags taking one value (ignored in CPU single-slot mode)
            "-ngl"
            | "--n-gpu-layers"
            | "--gpu-layers"
            | "-np"
            | "--parallel"
            | "-b"
            | "--batch-size"
            | "-ub"
            | "--ubatch-size"
            | "-tb"
            | "--threads-batch"
            | "--threads-http"
            | "-n"
            | "--n-predict"
            | "--predict"
            | "--cache-type-k"
            | "--cache-type-v"
            | "-ctk"
            | "-ctv"
            | "--chat-template"
            | "--reasoning-format"
            | "--slot-save-path"
            | "--seed"
            | "-s"
            | "--temp"
            | "--top-k"
            | "--top-p"
            | "--min-p"
            | "--repeat-penalty"
            | "--log-verbosity"
            | "-lv"
            | "--path"
            | "--api-prefix" => {
                let _ = next_val(flag)?;
            }
            // llama-server compatibility boolean flags (some accept optional on/off/auto)
            "-fa" | "--flash-attn" => {
                if inline_val.is_none()
                    && let Some(peek) = raw.get(i + 1)
                    && matches!(peek.as_str(), "on" | "off" | "auto" | "0" | "1")
                {
                    i += 1;
                }
            }
            "--no-flash-attn"
            | "--mlock"
            | "--no-mmap"
            | "--mmap"
            | "-cb"
            | "--cont-batching"
            | "-nocb"
            | "--no-cont-batching"
            | "--jinja"
            | "--no-jinja"
            | "--warmup"
            | "--no-warmup"
            | "--webui"
            | "--no-webui"
            | "--metrics"
            | "--slots"
            | "--no-slots"
            | "--props"
            | "--embeddings"
            | "--embedding"
            | "--reranking"
            | "--rerank"
            | "--log-timestamps"
            | "--log-prefix"
            | "--log-colors" => {
                // Accept optional `=on`/`=off` if provided inline; otherwise bare flag.
            }
            other => {
                return Err(format!("unknown argument: {other}\nRun with --help for usage."));
            }
        }
        i += 1;
    }

    let model = model.ok_or_else(|| {
        "missing required argument: -m / --model <PATH> (or set LLAMA_ARG_MODEL)".to_string()
    })?;

    Ok(ParseOutcome::Run(Args {
        model,
        alias,
        host,
        port,
        ctx_size,
        threads,
        cache_dir,
        cache_prompt,
        api_key,
        timeout_secs: timeout_secs.max(1),
        verbose,
        quiet,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn parses_llama_server_style_flags() {
        let out = parse_args(
            &s(&[
                "-m",
                "zenz.gguf",
                "--host",
                "127.0.0.1",
                "--port=9090",
                "-c",
                "256",
                "-t",
                "4",
                "-ngl",
                "99",
                "-np",
                "2",
                "--flash-attn",
                "--no-webui",
                "--log-disable",
            ]),
            |_| None,
        )
        .unwrap();
        let ParseOutcome::Run(args) = out else {
            panic!("expected Run");
        };
        assert_eq!(args.model, PathBuf::from("zenz.gguf"));
        assert_eq!(args.host, "127.0.0.1");
        assert_eq!(args.port, 9090);
        assert_eq!(args.ctx_size, Some(256));
        assert_eq!(args.threads, Some(4));
        assert!(args.quiet);
    }

    #[test]
    fn reads_model_from_env() {
        let out = parse_args(&[], |k| {
            if k == "LLAMA_ARG_MODEL" {
                Some("env.gguf".to_string())
            } else {
                None
            }
        })
        .unwrap();
        let ParseOutcome::Run(args) = out else {
            panic!("expected Run");
        };
        assert_eq!(args.model, PathBuf::from("env.gguf"));
    }
}
