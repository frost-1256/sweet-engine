//! Standalone CPU inference engine for Zenz (GPT-2 / Llama) kana-kanji
//! conversion models, extracted from Sweet IME.
//!
//! Supports GGUF v2/v3 (with native Q8_0 and IQ4_XS execution plus automatic
//! loading of F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q4_K/Q5_K/Q6_K), packed `.swz`
//! files, and Hugging Face model directories.

pub mod cancel;
pub mod kernels;
pub mod model;
pub mod sampler;
pub mod system_load;
pub mod tokenizer;

use std::io;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

pub use model::{Arch, Config, KvCache, Model};
pub use sampler::{Rng, SamplerConfig, TokenProb};
pub use tokenizer::Tokenizer;

/// Single-slot cached KV state so repeated calls sharing a prompt prefix
/// (such as incremental kana-kanji conversion) only evaluate the new suffix.
struct PrefixSlot {
    tokens: Vec<u32>,
    kv: KvCache,
}

/// Loaded model, tokenizer, and single-slot KV prefix cache.
pub struct Engine {
    pub model: Model,
    pub tokenizer: Tokenizer,
    pub add_bos: bool,
    pub n_ctx: usize,
    slot: Mutex<Option<PrefixSlot>>,
}

#[derive(Clone, Debug)]
pub struct GenerateParams {
    /// Maximum tokens to generate. Negative values mean up to remaining `n_ctx`.
    pub n_predict: isize,
    pub sampler: SamplerConfig,
    /// Optional RNG seed; `None` uses system entropy.
    pub seed: Option<u64>,
    /// Stop strings (excluded from returned `content`).
    pub stop: Vec<String>,
    pub ignore_eos: bool,
    pub cache_prompt: bool,
    /// Number of top token probabilities to record per generated token (`0` disables).
    pub n_probs: usize,
}

impl Default for GenerateParams {
    fn default() -> Self {
        Self {
            n_predict: -1,
            sampler: SamplerConfig::default(),
            seed: None,
            stop: Vec::new(),
            ignore_eos: false,
            cache_prompt: true,
            n_probs: 0,
        }
    }
}

/// Probability breakdown for one generated token.
#[derive(Clone, Debug)]
pub struct GeneratedTokenProbs {
    pub id: u32,
    pub token: String,
    pub top: Vec<(u32, String, f32)>,
}

/// One streamed text delta emitted during generation.
#[derive(Clone, Debug)]
pub struct StreamChunk<'a> {
    pub content: &'a str,
    pub token: u32,
    pub probs: Option<&'a GeneratedTokenProbs>,
}

#[derive(Clone, Debug)]
pub struct GenerateOutput {
    pub content: String,
    pub tokens: Vec<u32>,
    pub tokens_evaluated: usize,
    pub tokens_cached: usize,
    pub tokens_predicted: usize,
    pub stopped_eos: bool,
    pub stopped_limit: bool,
    pub stopped_word: bool,
    pub stopping_word: String,
    pub truncated: bool,
    pub prompt_ms: f64,
    pub predicted_ms: f64,
    pub completion_probabilities: Vec<GeneratedTokenProbs>,
}

impl Engine {
    /// Loads a `.gguf` file, packed `.swz` file, or Hugging Face model directory.
    ///
    /// If `ctx_limit` is `Some(n)` with `n > 0`, the effective context window is
    /// clamped to `min(n, model.cfg.n_positions)`.
    pub fn load(
        path: impl AsRef<Path>,
        cache_dir: Option<&Path>,
        ctx_limit: Option<usize>,
    ) -> io::Result<Self> {
        let path = path.as_ref();
        let (mut model, vocab, merges) = if path.is_file() {
            let mut magic = [0u8; 4];
            let is_gguf = std::fs::File::open(path)
                .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut magic))
                .is_ok()
                && &magic == b"GGUF";
            if is_gguf {
                Model::load_gguf(path)?
            } else {
                Model::load_packed(path, cache_dir)?
            }
        } else {
            (
                Model::load(path)?,
                std::fs::read_to_string(path.join("vocab.json"))?,
                std::fs::read_to_string(path.join("merges.txt"))?,
            )
        };
        model.compact_owned();
        let add_bos = model.cfg.arch == Arch::Llama;
        let mut tokenizer =
            Tokenizer::from_strings_with_limit(&vocab, &merges, model.cfg.vocab_size)?;
        if let Some(bos) = model.cfg.bos_token_id {
            tokenizer.bos = bos;
        }
        if let Some(eos) = model.cfg.eos_token_id {
            tokenizer.eos = eos;
        }
        let n_ctx = match ctx_limit {
            Some(n) if n > 0 => n.min(model.cfg.n_positions),
            _ => model.cfg.n_positions,
        };
        Ok(Self {
            model,
            tokenizer,
            add_bos,
            n_ctx,
            slot: Mutex::new(None),
        })
    }

    /// Tokenizes a prompt using the model's default BOS convention.
    pub fn tokenize_prompt(&self, text: &str, parse_special: bool) -> Vec<u32> {
        self.tokenizer
            .encode_options(text, self.add_bos, parse_special)
    }

    /// Clears the cached KV prefix and releases forward scratch buffers.
    pub fn clear_cache(&self) {
        if let Ok(mut guard) = self.slot.lock() {
            *guard = None;
        }
        model::release_scratch();
    }

    /// Runs completion generation and returns the full output.
    pub fn generate(
        &self,
        prompt_tokens: &[u32],
        params: &GenerateParams,
    ) -> io::Result<GenerateOutput> {
        self.generate_stream(prompt_tokens, params, |_| true)
    }

    /// Runs completion generation, invoking `on_chunk` for each validated UTF-8
    /// text chunk. Returning `false` from `on_chunk` cancels generation early.
    pub fn generate_stream<F>(
        &self,
        prompt_tokens: &[u32],
        params: &GenerateParams,
        mut on_chunk: F,
    ) -> io::Result<GenerateOutput>
    where
        F: FnMut(StreamChunk<'_>) -> bool,
    {
        if self.n_ctx == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "context size is zero",
            ));
        }

        // Validate token IDs and trim overly long prompts to fit `n_ctx` (keeping the tail
        // so the reading / immediate context at the end of a Zenz prompt is preserved).
        let vocab_size = self.model.cfg.vocab_size as u32;
        for &tok in prompt_tokens {
            if tok >= vocab_size {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("token ID {tok} out of range (vocab size {vocab_size})"),
                ));
            }
        }

        let (prompt_slice, truncated) = if prompt_tokens.len() > self.n_ctx {
            (&prompt_tokens[prompt_tokens.len() - self.n_ctx..], true)
        } else {
            (prompt_tokens, false)
        };

        // Empty prompt: evaluate BOS so logits are well-defined.
        let bos_fallback = [self.tokenizer.bos];
        let effective_prompt: &[u32] = if prompt_slice.is_empty() {
            &bos_fallback
        } else {
            prompt_slice
        };

        let mut slot_guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        let mut slot = if params.cache_prompt {
            slot_guard.take().unwrap_or_else(|| PrefixSlot {
                tokens: Vec::new(),
                kv: self.model.new_cache(),
            })
        } else {
            PrefixSlot {
                tokens: Vec::new(),
                kv: self.model.new_cache(),
            }
        };

        let prompt_start = Instant::now();

        // Reuse the longest matching prefix, leaving at least 1 token to evaluate
        // so we obtain fresh logits for the last prompt position.
        let mut common = slot
            .tokens
            .iter()
            .zip(effective_prompt.iter())
            .take_while(|(a, b)| a == b)
            .count();
        if common == effective_prompt.len() {
            common = common.saturating_sub(1);
        }

        slot.kv.truncate(common);
        slot.tokens.truncate(common);

        let to_eval = &effective_prompt[common..];
        let mut logits = self.model.forward(to_eval, &mut slot.kv, false);
        slot.tokens.extend_from_slice(to_eval);

        let prompt_ms = prompt_start.elapsed().as_secs_f64() * 1000.0;
        let tokens_cached = common;
        let tokens_evaluated = to_eval.len();

        let remaining_ctx = self.n_ctx.saturating_sub(slot.tokens.len());
        let max_predict = if params.n_predict < 0 {
            remaining_ctx
        } else {
            (params.n_predict as usize).min(remaining_ctx)
        };

        let mut rng = match params.seed {
            Some(seed) => Rng::from_seed(seed),
            None => Rng::from_entropy(),
        };

        let stops: Vec<&str> = params
            .stop
            .iter()
            .map(String::as_str)
            .filter(|s| !s.is_empty())
            .collect();
        let mut stream_buf = StreamBuffer::new(&stops);

        let mut generated_tokens = Vec::with_capacity(max_predict.min(256));
        let mut completion_probabilities = Vec::new();
        let mut stopped_eos = false;
        let mut stopped_limit = false;
        let mut stopped_word = false;
        let mut stopping_word = String::new();
        let mut cancelled = false;

        let predict_start = Instant::now();

        for step in 0..max_predict {
            let (tok, top_raw) = sampler::sample_token(
                &logits,
                &slot.tokens,
                &params.sampler,
                &mut rng,
                params.n_probs,
            );

            let probs_entry = if params.n_probs > 0 {
                let top = top_raw
                    .into_iter()
                    .map(|tp| {
                        let s = String::from_utf8_lossy(self.tokenizer.token_bytes(tp.id))
                            .into_owned();
                        (tp.id, s, tp.prob)
                    })
                    .collect();
                let tok_str =
                    String::from_utf8_lossy(self.tokenizer.token_bytes(tok)).into_owned();
                Some(GeneratedTokenProbs {
                    id: tok,
                    token: tok_str,
                    top,
                })
            } else {
                None
            };

            if !params.ignore_eos && tok == self.tokenizer.eos {
                stopped_eos = true;
                break;
            }

            generated_tokens.push(tok);
            let piece = self.tokenizer.token_bytes(tok);
            let matched = stream_buf.push_bytes(piece);

            if let Some(probs) = probs_entry {
                completion_probabilities.push(probs);
            }
            let last_probs = completion_probabilities.last();

            if let Some(stop_str) = matched {
                let emit = stream_buf.take_pending_emit();
                if !emit.is_empty() {
                    let _ = on_chunk(StreamChunk {
                        content: &emit,
                        token: tok,
                        probs: last_probs,
                    });
                }
                stopped_word = true;
                stopping_word = stop_str.to_string();
                break;
            }

            let emit = stream_buf.take_safe_emit();
            if !emit.is_empty()
                && !on_chunk(StreamChunk {
                    content: &emit,
                    token: tok,
                    probs: last_probs,
                })
            {
                cancelled = true;
                break;
            }

            if step + 1 == max_predict {
                stopped_limit = true;
                break;
            }

            logits = self.model.forward(&[tok], &mut slot.kv, false);
            slot.tokens.push(tok);
        }

        if !stopped_word && !cancelled {
            let tail = stream_buf.finish();
            if !tail.is_empty() {
                let last_tok = generated_tokens.last().copied().unwrap_or(self.tokenizer.eos);
                let _ = on_chunk(StreamChunk {
                    content: &tail,
                    token: last_tok,
                    probs: None,
                });
            }
        }

        if max_predict == 0 && params.n_predict != 0 {
            stopped_limit = true;
        }

        let predicted_ms = predict_start.elapsed().as_secs_f64() * 1000.0;

        if params.cache_prompt {
            *slot_guard = Some(slot);
        }

        Ok(GenerateOutput {
            content: stream_buf.into_full_text(),
            tokens_predicted: generated_tokens.len(),
            tokens: generated_tokens,
            tokens_evaluated,
            tokens_cached,
            stopped_eos,
            stopped_limit,
            stopped_word,
            stopping_word,
            truncated,
            prompt_ms,
            predicted_ms,
            completion_probabilities,
        })
    }
}

/// Buffers raw token bytes into valid UTF-8 text while holding back any trailing
/// bytes that could still complete a configured stop string.
struct StreamBuffer<'a> {
    stops: &'a [&'a str],
    holdback: usize,
    raw: Vec<u8>,
    text: String,
    emitted_len: usize,
}

impl<'a> StreamBuffer<'a> {
    fn new(stops: &'a [&'a str]) -> Self {
        let holdback = stops
            .iter()
            .map(|s| s.len().saturating_sub(1))
            .max()
            .unwrap_or(0);
        Self {
            stops,
            holdback,
            raw: Vec::new(),
            text: String::new(),
            emitted_len: 0,
        }
    }

    /// Appends raw token bytes, decodes any newly complete UTF-8 prefix, and
    /// checks whether any stop string matched. If matched, trims `text` to the
    /// earliest match position and returns the matched stop string.
    fn push_bytes(&mut self, bytes: &[u8]) -> Option<&'a str> {
        self.raw.extend_from_slice(bytes);
        self.flush_valid_utf8(false);
        self.find_and_trim_stop()
    }

    fn flush_valid_utf8(&mut self, force: bool) {
        if self.raw.is_empty() {
            return;
        }
        match std::str::from_utf8(&self.raw) {
            Ok(s) => {
                self.text.push_str(s);
                self.raw.clear();
            }
            Err(err) => {
                let valid = err.valid_up_to();
                if valid > 0 {
                    // SAFETY: `valid_up_to()` guarantees valid UTF-8.
                    let prefix = std::str::from_utf8(&self.raw[..valid]).unwrap();
                    self.text.push_str(prefix);
                    self.raw.drain(..valid);
                }
                if let Some(bad_len) = err.error_len() {
                    // Truly invalid UTF-8 byte sequence: replace and continue.
                    self.text.push('\u{FFFD}');
                    self.raw.drain(..bad_len);
                    self.flush_valid_utf8(force);
                } else if force && !self.raw.is_empty() {
                    // Truncated UTF-8 sequence at EOF.
                    self.text.push('\u{FFFD}');
                    self.raw.clear();
                }
            }
        }
    }

    fn find_and_trim_stop(&mut self) -> Option<&'a str> {
        if self.stops.is_empty() {
            return None;
        }
        let mut earliest: Option<(usize, &'a str)> = None;
        for &stop in self.stops {
            if let Some(pos) = self.text.find(stop) {
                if earliest.is_none_or(|(best, _)| pos < best) {
                    earliest = Some((pos, stop));
                }
            }
        }
        if let Some((pos, stop)) = earliest {
            self.text.truncate(pos);
            if self.emitted_len > pos {
                self.emitted_len = pos;
            }
            Some(stop)
        } else {
            None
        }
    }

    /// Returns any newly safe-to-emit substring (leaving at least `holdback`
    /// bytes buffered so a stop string is never partially streamed).
    fn take_safe_emit(&mut self) -> String {
        if self.text.len() <= self.emitted_len + self.holdback {
            return String::new();
        }
        let mut target = self.text.len() - self.holdback;
        while target > self.emitted_len && !self.text.is_char_boundary(target) {
            target -= 1;
        }
        if target <= self.emitted_len {
            return String::new();
        }
        let out = self.text[self.emitted_len..target].to_string();
        self.emitted_len = target;
        out
    }

    /// Emits everything remaining in `text` (used right after a stop match).
    fn take_pending_emit(&mut self) -> String {
        if self.emitted_len >= self.text.len() {
            return String::new();
        }
        let out = self.text[self.emitted_len..].to_string();
        self.emitted_len = self.text.len();
        out
    }

    /// Flushes any trailing incomplete UTF-8 bytes and returns the final chunk.
    fn finish(&mut self) -> String {
        self.flush_valid_utf8(true);
        self.take_pending_emit()
    }

    fn into_full_text(self) -> String {
        self.text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_buffer_reassembles_split_utf8_kanji() {
        let mut buf = StreamBuffer::new(&[]);
        let kanji = "漢字".as_bytes(); // 6 bytes: [e6 bc a2, e5 ad 97]
        assert!(buf.push_bytes(&kanji[..2]).is_none());
        assert_eq!(buf.take_safe_emit(), "");
        assert!(buf.push_bytes(&kanji[2..4]).is_none());
        assert_eq!(buf.take_safe_emit(), "漢");
        assert!(buf.push_bytes(&kanji[4..]).is_none());
        assert_eq!(buf.take_safe_emit(), "字");
        assert_eq!(buf.finish(), "");
        assert_eq!(buf.into_full_text(), "漢字");
    }

    #[test]
    fn stream_buffer_holds_back_and_trims_stop_string() {
        let stops = ["\nEND", "</s>"];
        let mut buf = StreamBuffer::new(&stops);
        let mut streamed = String::new();

        assert!(buf.push_bytes("こんにちは\n".as_bytes()).is_none());
        streamed.push_str(&buf.take_safe_emit());
        assert!(!streamed.contains('\n'));

        assert!(buf.push_bytes("EN".as_bytes()).is_none());
        streamed.push_str(&buf.take_safe_emit());
        assert!(!streamed.contains("EN"));

        assert_eq!(buf.push_bytes("Dあと".as_bytes()), Some("\nEND"));
        streamed.push_str(&buf.take_pending_emit());

        assert_eq!(streamed, "こんにちは");
        assert_eq!(buf.into_full_text(), "こんにちは");
    }
}
