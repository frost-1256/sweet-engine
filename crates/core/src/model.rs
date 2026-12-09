//! GPT-2 forward pass with a KV cache, loading HF safetensors (F32/BF16/F16).

use std::sync::{Arc, Mutex};

use crate::kernels::quantized::matmul_weight_prequantized_blocks;
use crate::kernels::{
    GROUP, Q8_0Matrix, Q8Matrix, QuantizedRows, WeightMatrix, apply_rope_interleaved_f32,
    argmax_with_max_f32, attention_row_f32, attention_row_gqa_f32, log_normalizer_f32,
    log_sum_exp_with_max_f32, matmul_weight_prequantized,
};

mod gguf;
mod q8cache;
mod weights;

pub(crate) use weights::f16_to_f32;

#[derive(Default)]
struct ForwardScratch {
    x: Vec<f32>,
    qkv: Vec<f32>,
    att: Vec<f32>,
    ff: Vec<f32>,
    scores: Vec<f32>,
    logits: Vec<f32>,
    act: QuantizedRows,
    anc_data: Vec<usize>,
    anc_ranges: Vec<(usize, usize)>,
}

impl ForwardScratch {
    fn trim(&mut self, e: usize, fc_out: usize, vsz: usize) {
        let trim_buf = |buf: &mut Vec<f32>, cap: usize| {
            if buf.capacity() > cap {
                buf.clear();
                buf.shrink_to(cap);
            }
        };
        let row_cap = 128 * e;
        trim_buf(&mut self.x, row_cap);
        trim_buf(&mut self.att, row_cap);
        trim_buf(&mut self.qkv, 128 * 3 * e);
        trim_buf(&mut self.ff, 128 * fc_out);
        trim_buf(&mut self.logits, 128 * vsz);
        if e == 0 {
            self.act.trim(0, 0);
        } else {
            self.act.trim(128 * fc_out, 128 * (fc_out / GROUP).max(1));
        }
        if self.anc_data.capacity() > 4096 {
            self.anc_data.clear();
            self.anc_data.shrink_to(4096);
        }
        let anc_cap = if e == 0 { 0 } else { 256 };
        if self.anc_ranges.capacity() > anc_cap {
            self.anc_ranges.clear();
            self.anc_ranges.shrink_to(anc_cap);
        }
        let score_cap = if e == 0 { 0 } else { 512 };
        trim_buf(&mut self.scores, score_cap);
    }
}

/// Keep initialized scratch between calls with differently sized batches.
fn scratch_prefix(buffer: &mut Vec<f32>, len: usize) -> &mut [f32] {
    if buffer.len() < len {
        buffer.resize(len, 0.0);
    }
    &mut buffer[..len]
}

/// Shared single-slot scratch buffer: avoids retaining one multi-megabyte
/// scratch buffer per Rayon worker thread in long-running IME processes.
static FORWARD_SCRATCH: Mutex<Option<ForwardScratch>> = Mutex::new(None);

/// Frees the shared scratch buffers unless a forward pass holds them.
pub(crate) fn release_scratch() {
    if let Ok(mut slot) = FORWARD_SCRATCH.try_lock() {
        *slot = None;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Arch {
    #[default]
    Gpt2,
    Llama,
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub arch: Arch,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub n_positions: usize,
    pub vocab_size: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
}

impl Config {
    pub fn kv_dim(&self) -> usize {
        self.n_kv_head * (self.n_embd / self.n_head)
    }

    pub fn qkv_dim(&self) -> usize {
        self.n_embd + 2 * self.kv_dim()
    }

    pub fn fc_out_dim(&self) -> usize {
        match self.arch {
            Arch::Gpt2 => self.n_ff,
            Arch::Llama => 2 * self.n_ff,
        }
    }
}

type R = std::ops::Range<usize>;

/// Weight ranges of one transformer block inside the flat parameter buffer.
#[derive(Clone)]
struct Layer {
    ln1_w: R,
    ln1_b: R,
    attn_w: R, // [E, 3E]
    attn_b: R,
    proj_w: R, // [E, E]
    proj_b: R,
    ln2_w: R,
    ln2_b: R,
    fc_w: R, // [E, 4E]
    fc_b: R,
    fc2_w: R, // [4E, E]
    fc2_b: R,
}

struct LayerView<'a> {
    ln1_w: &'a [f32],
    ln1_b: &'a [f32],
    attn_b: &'a [f32],
    proj_b: &'a [f32],
    ln2_w: &'a [f32],
    ln2_b: &'a [f32],
    fc_b: &'a [f32],
    fc2_b: &'a [f32],
}

/// Flat parameter storage: owned (from safetensors) or memory-mapped from a
/// packed `.swz` file, which lets every process share one copy.
enum Store {
    Owned(Vec<f32>),
    Mapped {
        map: Arc<memmap2::Mmap>,
        offset: usize,
        len: usize,
    },
}

impl Store {
    fn data(&self) -> &[f32] {
        match self {
            Store::Owned(v) => v,
            Store::Mapped { map, offset, len } => {
                if *len == 0 {
                    return &[];
                }
                let bytes = &map[*offset..*offset + *len * 4];
                // SAFETY: offset is 64-byte aligned within a page-aligned
                // mapping and the length was validated at load time.
                unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, *len) }
            }
        }
    }
}

enum EmbeddingTable {
    F32(R),
    Q8_0(Q8_0Matrix),
}

struct WeightLayer {
    attn_w: WeightMatrix,
    proj_w: WeightMatrix,
    fc_w: WeightMatrix,
    fc2_w: WeightMatrix,
}

pub struct Model {
    pub cfg: Config,
    store: Store,
    wte: EmbeddingTable, // [V, E]
    wte_t: R,            // [E, V] for F32 LM head (empty when natively quantized)
    wte_t_w: WeightMatrix,
    wpe: R, // [P, E]
    layers: Vec<Layer>,
    weight_layers: Vec<WeightLayer>,
    lnf_w: R,
    lnf_b: R,
}

/// Per-sequence key/value cache.
#[derive(Clone)]
pub struct KvCache {
    k: Vec<Vec<f32>>, // per layer, [len, E]
    v: Vec<Vec<f32>>,
    pub len: usize,
}

impl KvCache {
    pub fn truncate(&mut self, len: usize) {
        let e = if self.len == 0 { 0 } else { self.k[0].len() / self.len };
        for l in 0..self.k.len() {
            self.k[l].truncate(len * e);
            self.v[l].truncate(len * e);
        }
        self.len = len.min(self.len);
    }

    pub fn trim_to(&mut self, max_elems: usize) {
        for buf in self.k.iter_mut().chain(self.v.iter_mut()) {
            let cap = max_elems.max(buf.len());
            if buf.capacity() > cap * 2 {
                buf.shrink_to(cap);
            }
        }
    }
}

#[cfg(test)]
fn gelu_new(v: &mut [f32]) {
    crate::kernels::gelu_f32(v);
}

impl Model {
    /// Shapes `(k, n)` of the quantized matrices, in the order `quantize`
    /// returns them: the LM head, then the attention, projection and two
    /// feed-forward matrices of each layer.
    fn q8_shapes(cfg: &Config) -> Vec<(usize, usize)> {
        let e = cfg.n_embd;
        let qkv_dim = cfg.qkv_dim();
        let fc_out = cfg.fc_out_dim();
        let mut shapes = vec![(e, cfg.vocab_size)];
        for _ in 0..cfg.n_layer {
            shapes.extend([(e, qkv_dim), (e, e), (e, fc_out), (cfg.n_ff, e)]);
        }
        shapes
    }

    fn quantize(cfg: &Config, d: &[f32], wte_t: &R, layers: &[Layer]) -> Vec<Q8Matrix> {
        let ranges = std::iter::once(wte_t)
            .chain(layers.iter().flat_map(|l| [&l.attn_w, &l.proj_w, &l.fc_w, &l.fc2_w]));
        ranges
            .zip(Self::q8_shapes(cfg))
            .map(|(r, (k, n))| Q8Matrix::from_f32(&d[r.clone()], k, n))
            .collect()
    }

    fn build_q8(
        cfg: Config,
        store: Store,
        wte: R,
        wte_t: R,
        wpe: R,
        layers: Vec<Layer>,
        lnf_w: R,
        lnf_b: R,
        q8: Option<Vec<Q8Matrix>>,
    ) -> Self {
        let q8 = q8.unwrap_or_else(|| Self::quantize(&cfg, store.data(), &wte_t, &layers));
        let weights: Vec<WeightMatrix> = q8.into_iter().map(WeightMatrix::Q8).collect();
        Self::build_weights(
            cfg,
            store,
            EmbeddingTable::F32(wte),
            wte_t,
            wpe,
            layers,
            lnf_w,
            lnf_b,
            weights,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_weights(
        cfg: Config,
        store: Store,
        wte: EmbeddingTable,
        wte_t: R,
        wpe: R,
        layers: Vec<Layer>,
        lnf_w: R,
        lnf_b: R,
        weights: Vec<WeightMatrix>,
    ) -> Self {
        let mut weights = weights.into_iter();
        let mut next = || weights.next().expect("one weight matrix per shape");
        let wte_t_w = next();
        let weight_layers: Vec<WeightLayer> = layers
            .iter()
            .map(|_| WeightLayer {
                attn_w: next(),
                proj_w: next(),
                fc_w: next(),
                fc2_w: next(),
            })
            .collect();
        Self {
            cfg,
            store,
            wte,
            wte_t,
            wte_t_w,
            wpe,
            layers,
            weight_layers,
            lnf_w,
            lnf_b,
        }
    }

    fn view<'a>(&'a self, d: &'a [f32], l: &Layer) -> LayerView<'a> {
        LayerView {
            ln1_w: &d[l.ln1_w.clone()],
            ln1_b: &d[l.ln1_b.clone()],
            attn_b: &d[l.attn_b.clone()],
            proj_b: &d[l.proj_b.clone()],
            ln2_w: &d[l.ln2_w.clone()],
            ln2_b: &d[l.ln2_b.clone()],
            fc_b: &d[l.fc_b.clone()],
            fc2_b: &d[l.fc2_b.clone()],
        }
    }

    /// Releases the f32 weight matrices from an owned parameter store after
    /// INT8 quantization, keeping only the embeddings, LayerNorm parameters,
    /// and biases needed at inference time. Does nothing for memory-mapped
    /// stores.
    pub(crate) fn compact_owned(&mut self) {
        let Store::Owned(old) = &self.store else {
            return;
        };
        let wte_len = match &self.wte {
            EmbeddingTable::F32(r) => r.len(),
            EmbeddingTable::Q8_0(_) => 0,
        };
        let total = wte_len
            + self.wpe.len()
            + self.lnf_w.len()
            + self.lnf_b.len()
            + self
                .layers
                .iter()
                .map(|l| {
                    l.ln1_w.len()
                        + l.ln1_b.len()
                        + l.attn_b.len()
                        + l.proj_b.len()
                        + l.ln2_w.len()
                        + l.ln2_b.len()
                        + l.fc_b.len()
                        + l.fc2_b.len()
                })
                .sum::<usize>();
        if total >= old.len() {
            return;
        }
        let mut compact = Vec::with_capacity(total);
        let mut take = |r: &mut R| {
            let start = compact.len();
            compact.extend_from_slice(&old[r.clone()]);
            *r = start..compact.len();
        };
        if let EmbeddingTable::F32(r) = &mut self.wte {
            take(r);
        }
        self.wte_t = 0..0;
        take(&mut self.wpe);
        for l in &mut self.layers {
            take(&mut l.ln1_w);
            take(&mut l.ln1_b);
            l.attn_w = 0..0;
            take(&mut l.attn_b);
            l.proj_w = 0..0;
            take(&mut l.proj_b);
            take(&mut l.ln2_w);
            take(&mut l.ln2_b);
            l.fc_w = 0..0;
            take(&mut l.fc_b);
            l.fc2_w = 0..0;
            take(&mut l.fc2_b);
        }
        take(&mut self.lnf_w);
        take(&mut self.lnf_b);
        self.store = Store::Owned(compact);
    }

    pub fn new_cache(&self) -> KvCache {
        KvCache { k: vec![Vec::new(); self.cfg.n_layer], v: vec![Vec::new(); self.cfg.n_layer], len: 0 }
    }

    /// Runs `tokens` after the cached prefix and appends them to the cache.
    /// Returns logits for every position (`want_all`) or only the last one.
    pub fn forward(&self, tokens: &[u32], cache: &mut KvCache, want_all: bool) -> Vec<f32> {
        self.forward_with(tokens, cache, want_all, |logits| logits.to_vec())
    }

    /// Consumes logits directly from the reusable forward scratch buffer.
    pub(crate) fn forward_with<T: Send>(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        want_all: bool,
        consume: impl FnOnce(&[f32]) -> T + Send,
    ) -> T {
        let from = if want_all { 0 } else { tokens.len().saturating_sub(1) };
        self.forward_with_from(tokens, cache, from, consume)
    }

    /// Like [`Self::forward_with`], computing logits only from `logits_from` on.
    pub(crate) fn forward_with_from<T: Send>(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        logits_from: usize,
        consume: impl FnOnce(&[f32]) -> T + Send,
    ) -> T {
        if crate::kernels::pool().current_thread_index().is_some() {
            self.forward_impl(tokens, None, cache, tokens.len(), logits_from, consume)
        } else {
            let cancel = crate::cancel::current();
            crate::kernels::pool().install(|| {
                in_pool_with(cancel, || {
                    self.forward_impl(tokens, None, cache, tokens.len(), logits_from, consume)
                })
            })
        }
    }

    /// Tree attention: evaluates a whole token trie in one pass. `parents[i]`
    /// is the index (within `tokens`) of node i's parent, or `None` when it
    /// directly follows the cached prefix. Parents must precede children.
    /// The cache is left unchanged. Returns logits `[tokens.len() - logits_from, V]`
    /// for the nodes from index `logits_from` on.
    pub fn forward_tree(&self, tokens: &[u32], parents: &[Option<usize>], cache: &mut KvCache, logits_from: usize) -> Vec<f32> {
        self.forward_tree_with(tokens, parents, cache, logits_from, |logits| logits.to_vec())
    }

    /// Like [`Self::forward_tree`], but borrows the reusable scratch logits
    /// slice directly inside `f` without allocating a fresh `[rows, V]` buffer.
    pub(crate) fn forward_tree_with<T: Send>(
        &self,
        tokens: &[u32],
        parents: &[Option<usize>],
        cache: &mut KvCache,
        logits_from: usize,
        f: impl FnOnce(&[f32]) -> T + Send,
    ) -> T {
        self.forward_tree_caching_with(tokens, parents, cache, 0, logits_from, f)
    }

    /// Like [`Self::forward_tree_with`], and also appends the linear prefix
    /// `tokens[..save_kv_prefix]` to `cache` in the same pass so subsequent
    /// incremental prompts can reuse its K/V states without recomputing them.
    pub(crate) fn forward_tree_caching_with<T: Send>(
        &self,
        tokens: &[u32],
        parents: &[Option<usize>],
        cache: &mut KvCache,
        save_kv_prefix: usize,
        logits_from: usize,
        f: impl FnOnce(&[f32]) -> T + Send,
    ) -> T {
        // Keep the layer work on the same workers as the matrix products.
        let cancel = crate::cancel::current();
        crate::kernels::pool().install(|| {
            in_pool_with(cancel, || {
                self.forward_impl(tokens, Some(parents), cache, save_kv_prefix, logits_from, f)
            })
        })
    }

    fn forward_impl<T>(
        &self,
        tokens: &[u32],
        parents: Option<&[Option<usize>]>,
        cache: &mut KvCache,
        save_kv_prefix: usize,
        logits_from: usize,
        consume: impl FnOnce(&[f32]) -> T,
    ) -> T {
        let Config {
            arch,
            n_embd: e,
            n_head: nh,
            n_kv_head: nkv,
            n_ff,
            eps,
            vocab_size: vsz,
            rope_theta,
            rope_dim,
            ..
        } = self.cfg;
        let is_llama = arch == Arch::Llama;
        let kv_dim = self.cfg.kv_dim();
        let qkv_dim = self.cfg.qkv_dim();
        let fc_out = self.cfg.fc_out_dim();
        let t = tokens.len();
        if t == 0 {
            return consume(&[]);
        }
        let mut cancelled = false;
        let past = cache.len;
        let hd = e / nh;
        let scale = 1.0 / (hd as f32).sqrt();
        let d = self.store.data();
        let wpe = &d[self.wpe.clone()];
        let rows = t - logits_from.min(t - 1);
        // Take scratch out of the shared slot for the duration of this call.
        let mut scratch = FORWARD_SCRATCH
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_default();
        let out_val = {
            let ForwardScratch {
                x,
                qkv,
                att,
                ff,
                scores,
                logits,
                act,
                anc_data,
                anc_ranges,
            } = &mut scratch;
            // Flat ancestor chains (root..=self) within the batch.
            anc_data.clear();
            anc_ranges.clear();
            anc_ranges.reserve(t);
            let mut max_depth = 0usize;
            for i in 0..t {
                let mut start = anc_data.len();
                if let Some(p) = parents.map_or_else(|| i.checked_sub(1), |parents| parents[i]) {
                    assert!(p < i, "parent must precede child");
                    let (ps, pe) = anc_ranges[p];
                    // Extend the previous path in place when its range reaches
                    // the end of the buffer. Earlier ranges remain valid.
                    if pe == start {
                        start = ps;
                    } else {
                        anc_data.extend_from_within(ps..pe);
                    }
                }
                anc_data.push(i);
                let end = anc_data.len();
                max_depth = max_depth.max(end - start);
                anc_ranges.push((start, end));
            }
            let max_ctx = past + max_depth;
            let x = scratch_prefix(x, t * e);
            let qkv = scratch_prefix(qkv, t * qkv_dim);
            let att = scratch_prefix(att, t * e);
            let ff = scratch_prefix(ff, t * fc_out);
            let scores = scratch_prefix(scores, max_ctx);
            let logits = scratch_prefix(logits, rows * vsz);
            for (i, &tok) in tokens.iter().enumerate() {
                let xr = &mut x[i * e..][..e];
                match &self.wte {
                    EmbeddingTable::F32(r) => {
                        let wte = &d[r.clone()];
                        let te = &wte[tok as usize * e..][..e];
                        if is_llama {
                            xr.copy_from_slice(te);
                        } else {
                            let (as_, ae) = anc_ranges[i];
                            let pos = (past + (ae - as_) - 1).min(self.cfg.n_positions - 1);
                            let pe = &wpe[pos * e..][..e];
                            for j in 0..e {
                                xr[j] = te[j] + pe[j];
                            }
                        }
                    }
                    EmbeddingTable::Q8_0(mat) => {
                        if is_llama {
                            mat.dequantize_row(tok as usize, xr);
                        } else {
                            let (as_, ae) = anc_ranges[i];
                            let pos = (past + (ae - as_) - 1).min(self.cfg.n_positions - 1);
                            let pe = &wpe[pos * e..][..e];
                            mat.dequantize_row_add(tok as usize, pe, xr);
                        }
                    }
                }
            }
            for (li, (lr, ql)) in self.layers.iter().zip(&self.weight_layers).enumerate() {
                // Obsolete work stops between layers. The caller discards
                // the logits and the cache.
                if crate::cancel::is_cancelled() {
                    cancelled = true;
                    break;
                }
                let l = self.view(d, lr);
                // All rows supply keys and values. In the final layer, only
                // the rows whose logits are requested need queries, attention
                // output, and the feed-forward network.
                let start = if li + 1 == self.layers.len() {
                    t - rows
                } else {
                    0
                };
                let active = t - start;
                if start > 0 && e.is_multiple_of(16) && qkv_dim.is_multiple_of(16) {
                    let q_blocks = e / 16;
                    let total_blocks = qkv_dim / 16;
                    let attn_bias = (!is_llama).then_some(l.attn_b);
                    if is_llama {
                        act.quantize_rms_norm(x, l.ln1_w, eps, t, e);
                    } else {
                        act.quantize_layer_norm(x, l.ln1_w, l.ln1_b, eps, t, e);
                    }
                    // Compute K and V for all rows in a single pass over the K/V weights.
                    matmul_weight_prequantized_blocks(
                        act,
                        &ql.attn_w,
                        attn_bias,
                        qkv,
                        t,
                        q_blocks,
                        total_blocks,
                        false,
                    );
                    if is_llama {
                        act.quantize_rms_norm(&x[start * e..], l.ln1_w, eps, active, e);
                    } else {
                        act.quantize_layer_norm(&x[start * e..], l.ln1_w, l.ln1_b, eps, active, e);
                    }
                    // Compute Q only for the active rows whose logits are requested.
                    matmul_weight_prequantized_blocks(
                        act,
                        &ql.attn_w,
                        attn_bias,
                        &mut qkv[start * qkv_dim..],
                        active,
                        0,
                        q_blocks,
                        false,
                    );
                } else if is_llama {
                    act.quantize_rms_norm(x, l.ln1_w, eps, t, e);
                    matmul_weight_prequantized(act, &ql.attn_w, None, qkv, t, false);
                } else {
                    act.quantize_layer_norm(x, l.ln1_w, l.ln1_b, eps, t, e);
                    matmul_weight_prequantized(act, &ql.attn_w, Some(l.attn_b), qkv, t, false);
                }
                if is_llama {
                    for i in 0..t {
                        let (as_, ae) = anc_ranges[i];
                        let pos = past + (ae - as_) - 1;
                        let row = &mut qkv[i * qkv_dim..(i + 1) * qkv_dim];
                        let (q_slice, kv_slice) = row.split_at_mut(e);
                        if i >= start {
                            apply_rope_interleaved_f32(q_slice, nh, hd, rope_dim, pos, rope_theta);
                        }
                        apply_rope_interleaved_f32(
                            &mut kv_slice[..kv_dim],
                            nkv,
                            hd,
                            rope_dim,
                            pos,
                            rope_theta,
                        );
                    }
                }
                let att = &mut att[..active * e];
                {
                    let kc = &cache.k[li];
                    let vc = &cache.v[li];
                    let anc_data_ref: &[usize] = anc_data;
                    let anc_ranges_ref: &[(usize, usize)] = anc_ranges;
                    let run_row = |i: usize, att_row: &mut [f32], row_scores: &mut [f32]| {
                        let (as_, ae) = anc_ranges_ref[i];
                        if nkv == nh {
                            attention_row_f32(
                                qkv,
                                kc,
                                vc,
                                &anc_data_ref[as_..ae],
                                past,
                                e,
                                nh,
                                hd,
                                scale,
                                i,
                                att_row,
                                row_scores,
                            );
                        } else {
                            attention_row_gqa_f32(
                                qkv,
                                kc,
                                vc,
                                &anc_data_ref[as_..ae],
                                past,
                                e,
                                nh,
                                nkv,
                                hd,
                                scale,
                                i,
                                att_row,
                                row_scores,
                            );
                        }
                    };
                    if active >= 8 && active * max_ctx >= 256 {
                        use rayon::prelude::*;
                        if max_ctx <= 256 {
                            att.par_chunks_exact_mut(e)
                                .enumerate()
                                .for_each(|(i, att_row)| {
                                    let mut row_scores = [0f32; 256];
                                    run_row(start + i, att_row, &mut row_scores[..max_ctx]);
                                });
                        } else {
                            att.par_chunks_exact_mut(e)
                                .enumerate()
                                .for_each_init(
                                    || vec![0f32; max_ctx],
                                    |row_scores, (i, att_row)| {
                                        run_row(start + i, att_row, row_scores)
                                    },
                                );
                        }
                    } else {
                        for (i, att_row) in att.chunks_exact_mut(e).enumerate() {
                            run_row(start + i, att_row, scores);
                        }
                    }
                }
                let save_n = save_kv_prefix.min(t);
                if save_n > 0 {
                    cache.k[li].reserve(save_n * kv_dim);
                    cache.v[li].reserve(save_n * kv_dim);
                    for i in 0..save_n {
                        cache.k[li].extend_from_slice(&qkv[i * qkv_dim + e..i * qkv_dim + e + kv_dim]);
                        cache.v[li].extend_from_slice(
                            &qkv[i * qkv_dim + e + kv_dim..i * qkv_dim + e + 2 * kv_dim],
                        );
                    }
                }
                let x = &mut x[start * e..];
                let ff = &mut ff[..active * fc_out];
                act.quantize(att, active, e);
                if is_llama {
                    matmul_weight_prequantized(act, &ql.proj_w, None, x, active, true);
                    act.quantize_rms_norm(x, l.ln2_w, eps, active, e);
                    matmul_weight_prequantized(act, &ql.fc_w, None, ff, active, false);
                    act.quantize_swiglu(ff, active, n_ff);
                    matmul_weight_prequantized(act, &ql.fc2_w, None, x, active, true);
                } else {
                    matmul_weight_prequantized(act, &ql.proj_w, Some(l.proj_b), x, active, true);
                    act.quantize_layer_norm(x, l.ln2_w, l.ln2_b, eps, active, e);
                    matmul_weight_prequantized(act, &ql.fc_w, Some(l.fc_b), ff, active, false);
                    act.quantize_gelu(ff, active, n_ff);
                    matmul_weight_prequantized(act, &ql.fc2_w, Some(l.fc2_b), x, active, true);
                }
            }
            if cancelled {
                // Earlier layers already appended their K/V rows. Restore the
                // cache to the state before this call so a retry does not
                // read those abandoned rows as committed history.
                for layer in 0..cache.k.len() {
                    cache.k[layer].truncate(past * kv_dim);
                    cache.v[layer].truncate(past * kv_dim);
                }
            } else {
                let src = &x[(t - rows) * e..];
                if is_llama {
                    act.quantize_rms_norm(src, &d[self.lnf_w.clone()], eps, rows, e);
                } else {
                    act.quantize_layer_norm(
                        src,
                        &d[self.lnf_w.clone()],
                        &d[self.lnf_b.clone()],
                        eps,
                        rows,
                        e,
                    );
                }
                matmul_weight_prequantized(act, &self.wte_t_w, None, logits, rows, false);
            }
            consume(logits)
        };
        // Keep steady-state memory bounded after unusually large batches,
        // and release scratch buffers immediately under memory pressure.
        if crate::system_load::state().high_memory {
            scratch.trim(0, 0, 0);
        } else {
            scratch.trim(e, fc_out, vsz);
        }
        let mut slot = FORWARD_SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(scratch);
        }
        let save_n = save_kv_prefix.min(t);
        if save_n > 0 && !cancelled {
            cache.len = past + save_n;
        }
        out_val
    }
}

/// Runs `f` on a pool worker with the caller's cancellation flag, or with
/// none. The worker may be waiting inside other, cancelled work, whose flag
/// must not apply to `f`.
pub(crate) fn in_pool_with<T>(
    cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    f: impl FnOnce() -> T,
) -> T {
    crate::cancel::with_current(cancel, f)
}

/// log-softmax value of `idx` within `logits`.
pub fn log_prob(logits: &[f32], idx: usize) -> f32 {
    let (mx, log_sum) = log_normalizer(logits);
    logits[idx] - mx - log_sum
}

pub(crate) fn log_normalizer(logits: &[f32]) -> (f32, f32) {
    log_normalizer_f32(logits)
}

pub fn argmax(logits: &[f32]) -> usize {
    argmax_with_max_f32(logits).0
}

pub fn argmax_with_max(logits: &[f32]) -> (usize, f32) {
    argmax_with_max_f32(logits)
}

pub fn log_prob_at_max(logits: &[f32], max_val: f32) -> f32 {
    -log_sum_exp_with_max_f32(logits, max_val)
}

#[cfg(test)]
mod tests {
    use super::gelu_new;

    #[test]
    fn sigmoid_gelu_matches_tanh_form() {
        let inputs = [
            -12.0f32, -6.0, -3.0, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0, 6.0, 12.0,
        ];
        let mut actual = inputs;
        gelu_new(&mut actual);
        for (x, result) in inputs.into_iter().zip(actual) {
            let expected = 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh());
            assert!(
                (result - expected).abs() < 1e-6,
                "{x}: {result} vs {expected}"
            );
        }
    }
}
