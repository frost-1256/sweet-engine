//! Native GGML `Q4_K`, `Q5_K`, and `Q6_K` weight matrices and SIMD matmul
//! kernels (`AVX2+FMA+F16C`, `AArch64 dotprod`, and scalar fallback).
//!
//! Because `QuantizedRows` already quantizes activations into 32-element `i8`
//! groups (`GROUP == 32`), each 256-element K-quant super-block aligns cleanly
//! with 8 activation groups so inner loops run in integer SIMD without
//! dequantizing weights to `f32`.

use std::sync::Arc;

use super::quantized::{RawBytes, dispatch_cols};
use super::{GROUP, QuantizedRows};
use crate::model::f16_to_f32;

/// Number of weights per GGML K-quant super-block (`Q4_K`, `Q5_K`, `Q6_K`).
pub const QK_K: usize = 256;
pub const Q4_K_BLOCK_BYTES: usize = 144;
pub const Q5_K_BLOCK_BYTES: usize = 176;
pub const Q6_K_BLOCK_BYTES: usize = 210;

macro_rules! define_kquant_matrix {
    ($name:ident, $block_bytes:expr, $doc:expr) => {
        #[doc = $doc]
        #[derive(Clone)]
        pub struct $name {
            k: usize,
            n: usize,
            row_bytes: usize,
            data: RawBytes,
        }

        impl $name {
            pub fn k(&self) -> usize {
                self.k
            }

            pub fn n(&self) -> usize {
                self.n
            }

            pub fn bytes(&self) -> &[u8] {
                self.data.as_slice()
            }

            pub fn expected_bytes(k: usize, n: usize) -> Option<usize> {
                if k == 0 || !k.is_multiple_of(QK_K) {
                    return None;
                }
                (k / QK_K).checked_mul($block_bytes)?.checked_mul(n)
            }

            pub(crate) fn from_raw(k: usize, n: usize, data: RawBytes) -> Option<Self> {
                let need = Self::expected_bytes(k, n)?;
                if data.as_slice().len() != need {
                    return None;
                }
                let row_bytes = (k / QK_K) * $block_bytes;
                Some(Self {
                    k,
                    n,
                    row_bytes,
                    data,
                })
            }

            pub fn from_owned(k: usize, n: usize, bytes: Arc<[u8]>) -> Option<Self> {
                Self::from_raw(k, n, RawBytes::Owned(bytes))
            }

            pub fn from_mapped(
                k: usize,
                n: usize,
                map: &Arc<memmap2::Mmap>,
                offset: usize,
                len: usize,
            ) -> Option<Self> {
                let need = Self::expected_bytes(k, n)?;
                if len != need || offset.checked_add(len).is_none_or(|end| end > map.len()) {
                    return None;
                }
                Self::from_raw(
                    k,
                    n,
                    RawBytes::Mapped {
                        map: Arc::clone(map),
                        offset,
                        len,
                    },
                )
            }
        }
    };
}

define_kquant_matrix!(
    Q4KMatrix,
    Q4_K_BLOCK_BYTES,
    "Native GGML `Q4_K` weight matrix `[k, n]` in GGUF row-major `[n, k]` super-block layout."
);
define_kquant_matrix!(
    Q5KMatrix,
    Q5_K_BLOCK_BYTES,
    "Native GGML `Q5_K` weight matrix `[k, n]` in GGUF row-major `[n, k]` super-block layout."
);
define_kquant_matrix!(
    Q6KMatrix,
    Q6_K_BLOCK_BYTES,
    "Native GGML `Q6_K` weight matrix `[k, n]` in GGUF row-major `[n, k]` super-block layout."
);

#[inline(always)]
fn read_f16(bytes: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}

/// Decodes the 6-bit `(scale, min)` pair for sub-block `j in 0..8` from the
/// 12-byte packed `scales` array of `Q4_K` / `Q5_K`.
#[inline(always)]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Precomputes the sum of each 16-element half-group of quantized activations
/// (`[m, groups * 2]`). For 32-element groups (`Q4_K`/`Q5_K`), the 32-element
/// sum is simply `h[2*g] + h[2*g + 1]`.
const HALF_SUM_STACK: usize = 4096;

fn fill_half_sums(act: &QuantizedRows, m: usize, out: &mut [i32]) {
    let groups = act.groups;
    for i in 0..m {
        let (xq, _) = act.row(i);
        let dst = &mut out[i * groups * 2..(i + 1) * groups * 2];
        for g in 0..groups {
            let base = g * GROUP;
            let mut s0 = 0i32;
            let mut s1 = 0i32;
            for l in 0..16 {
                s0 += xq[base + l] as i32;
                s1 += xq[base + 16 + l] as i32;
            }
            dst[g * 2] = s0;
            dst[g * 2 + 1] = s1;
        }
    }
}

fn with_half_sums<R>(act: &QuantizedRows, m: usize, f: impl FnOnce(&[i32]) -> R) -> R {
    let len = m * act.groups * 2;
    if len <= HALF_SUM_STACK {
        let mut stack = [0i32; HALF_SUM_STACK];
        fill_half_sums(act, m, &mut stack[..len]);
        f(&stack[..len])
    } else {
        let mut heap = vec![0i32; len];
        fill_half_sums(act, m, &mut heap);
        f(&heap)
    }
}

// ---------------------------------------------------------------------------
// Public column-range entry points
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_q4_k_cols(
    act: &QuantizedRows,
    w: &Q4KMatrix,
    bias: Option<&[f32]>,
    y: &mut [f32],
    m: usize,
    c_start: usize,
    c_end: usize,
    accumulate: bool,
) {
    assert_eq!(act.k_pad, w.k, "activation width does not match Q4_K weights");
    assert!(m <= act.rows);
    with_half_sums(act, m, |half_sums| {
        dispatch_cols(w.k, w.n, m, c_start, c_end, y, bias, &|c0, c1, yp| {
            let bp = bias.map_or(std::ptr::null(), |b| b.as_ptr());
            // SAFETY: disjoint column range [c0, c1) per worker.
            unsafe { matmul_q4_k_dispatch(act, half_sums, w, bp, yp.0, m, c0, c1, accumulate) };
        });
    });
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_q5_k_cols(
    act: &QuantizedRows,
    w: &Q5KMatrix,
    bias: Option<&[f32]>,
    y: &mut [f32],
    m: usize,
    c_start: usize,
    c_end: usize,
    accumulate: bool,
) {
    assert_eq!(act.k_pad, w.k, "activation width does not match Q5_K weights");
    assert!(m <= act.rows);
    with_half_sums(act, m, |half_sums| {
        dispatch_cols(w.k, w.n, m, c_start, c_end, y, bias, &|c0, c1, yp| {
            let bp = bias.map_or(std::ptr::null(), |b| b.as_ptr());
            // SAFETY: disjoint column range [c0, c1) per worker.
            unsafe { matmul_q5_k_dispatch(act, half_sums, w, bp, yp.0, m, c0, c1, accumulate) };
        });
    });
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn matmul_q6_k_cols(
    act: &QuantizedRows,
    w: &Q6KMatrix,
    bias: Option<&[f32]>,
    y: &mut [f32],
    m: usize,
    c_start: usize,
    c_end: usize,
    accumulate: bool,
) {
    assert_eq!(act.k_pad, w.k, "activation width does not match Q6_K weights");
    assert!(m <= act.rows);
    with_half_sums(act, m, |half_sums| {
        dispatch_cols(w.k, w.n, m, c_start, c_end, y, bias, &|c0, c1, yp| {
            let bp = bias.map_or(std::ptr::null(), |b| b.as_ptr());
            // SAFETY: disjoint column range [c0, c1) per worker.
            unsafe { matmul_q6_k_dispatch(act, half_sums, w, bp, yp.0, m, c0, c1, accumulate) };
        });
    });
}

// ---------------------------------------------------------------------------
// Dispatchers
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
unsafe fn matmul_q4_k_dispatch(
    a: &QuantizedRows,
    half_sums: &[i32],
    w: &Q4KMatrix,
    bp: *const f32,
    y: *mut f32,
    m: usize,
    c0: usize,
    c1: usize,
    accumulate: bool,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
    {
        unsafe { matmul_q4_k_avx2(a, half_sums, w, bp, y, m, c0, c1, accumulate) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { matmul_q4_k_dotprod(a, half_sums, w, bp, y, m, c0, c1, accumulate) };
        return;
    }
    #[allow(unreachable_code)]
    unsafe {
        matmul_q4_k_scalar(a, half_sums, w, bp, y, m, c0, c1, accumulate);
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn matmul_q5_k_dispatch(
    a: &QuantizedRows,
    half_sums: &[i32],
    w: &Q5KMatrix,
    bp: *const f32,
    y: *mut f32,
    m: usize,
    c0: usize,
    c1: usize,
    accumulate: bool,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
    {
        unsafe { matmul_q5_k_avx2(a, half_sums, w, bp, y, m, c0, c1, accumulate) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { matmul_q5_k_dotprod(a, half_sums, w, bp, y, m, c0, c1, accumulate) };
        return;
    }
    #[allow(unreachable_code)]
    unsafe {
        matmul_q5_k_scalar(a, half_sums, w, bp, y, m, c0, c1, accumulate);
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn matmul_q6_k_dispatch(
    a: &QuantizedRows,
    half_sums: &[i32],
    w: &Q6KMatrix,
    bp: *const f32,
    y: *mut f32,
    m: usize,
    c0: usize,
    c1: usize,
    accumulate: bool,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
        && std::arch::is_x86_feature_detected!("f16c")
    {
        unsafe { matmul_q6_k_avx2(a, half_sums, w, bp, y, m, c0, c1, accumulate) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        unsafe { matmul_q6_k_dotprod(a, half_sums, w, bp, y, m, c0, c1, accumulate) };
        return;
    }
    #[allow(unreachable_code)]
    unsafe {
        matmul_q6_k_scalar(a, half_sums, w, bp, y, m, c0, c1, accumulate);
    }
}

// ---------------------------------------------------------------------------
// Scalar reference kernels
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
unsafe fn matmul_q4_k_scalar(
    a: &QuantizedRows,
    half_sums: &[i32],
    w: &Q4KMatrix,
    bp: *const f32,
    y: *mut f32,
    m: usize,
    c0: usize,
    c1: usize,
    accumulate: bool,
) {
    let n = w.n;
    let groups = a.groups;
    let raw = w.bytes();
    let nb = w.k / QK_K;

    for i in 0..m {
        let (xq, xs) = a.row(i);
        let hs = &half_sums[i * groups * 2..(i + 1) * groups * 2];
        for j in c0..c1 {
            let col = &raw[j * w.row_bytes..(j + 1) * w.row_bytes];
            let mut acc = 0.0f32;
            for b in 0..nb {
                let block = &col[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
                let d = read_f16(&block[0..2]);
                let dmin = read_f16(&block[2..4]);
                let scales = &block[4..16];
                let qs = &block[16..144];
                let mut sum_sc = 0.0f32;
                let mut sum_min = 0.0f32;
                for c in 0..4 {
                    let chunk = &qs[c * 32..(c + 1) * 32];
                    let g0 = b * 8 + c * 2;
                    let g1 = g0 + 1;
                    let (sc0, m0) = get_scale_min_k4(c * 2, scales);
                    let (sc1, m1) = get_scale_min_k4(c * 2 + 1, scales);
                    let x0 = &xq[g0 * GROUP..g0 * GROUP + 32];
                    let x1 = &xq[g1 * GROUP..g1 * GROUP + 32];
                    let mut dot0 = 0i32;
                    let mut dot1 = 0i32;
                    for l in 0..32 {
                        let q = chunk[l];
                        dot0 += ((q & 0x0f) as i32) * (x0[l] as i32);
                        dot1 += ((q >> 4) as i32) * (x1[l] as i32);
                    }
                    let xsum0 = hs[g0 * 2] + hs[g0 * 2 + 1];
                    let xsum1 = hs[g1 * 2] + hs[g1 * 2 + 1];
                    sum_sc += xs[g0] * ((sc0 as i32) * dot0) as f32
                        + xs[g1] * ((sc1 as i32) * dot1) as f32;
                    sum_min += xs[g0] * ((m0 as i32) * xsum0) as f32
                        + xs[g1] * ((m1 as i32) * xsum1) as f32;
                }
                acc += d * sum_sc - dmin * sum_min;
            }
            unsafe {
                let dst = y.add(i * n + j);
                let bval = if bp.is_null() { 0.0 } else { *bp.add(j) };
                if accumulate {
                    *dst += acc + bval;
                } else {
                    *dst = acc + bval;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn matmul_q5_k_scalar(
    a: &QuantizedRows,
    half_sums: &[i32],
    w: &Q5KMatrix,
    bp: *const f32,
    y: *mut f32,
    m: usize,
    c0: usize,
    c1: usize,
    accumulate: bool,
) {
    let n = w.n;
    let groups = a.groups;
    let raw = w.bytes();
    let nb = w.k / QK_K;

    for i in 0..m {
        let (xq, xs) = a.row(i);
        let hs = &half_sums[i * groups * 2..(i + 1) * groups * 2];
        for j in c0..c1 {
            let col = &raw[j * w.row_bytes..(j + 1) * w.row_bytes];
            let mut acc = 0.0f32;
            for b in 0..nb {
                let block = &col[b * Q5_K_BLOCK_BYTES..(b + 1) * Q5_K_BLOCK_BYTES];
                let d = read_f16(&block[0..2]);
                let dmin = read_f16(&block[2..4]);
                let scales = &block[4..16];
                let qh = &block[16..48];
                let qs = &block[48..176];
                let mut sum_sc = 0.0f32;
                let mut sum_min = 0.0f32;
                for c in 0..4 {
                    let chunk = &qs[c * 32..(c + 1) * 32];
                    let g0 = b * 8 + c * 2;
                    let g1 = g0 + 1;
                    let (sc0, m0) = get_scale_min_k4(c * 2, scales);
                    let (sc1, m1) = get_scale_min_k4(c * 2 + 1, scales);
                    let x0 = &xq[g0 * GROUP..g0 * GROUP + 32];
                    let x1 = &xq[g1 * GROUP..g1 * GROUP + 32];
                    let u0 = 1u8 << (c * 2);
                    let u1 = 1u8 << (c * 2 + 1);
                    let mut dot0 = 0i32;
                    let mut dot1 = 0i32;
                    for l in 0..32 {
                        let q = chunk[l];
                        let h0 = if (qh[l] & u0) != 0 { 16 } else { 0 };
                        let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                        dot0 += (((q & 0x0f) + h0) as i32) * (x0[l] as i32);
                        dot1 += (((q >> 4) + h1) as i32) * (x1[l] as i32);
                    }
                    let xsum0 = hs[g0 * 2] + hs[g0 * 2 + 1];
                    let xsum1 = hs[g1 * 2] + hs[g1 * 2 + 1];
                    sum_sc += xs[g0] * ((sc0 as i32) * dot0) as f32
                        + xs[g1] * ((sc1 as i32) * dot1) as f32;
                    sum_min += xs[g0] * ((m0 as i32) * xsum0) as f32
                        + xs[g1] * ((m1 as i32) * xsum1) as f32;
                }
                acc += d * sum_sc - dmin * sum_min;
            }
            unsafe {
                let dst = y.add(i * n + j);
                let bval = if bp.is_null() { 0.0 } else { *bp.add(j) };
                if accumulate {
                    *dst += acc + bval;
                } else {
                    *dst = acc + bval;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn matmul_q6_k_scalar(
    a: &QuantizedRows,
    half_sums: &[i32],
    w: &Q6KMatrix,
    bp: *const f32,
    y: *mut f32,
    m: usize,
    c0: usize,
    c1: usize,
    accumulate: bool,
) {
    let n = w.n;
    let groups = a.groups;
    let raw = w.bytes();
    let nb = w.k / QK_K;

    for i in 0..m {
        let (xq, xs) = a.row(i);
        let hs = &half_sums[i * groups * 2..(i + 1) * groups * 2];
        for j in c0..c1 {
            let col = &raw[j * w.row_bytes..(j + 1) * w.row_bytes];
            let mut acc = 0.0f32;
            for b in 0..nb {
                let block = &col[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
                let ql = &block[0..128];
                let qh = &block[128..192];
                let scales = &block[192..208];
                let d = read_f16(&block[208..210]);
                let mut acc_b = 0.0f32;
                for half in 0..2 {
                    let ql_h = &ql[half * 64..(half + 1) * 64];
                    let qh_h = &qh[half * 32..(half + 1) * 32];
                    let sc_h = &scales[half * 8..(half + 1) * 8];
                    let g_base = b * 8 + half * 4;
                    let mut d_lo = [0i32; 4];
                    let mut d_hi = [0i32; 4];
                    for l in 0..16 {
                        let qh_b = qh_h[l];
                        let q1 = ((ql_h[l] & 0x0f) | ((qh_b & 3) << 4)) as i32;
                        let q2 = ((ql_h[l + 32] & 0x0f) | (((qh_b >> 2) & 3) << 4)) as i32;
                        let q3 = ((ql_h[l] >> 4) | (((qh_b >> 4) & 3) << 4)) as i32;
                        let q4 = ((ql_h[l + 32] >> 4) | (((qh_b >> 6) & 3) << 4)) as i32;
                        d_lo[0] += q1 * (xq[(g_base) * GROUP + l] as i32);
                        d_lo[1] += q2 * (xq[(g_base + 1) * GROUP + l] as i32);
                        d_lo[2] += q3 * (xq[(g_base + 2) * GROUP + l] as i32);
                        d_lo[3] += q4 * (xq[(g_base + 3) * GROUP + l] as i32);
                    }
                    for l in 16..32 {
                        let qh_b = qh_h[l];
                        let q1 = ((ql_h[l] & 0x0f) | ((qh_b & 3) << 4)) as i32;
                        let q2 = ((ql_h[l + 32] & 0x0f) | (((qh_b >> 2) & 3) << 4)) as i32;
                        let q3 = ((ql_h[l] >> 4) | (((qh_b >> 4) & 3) << 4)) as i32;
                        let q4 = ((ql_h[l + 32] >> 4) | (((qh_b >> 6) & 3) << 4)) as i32;
                        d_hi[0] += q1 * (xq[(g_base) * GROUP + l] as i32);
                        d_hi[1] += q2 * (xq[(g_base + 1) * GROUP + l] as i32);
                        d_hi[2] += q3 * (xq[(g_base + 2) * GROUP + l] as i32);
                        d_hi[3] += q4 * (xq[(g_base + 3) * GROUP + l] as i32);
                    }
                    for k4 in 0..4 {
                        let g = g_base + k4;
                        let s0 = d_lo[k4] - 32 * hs[g * 2];
                        let s1 = d_hi[k4] - 32 * hs[g * 2 + 1];
                        let sc0 = sc_h[k4 * 2] as i8 as i32;
                        let sc1 = sc_h[k4 * 2 + 1] as i8 as i32;
                        acc_b += xs[g] * (sc0 * s0 + sc1 * s1) as f32;
                    }
                }
                acc += d * acc_b;
            }
            unsafe {
                let dst = y.add(i * n + j);
                let bval = if bp.is_null() { 0.0 } else { *bp.add(j) };
                if accumulate {
                    *dst += acc + bval;
                } else {
                    *dst = acc + bval;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// AVX2 + FMA + F16C kernels
// ---------------------------------------------------------------------------

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn hsum_epi32_avx2(v: std::arch::x86_64::__m256i) -> i32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
    _mm_cvtsi128_si32(s)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn dot32_u8_i8_avx2(
    q_u8: std::arch::x86_64::__m256i,
    x_ptr: *const i8,
    ones16: std::arch::x86_64::__m256i,
) -> i32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let x = unsafe { _mm256_loadu_si256(x_ptr as *const __m256i) };
    let prod = _mm256_maddubs_epi16(q_u8, x);
    let sums = _mm256_madd_epi16(prod, ones16);
    unsafe { hsum_epi32_avx2(sums) }
}

/// Returns `(sum_{0..16} q*x, sum_{16..32} q*x)` using one 256-bit `maddubs`.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn dot16x2_u8_i8_avx2(
    q_u8: std::arch::x86_64::__m256i,
    x_ptr: *const i8,
    ones16: std::arch::x86_64::__m256i,
) -> (i32, i32) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let x = unsafe { _mm256_loadu_si256(x_ptr as *const __m256i) };
    let prod = _mm256_maddubs_epi16(q_u8, x);
    let sums = _mm256_madd_epi16(prod, ones16);

    let lo = _mm256_castsi256_si128(sums);
    let lo = _mm_add_epi32(lo, _mm_shuffle_epi32::<0b01_00_11_10>(lo));
    let lo = _mm_add_epi32(lo, _mm_shuffle_epi32::<0b10_11_00_01>(lo));

    let hi = _mm256_extracti128_si256::<1>(sums);
    let hi = _mm_add_epi32(hi, _mm_shuffle_epi32::<0b01_00_11_10>(hi));
    let hi = _mm_add_epi32(hi, _mm_shuffle_epi32::<0b10_11_00_01>(hi));

    (_mm_cvtsi128_si32(lo), _mm_cvtsi128_si32(hi))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn f16_avx(ptr: *const u8) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let bits = unsafe { (ptr as *const u16).read_unaligned() } as i32;
    let v = _mm_cvtph_ps(_mm_cvtsi32_si128(bits));
    _mm_cvtss_f32(v)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_q4_k_avx2(
    a: &QuantizedRows,
    half_sums: &[i32],
    w: &Q4KMatrix,
    bp: *const f32,
    y: *mut f32,
    m: usize,
    c0: usize,
    c1: usize,
    accumulate: bool,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = w.n;
    let groups = a.groups;
    let raw = w.bytes();
    let nb = w.k / QK_K;
    let mask_lo = _mm256_set1_epi8(0x0f);
    let ones16 = _mm256_set1_epi16(1);

    for i in 0..m {
        let (xq, xs) = a.row(i);
        let xq_ptr = xq.as_ptr();
        let hs = &half_sums[i * groups * 2..(i + 1) * groups * 2];
        for j in c0..c1 {
            let col = unsafe { raw.as_ptr().add(j * w.row_bytes) };
            let mut acc = 0.0f32;
            for b in 0..nb {
                let block = unsafe { col.add(b * Q4_K_BLOCK_BYTES) };
                let d = unsafe { f16_avx(block) };
                let dmin = unsafe { f16_avx(block.add(2)) };
                let scales = unsafe { std::slice::from_raw_parts(block.add(4), 12) };
                let qs = unsafe { block.add(16) };
                let mut sum_sc = 0.0f32;
                let mut sum_min = 0.0f32;
                for c in 0..4 {
                    let qv = unsafe { _mm256_loadu_si256(qs.add(c * 32) as *const __m256i) };
                    let q0 = _mm256_and_si256(qv, mask_lo);
                    let q1 = _mm256_and_si256(_mm256_srli_epi16::<4>(qv), mask_lo);
                    let g0 = b * 8 + c * 2;
                    let g1 = g0 + 1;
                    let dot0 = unsafe { dot32_u8_i8_avx2(q0, xq_ptr.add(g0 * GROUP), ones16) };
                    let dot1 = unsafe { dot32_u8_i8_avx2(q1, xq_ptr.add(g1 * GROUP), ones16) };
                    let (sc0, m0) = get_scale_min_k4(c * 2, scales);
                    let (sc1, m1) = get_scale_min_k4(c * 2 + 1, scales);
                    let xsum0 = hs[g0 * 2] + hs[g0 * 2 + 1];
                    let xsum1 = hs[g1 * 2] + hs[g1 * 2 + 1];
                    sum_sc += xs[g0] * ((sc0 as i32) * dot0) as f32
                        + xs[g1] * ((sc1 as i32) * dot1) as f32;
                    sum_min += xs[g0] * ((m0 as i32) * xsum0) as f32
                        + xs[g1] * ((m1 as i32) * xsum1) as f32;
                }
                acc = d.mul_add(sum_sc, (-dmin).mul_add(sum_min, acc));
            }
            unsafe {
                let dst = y.add(i * n + j);
                let bval = if bp.is_null() { 0.0 } else { *bp.add(j) };
                if accumulate {
                    *dst += acc + bval;
                } else {
                    *dst = acc + bval;
                }
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_q5_k_avx2(
    a: &QuantizedRows,
    half_sums: &[i32],
    w: &Q5KMatrix,
    bp: *const f32,
    y: *mut f32,
    m: usize,
    c0: usize,
    c1: usize,
    accumulate: bool,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = w.n;
    let groups = a.groups;
    let raw = w.bytes();
    let nb = w.k / QK_K;
    let mask_lo = _mm256_set1_epi8(0x0f);
    let bit16 = _mm256_set1_epi8(16);
    let ones16 = _mm256_set1_epi16(1);
    let masks: [__m256i; 8] = [
        _mm256_set1_epi8(1u8 as i8),
        _mm256_set1_epi8(2u8 as i8),
        _mm256_set1_epi8(4u8 as i8),
        _mm256_set1_epi8(8u8 as i8),
        _mm256_set1_epi8(16u8 as i8),
        _mm256_set1_epi8(32u8 as i8),
        _mm256_set1_epi8(64u8 as i8),
        _mm256_set1_epi8(128u8 as i8),
    ];

    for i in 0..m {
        let (xq, xs) = a.row(i);
        let xq_ptr = xq.as_ptr();
        let hs = &half_sums[i * groups * 2..(i + 1) * groups * 2];
        for j in c0..c1 {
            let col = unsafe { raw.as_ptr().add(j * w.row_bytes) };
            let mut acc = 0.0f32;
            for b in 0..nb {
                let block = unsafe { col.add(b * Q5_K_BLOCK_BYTES) };
                let d = unsafe { f16_avx(block) };
                let dmin = unsafe { f16_avx(block.add(2)) };
                let scales = unsafe { std::slice::from_raw_parts(block.add(4), 12) };
                let qh_v = unsafe { _mm256_loadu_si256(block.add(16) as *const __m256i) };
                let qs = unsafe { block.add(48) };
                let mut sum_sc = 0.0f32;
                let mut sum_min = 0.0f32;
                for c in 0..4 {
                    let qv = unsafe { _mm256_loadu_si256(qs.add(c * 32) as *const __m256i) };
                    let m0 = masks[c * 2];
                    let m1 = masks[c * 2 + 1];
                    let h0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, m0), m0), bit16);
                    let h1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh_v, m1), m1), bit16);
                    let q0 = _mm256_or_si256(_mm256_and_si256(qv, mask_lo), h0);
                    let q1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16::<4>(qv), mask_lo), h1);
                    let g0 = b * 8 + c * 2;
                    let g1 = g0 + 1;
                    let dot0 = unsafe { dot32_u8_i8_avx2(q0, xq_ptr.add(g0 * GROUP), ones16) };
                    let dot1 = unsafe { dot32_u8_i8_avx2(q1, xq_ptr.add(g1 * GROUP), ones16) };
                    let (sc0, mn0) = get_scale_min_k4(c * 2, scales);
                    let (sc1, mn1) = get_scale_min_k4(c * 2 + 1, scales);
                    let xsum0 = hs[g0 * 2] + hs[g0 * 2 + 1];
                    let xsum1 = hs[g1 * 2] + hs[g1 * 2 + 1];
                    sum_sc += xs[g0] * ((sc0 as i32) * dot0) as f32
                        + xs[g1] * ((sc1 as i32) * dot1) as f32;
                    sum_min += xs[g0] * ((mn0 as i32) * xsum0) as f32
                        + xs[g1] * ((mn1 as i32) * xsum1) as f32;
                }
                acc = d.mul_add(sum_sc, (-dmin).mul_add(sum_min, acc));
            }
            unsafe {
                let dst = y.add(i * n + j);
                let bval = if bp.is_null() { 0.0 } else { *bp.add(j) };
                if accumulate {
                    *dst += acc + bval;
                } else {
                    *dst = acc + bval;
                }
            }
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_q6_k_avx2(
    a: &QuantizedRows,
    half_sums: &[i32],
    w: &Q6KMatrix,
    bp: *const f32,
    y: *mut f32,
    m: usize,
    c0: usize,
    c1: usize,
    accumulate: bool,
) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let n = w.n;
    let groups = a.groups;
    let raw = w.bytes();
    let nb = w.k / QK_K;
    let mask_lo = _mm256_set1_epi8(0x0f);
    let mask_h2 = _mm256_set1_epi8(0x30);
    let ones16 = _mm256_set1_epi16(1);

    for i in 0..m {
        let (xq, xs) = a.row(i);
        let xq_ptr = xq.as_ptr();
        let hs = &half_sums[i * groups * 2..(i + 1) * groups * 2];
        for j in c0..c1 {
            let col = unsafe { raw.as_ptr().add(j * w.row_bytes) };
            let mut acc = 0.0f32;
            for b in 0..nb {
                let block = unsafe { col.add(b * Q6_K_BLOCK_BYTES) };
                let ql = block;
                let qh = unsafe { block.add(128) };
                let scales = unsafe { std::slice::from_raw_parts(block.add(192), 16) };
                let d = unsafe { f16_avx(block.add(208)) };
                let mut acc_b = 0.0f32;
                for half in 0..2 {
                    let ql0 = unsafe { _mm256_loadu_si256(ql.add(half * 64) as *const __m256i) };
                    let ql1 =
                        unsafe { _mm256_loadu_si256(ql.add(half * 64 + 32) as *const __m256i) };
                    let qhv = unsafe { _mm256_loadu_si256(qh.add(half * 32) as *const __m256i) };
                    let sc_h = &scales[half * 8..(half + 1) * 8];
                    let g_base = b * 8 + half * 4;

                    let q0 = _mm256_or_si256(
                        _mm256_and_si256(ql0, mask_lo),
                        _mm256_and_si256(_mm256_slli_epi16::<4>(qhv), mask_h2),
                    );
                    let q1 = _mm256_or_si256(
                        _mm256_and_si256(ql1, mask_lo),
                        _mm256_and_si256(_mm256_slli_epi16::<2>(qhv), mask_h2),
                    );
                    let q2 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(ql0), mask_lo),
                        _mm256_and_si256(qhv, mask_h2),
                    );
                    let q3 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(ql1), mask_lo),
                        _mm256_and_si256(_mm256_srli_epi16::<2>(qhv), mask_h2),
                    );

                    let q_vecs = [q0, q1, q2, q3];
                    for (k4, &qv) in q_vecs.iter().enumerate() {
                        let g = g_base + k4;
                        let (d0, d1) =
                            unsafe { dot16x2_u8_i8_avx2(qv, xq_ptr.add(g * GROUP), ones16) };
                        let s0 = d0 - 32 * hs[g * 2];
                        let s1 = d1 - 32 * hs[g * 2 + 1];
                        let sc0 = sc_h[k4 * 2] as i8 as i32;
                        let sc1 = sc_h[k4 * 2 + 1] as i8 as i32;
                        acc_b = xs[g].mul_add((sc0 * s0 + sc1 * s1) as f32, acc_b);
                    }
                }
                acc = d.mul_add(acc_b, acc);
            }
            unsafe {
                let dst = y.add(i * n + j);
                let bval = if bp.is_null() { 0.0 } else { *bp.add(j) };
                if accumulate {
                    *dst += acc + bval;
                } else {
                    *dst = acc + bval;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// AArch64 dotprod kernels
// ---------------------------------------------------------------------------

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn dot16_s8_dotprod(q: std::arch::aarch64::int8x16_t, x_ptr: *const i8) -> i32 {
    use std::arch::aarch64::*;
    let x = unsafe { vld1q_s8(x_ptr) };
    let prod = vdotq_s32(vdupq_n_s32(0), q, x);
    vaddvq_s32(prod)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_q4_k_dotprod(
    a: &QuantizedRows,
    half_sums: &[i32],
    w: &Q4KMatrix,
    bp: *const f32,
    y: *mut f32,
    m: usize,
    c0: usize,
    c1: usize,
    accumulate: bool,
) {
    use std::arch::aarch64::*;
    let n = w.n;
    let groups = a.groups;
    let raw = w.bytes();
    let nb = w.k / QK_K;
    let mask_lo = vdupq_n_u8(0x0f);

    for i in 0..m {
        let (xq, xs) = a.row(i);
        let xq_ptr = xq.as_ptr();
        let hs = &half_sums[i * groups * 2..(i + 1) * groups * 2];
        for j in c0..c1 {
            let col = &raw[j * w.row_bytes..(j + 1) * w.row_bytes];
            let mut acc = 0.0f32;
            for b in 0..nb {
                let block = &col[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
                let d = read_f16(&block[0..2]);
                let dmin = read_f16(&block[2..4]);
                let scales = &block[4..16];
                let qs = block[16..144].as_ptr();
                let mut sum_sc = 0.0f32;
                let mut sum_min = 0.0f32;
                for c in 0..4 {
                    let ql_a = unsafe { vld1q_u8(qs.add(c * 32)) };
                    let ql_b = unsafe { vld1q_u8(qs.add(c * 32 + 16)) };
                    let g0 = b * 8 + c * 2;
                    let g1 = g0 + 1;
                    let dot0 = unsafe {
                        dot16_s8_dotprod(vreinterpretq_s8_u8(vandq_u8(ql_a, mask_lo)), xq_ptr.add(g0 * GROUP))
                            + dot16_s8_dotprod(vreinterpretq_s8_u8(vandq_u8(ql_b, mask_lo)), xq_ptr.add(g0 * GROUP + 16))
                    };
                    let dot1 = unsafe {
                        dot16_s8_dotprod(vreinterpretq_s8_u8(vshrq_n_u8::<4>(ql_a)), xq_ptr.add(g1 * GROUP))
                            + dot16_s8_dotprod(vreinterpretq_s8_u8(vshrq_n_u8::<4>(ql_b)), xq_ptr.add(g1 * GROUP + 16))
                    };
                    let (sc0, m0) = get_scale_min_k4(c * 2, scales);
                    let (sc1, m1) = get_scale_min_k4(c * 2 + 1, scales);
                    let xsum0 = hs[g0 * 2] + hs[g0 * 2 + 1];
                    let xsum1 = hs[g1 * 2] + hs[g1 * 2 + 1];
                    sum_sc += xs[g0] * ((sc0 as i32) * dot0) as f32
                        + xs[g1] * ((sc1 as i32) * dot1) as f32;
                    sum_min += xs[g0] * ((m0 as i32) * xsum0) as f32
                        + xs[g1] * ((m1 as i32) * xsum1) as f32;
                }
                acc += d * sum_sc - dmin * sum_min;
            }
            unsafe {
                let dst = y.add(i * n + j);
                let bval = if bp.is_null() { 0.0 } else { *bp.add(j) };
                if accumulate {
                    *dst += acc + bval;
                } else {
                    *dst = acc + bval;
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_q5_k_dotprod(
    a: &QuantizedRows,
    half_sums: &[i32],
    w: &Q5KMatrix,
    bp: *const f32,
    y: *mut f32,
    m: usize,
    c0: usize,
    c1: usize,
    accumulate: bool,
) {
    use std::arch::aarch64::*;
    let n = w.n;
    let groups = a.groups;
    let raw = w.bytes();
    let nb = w.k / QK_K;
    let mask_lo = vdupq_n_u8(0x0f);
    let bit16 = vdupq_n_u8(16);

    for i in 0..m {
        let (xq, xs) = a.row(i);
        let xq_ptr = xq.as_ptr();
        let hs = &half_sums[i * groups * 2..(i + 1) * groups * 2];
        for j in c0..c1 {
            let col = &raw[j * w.row_bytes..(j + 1) * w.row_bytes];
            let mut acc = 0.0f32;
            for b in 0..nb {
                let block = &col[b * Q5_K_BLOCK_BYTES..(b + 1) * Q5_K_BLOCK_BYTES];
                let d = read_f16(&block[0..2]);
                let dmin = read_f16(&block[2..4]);
                let scales = &block[4..16];
                let qh_a = unsafe { vld1q_u8(block.as_ptr().add(16)) };
                let qh_b = unsafe { vld1q_u8(block.as_ptr().add(32)) };
                let qs = block[48..176].as_ptr();
                let mut sum_sc = 0.0f32;
                let mut sum_min = 0.0f32;
                for c in 0..4 {
                    let ql_a = unsafe { vld1q_u8(qs.add(c * 32)) };
                    let ql_b = unsafe { vld1q_u8(qs.add(c * 32 + 16)) };
                    let m0 = vdupq_n_u8(1u8 << (c * 2));
                    let m1 = vdupq_n_u8(1u8 << (c * 2 + 1));
                    let h0_a = vandq_u8(vceqq_u8(vandq_u8(qh_a, m0), m0), bit16);
                    let h0_b = vandq_u8(vceqq_u8(vandq_u8(qh_b, m0), m0), bit16);
                    let h1_a = vandq_u8(vceqq_u8(vandq_u8(qh_a, m1), m1), bit16);
                    let h1_b = vandq_u8(vceqq_u8(vandq_u8(qh_b, m1), m1), bit16);
                    let q0_a = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_a, mask_lo), h0_a));
                    let q0_b = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql_b, mask_lo), h0_b));
                    let q1_a = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql_a), h1_a));
                    let q1_b = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql_b), h1_b));
                    let g0 = b * 8 + c * 2;
                    let g1 = g0 + 1;
                    let dot0 = unsafe {
                        dot16_s8_dotprod(q0_a, xq_ptr.add(g0 * GROUP))
                            + dot16_s8_dotprod(q0_b, xq_ptr.add(g0 * GROUP + 16))
                    };
                    let dot1 = unsafe {
                        dot16_s8_dotprod(q1_a, xq_ptr.add(g1 * GROUP))
                            + dot16_s8_dotprod(q1_b, xq_ptr.add(g1 * GROUP + 16))
                    };
                    let (sc0, mn0) = get_scale_min_k4(c * 2, scales);
                    let (sc1, mn1) = get_scale_min_k4(c * 2 + 1, scales);
                    let xsum0 = hs[g0 * 2] + hs[g0 * 2 + 1];
                    let xsum1 = hs[g1 * 2] + hs[g1 * 2 + 1];
                    sum_sc += xs[g0] * ((sc0 as i32) * dot0) as f32
                        + xs[g1] * ((sc1 as i32) * dot1) as f32;
                    sum_min += xs[g0] * ((mn0 as i32) * xsum0) as f32
                        + xs[g1] * ((mn1 as i32) * xsum1) as f32;
                }
                acc += d * sum_sc - dmin * sum_min;
            }
            unsafe {
                let dst = y.add(i * n + j);
                let bval = if bp.is_null() { 0.0 } else { *bp.add(j) };
                if accumulate {
                    *dst += acc + bval;
                } else {
                    *dst = acc + bval;
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn matmul_q6_k_dotprod(
    a: &QuantizedRows,
    _half_sums: &[i32],
    w: &Q6KMatrix,
    bp: *const f32,
    y: *mut f32,
    m: usize,
    c0: usize,
    c1: usize,
    accumulate: bool,
) {
    use std::arch::aarch64::*;
    let n = w.n;
    let raw = w.bytes();
    let nb = w.k / QK_K;
    let mask_lo = vdupq_n_u8(0x0f);
    let mask_h2 = vdupq_n_u8(0x30);
    let sub32 = vdupq_n_s8(32);

    for i in 0..m {
        let (xq, xs) = a.row(i);
        let xq_ptr = xq.as_ptr();
        for j in c0..c1 {
            let col = &raw[j * w.row_bytes..(j + 1) * w.row_bytes];
            let mut acc = 0.0f32;
            for b in 0..nb {
                let block = &col[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
                let ql = block.as_ptr();
                let qh = unsafe { block.as_ptr().add(128) };
                let scales = &block[192..208];
                let d = read_f16(&block[208..210]);
                let mut acc_b = 0.0f32;
                for half in 0..2 {
                    let sc_h = &scales[half * 8..(half + 1) * 8];
                    let g_base = b * 8 + half * 4;
                    for sub in 0..2 {
                        let off = sub * 16;
                        let ql0 = unsafe { vld1q_u8(ql.add(half * 64 + off)) };
                        let ql1 = unsafe { vld1q_u8(ql.add(half * 64 + 32 + off)) };
                        let qhv = unsafe { vld1q_u8(qh.add(half * 32 + off)) };

                        let q0 = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vandq_u8(ql0, mask_lo),
                                vandq_u8(vshlq_n_u8::<4>(qhv), mask_h2),
                            )),
                            sub32,
                        );
                        let q1 = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vandq_u8(ql1, mask_lo),
                                vandq_u8(vshlq_n_u8::<2>(qhv), mask_h2),
                            )),
                            sub32,
                        );
                        let q2 = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8::<4>(ql0),
                                vandq_u8(qhv, mask_h2),
                            )),
                            sub32,
                        );
                        let q3 = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8::<4>(ql1),
                                vandq_u8(vshrq_n_u8::<2>(qhv), mask_h2),
                            )),
                            sub32,
                        );

                        let qs = [q0, q1, q2, q3];
                        for (k4, &qv) in qs.iter().enumerate() {
                            let g = g_base + k4;
                            let dot = unsafe { dot16_s8_dotprod(qv, xq_ptr.add(g * GROUP + off)) };
                            let sc = sc_h[k4 * 2 + sub] as i8 as i32;
                            acc_b += xs[g] * (sc * dot) as f32;
                        }
                    }
                }
                acc += d * acc_b;
            }
            unsafe {
                let dst = y.add(i * n + j);
                let bval = if bp.is_null() { 0.0 } else { *bp.add(j) };
                if accumulate {
                    *dst += acc + bval;
                } else {
                    *dst = acc + bval;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::QuantizedRows;

    fn f32_to_f16(val: f32) -> u16 {
        // Simple round-to-nearest-even for normal positive test scales.
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = (bits & 0x007f_ffff) >> 13;
        if exp <= 0 {
            sign
        } else if exp >= 31 {
            sign | 0x7c00
        } else {
            sign | ((exp as u16) << 10) | (mant as u16)
        }
    }

    fn dequant_q4_k(raw: &[u8]) -> Vec<f32> {
        let mut out = vec![0.0f32; (raw.len() / Q4_K_BLOCK_BYTES) * QK_K];
        for (b, block) in raw.chunks_exact(Q4_K_BLOCK_BYTES).enumerate() {
            let d = read_f16(&block[0..2]);
            let dmin = read_f16(&block[2..4]);
            let scales = &block[4..16];
            let qs = &block[16..144];
            let dst = &mut out[b * QK_K..(b + 1) * QK_K];
            for c in 0..4 {
                let chunk = &qs[c * 32..(c + 1) * 32];
                let (sc0, m0) = get_scale_min_k4(c * 2, scales);
                let (sc1, m1) = get_scale_min_k4(c * 2 + 1, scales);
                for l in 0..32 {
                    dst[c * 64 + l] = d * sc0 as f32 * (chunk[l] & 0x0f) as f32 - dmin * m0 as f32;
                    dst[c * 64 + 32 + l] =
                        d * sc1 as f32 * (chunk[l] >> 4) as f32 - dmin * m1 as f32;
                }
            }
        }
        out
    }

    fn dequant_q5_k(raw: &[u8]) -> Vec<f32> {
        let mut out = vec![0.0f32; (raw.len() / Q5_K_BLOCK_BYTES) * QK_K];
        for (b, block) in raw.chunks_exact(Q5_K_BLOCK_BYTES).enumerate() {
            let d = read_f16(&block[0..2]);
            let dmin = read_f16(&block[2..4]);
            let scales = &block[4..16];
            let qh = &block[16..48];
            let qs = &block[48..176];
            let dst = &mut out[b * QK_K..(b + 1) * QK_K];
            for c in 0..4 {
                let chunk = &qs[c * 32..(c + 1) * 32];
                let (sc0, m0) = get_scale_min_k4(c * 2, scales);
                let (sc1, m1) = get_scale_min_k4(c * 2 + 1, scales);
                let u0 = 1u8 << (c * 2);
                let u1 = 1u8 << (c * 2 + 1);
                for l in 0..32 {
                    let h0 = if (qh[l] & u0) != 0 { 16 } else { 0 };
                    let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                    dst[c * 64 + l] =
                        d * sc0 as f32 * ((chunk[l] & 0x0f) + h0) as f32 - dmin * m0 as f32;
                    dst[c * 64 + 32 + l] =
                        d * sc1 as f32 * ((chunk[l] >> 4) + h1) as f32 - dmin * m1 as f32;
                }
            }
        }
        out
    }

    fn dequant_q6_k(raw: &[u8]) -> Vec<f32> {
        let mut out = vec![0.0f32; (raw.len() / Q6_K_BLOCK_BYTES) * QK_K];
        for (b, block) in raw.chunks_exact(Q6_K_BLOCK_BYTES).enumerate() {
            let ql = &block[0..128];
            let qh = &block[128..192];
            let scales = &block[192..208];
            let d = read_f16(&block[208..210]);
            let dst = &mut out[b * QK_K..(b + 1) * QK_K];
            for half in 0..2 {
                let ql = &ql[half * 64..(half + 1) * 64];
                let qh = &qh[half * 32..(half + 1) * 32];
                let sc = &scales[half * 8..(half + 1) * 8];
                let y = &mut dst[half * 128..(half + 1) * 128];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = ((ql[l] & 0x0f) | ((qh[l] & 3) << 4)) as i8 - 32;
                    let q2 = ((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                    let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                    let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                    y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                    y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                    y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                    y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                }
            }
        }
        out
    }

    fn make_acts(m: usize, k: usize) -> (Vec<f32>, QuantizedRows) {
        let mut x = vec![0.0f32; m * k];
        for (idx, v) in x.iter_mut().enumerate() {
            *v = ((idx as f32 * 0.137).sin()) * 1.7;
        }
        let mut act = QuantizedRows::default();
        act.quantize(&x, m, k);
        // Reconstruct the exact quantized activation values so the F32 matmul
        // reference validates every bit/scale/min term to floating-point precision.
        let mut x_deq = vec![0.0f32; m * k];
        for i in 0..m {
            let (xq, xs) = act.row(i);
            for g in 0..act.groups {
                for l in 0..GROUP {
                    x_deq[i * k + g * GROUP + l] = xs[g] * (xq[g * GROUP + l] as f32);
                }
            }
        }
        (x_deq, act)
    }

    fn reference_f32_matmul(x: &[f32], w_nk: &[f32], bias: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = bias[j];
                for l in 0..k {
                    acc += x[i * k + l] * w_nk[j * k + l];
                }
                y[i * n + j] = acc;
            }
        }
        y
    }

    #[test]
    fn q4_k_native_kernel_matches_scalar_and_f32_reference() {
        let (m, k, n) = (3, 512, 19);
        let nb = k / QK_K;
        let mut raw = vec![0u8; n * nb * Q4_K_BLOCK_BYTES];
        let mut seed = 0x1234_5678u32;
        let mut next_u8 = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        for j in 0..n {
            for b in 0..nb {
                let off = (j * nb + b) * Q4_K_BLOCK_BYTES;
                raw[off..off + 2].copy_from_slice(&f32_to_f16(0.03 + 0.005 * (b as f32)).to_le_bytes());
                raw[off + 2..off + 4].copy_from_slice(&f32_to_f16(0.02 + 0.003 * (j as f32)).to_le_bytes());
                for byte in &mut raw[off + 4..off + Q4_K_BLOCK_BYTES] {
                    *byte = next_u8();
                }
            }
        }
        let (x, act) = make_acts(m, k);
        let bias: Vec<f32> = (0..n).map(|j| (j as f32) * 0.07 - 0.5).collect();
        let mat = Q4KMatrix::from_owned(k, n, Arc::from(raw.as_slice())).unwrap();

        let mut y_simd = vec![0.0f32; m * n];
        matmul_q4_k_cols(&act, &mat, Some(&bias), &mut y_simd, m, 0, n, false);

        let mut y_scalar = vec![0.0f32; m * n];
        with_half_sums(&act, m, |hs| unsafe {
            matmul_q4_k_scalar(&act, hs, &mat, bias.as_ptr(), y_scalar.as_mut_ptr(), m, 0, n, false);
        });

        let w_f32 = dequant_q4_k(&raw);
        let y_ref = reference_f32_matmul(&x, &w_f32, &bias, m, k, n);

        for idx in 0..m * n {
            assert!(
                (y_simd[idx] - y_scalar[idx]).abs() < 1e-3,
                "Q4_K simd vs scalar mismatch at {idx}: {} vs {}",
                y_simd[idx],
                y_scalar[idx]
            );
            let tol = 0.02 * y_ref[idx].abs().max(1.0);
            assert!(
                (y_simd[idx] - y_ref[idx]).abs() < tol,
                "Q4_K simd vs f32 ref mismatch at {idx}: {} vs {} (tol {tol})",
                y_simd[idx],
                y_ref[idx]
            );
        }
    }

    #[test]
    fn q5_k_native_kernel_matches_scalar_and_f32_reference() {
        let (m, k, n) = (3, 512, 17);
        let nb = k / QK_K;
        let mut raw = vec![0u8; n * nb * Q5_K_BLOCK_BYTES];
        let mut seed = 0x9e37_79b9u32;
        let mut next_u8 = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        for j in 0..n {
            for b in 0..nb {
                let off = (j * nb + b) * Q5_K_BLOCK_BYTES;
                raw[off..off + 2].copy_from_slice(&f32_to_f16(0.025 + 0.004 * (b as f32)).to_le_bytes());
                raw[off + 2..off + 4].copy_from_slice(&f32_to_f16(0.015 + 0.002 * (j as f32)).to_le_bytes());
                for byte in &mut raw[off + 4..off + Q5_K_BLOCK_BYTES] {
                    *byte = next_u8();
                }
            }
        }
        let (x, act) = make_acts(m, k);
        let bias: Vec<f32> = (0..n).map(|j| (j as f32) * 0.05 - 0.3).collect();
        let mat = Q5KMatrix::from_owned(k, n, Arc::from(raw.as_slice())).unwrap();

        let mut y_simd = vec![0.0f32; m * n];
        matmul_q5_k_cols(&act, &mat, Some(&bias), &mut y_simd, m, 0, n, false);

        let mut y_scalar = vec![0.0f32; m * n];
        with_half_sums(&act, m, |hs| unsafe {
            matmul_q5_k_scalar(&act, hs, &mat, bias.as_ptr(), y_scalar.as_mut_ptr(), m, 0, n, false);
        });

        let w_f32 = dequant_q5_k(&raw);
        let y_ref = reference_f32_matmul(&x, &w_f32, &bias, m, k, n);

        for idx in 0..m * n {
            assert!(
                (y_simd[idx] - y_scalar[idx]).abs() < 1e-3,
                "Q5_K simd vs scalar mismatch at {idx}: {} vs {}",
                y_simd[idx],
                y_scalar[idx]
            );
            let tol = 0.02 * y_ref[idx].abs().max(1.0);
            assert!(
                (y_simd[idx] - y_ref[idx]).abs() < tol,
                "Q5_K simd vs f32 ref mismatch at {idx}: {} vs {} (tol {tol})",
                y_simd[idx],
                y_ref[idx]
            );
        }
    }

    #[test]
    fn q6_k_native_kernel_matches_scalar_and_f32_reference() {
        let (m, k, n) = (3, 512, 17);
        let nb = k / QK_K;
        let mut raw = vec![0u8; n * nb * Q6_K_BLOCK_BYTES];
        let mut seed = 0xdead_beefu32;
        let mut next_u8 = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        for j in 0..n {
            for b in 0..nb {
                let off = (j * nb + b) * Q6_K_BLOCK_BYTES;
                for byte in &mut raw[off..off + 208] {
                    *byte = next_u8();
                }
                raw[off + 208..off + 210]
                    .copy_from_slice(&f32_to_f16(0.015 + 0.002 * (b as f32)).to_le_bytes());
            }
        }
        let (x, act) = make_acts(m, k);
        let bias: Vec<f32> = (0..n).map(|j| (j as f32) * 0.03 - 0.2).collect();
        let mat = Q6KMatrix::from_owned(k, n, Arc::from(raw.as_slice())).unwrap();

        let mut y_simd = vec![0.0f32; m * n];
        matmul_q6_k_cols(&act, &mat, Some(&bias), &mut y_simd, m, 0, n, false);

        let mut y_scalar = vec![0.0f32; m * n];
        with_half_sums(&act, m, |hs| unsafe {
            matmul_q6_k_scalar(&act, hs, &mat, bias.as_ptr(), y_scalar.as_mut_ptr(), m, 0, n, false);
        });

        let w_f32 = dequant_q6_k(&raw);
        let y_ref = reference_f32_matmul(&x, &w_f32, &bias, m, k, n);

        for idx in 0..m * n {
            assert!(
                (y_simd[idx] - y_scalar[idx]).abs() < 1e-3,
                "Q6_K simd vs scalar mismatch at {idx}: {} vs {}",
                y_simd[idx],
                y_scalar[idx]
            );
            let tol = 0.02 * y_ref[idx].abs().max(1.0);
            assert!(
                (y_simd[idx] - y_ref[idx]).abs() < tol,
                "Q6_K simd vs f32 ref mismatch at {idx}: {} vs {} (tol {tol})",
                y_simd[idx],
                y_ref[idx]
            );
        }
    }
}
