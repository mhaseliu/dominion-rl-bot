//! Pure-Rust CPU inference for the trained `DominionTransformer` (`DOMRL001` flat f32 weights).
//!
//! Zero external ML runtime or GPU dependencies: executes the exact 4-layer Pre-LN Transformer
//! forward pass over the 18 tokens (`17` supply piles + `1` global token) in a few milliseconds
//! on a single CPU core.

use std::fs;
use std::path::Path;

use crate::card::{ACTION_PASS, NUM_ACTIONS, NUM_PILES};
use crate::obs::{Observation, GLOBAL_FEAT_DIM, PILE_FEAT_DIM};

const MAGIC: &[u8; 8] = b"DOMRL001";
const DTYPE_F32: u32 = 0;
const LAYER_NORM_EPS: f32 = 1e-5;

#[derive(Debug, Clone)]
pub struct RlModelConfig {
    pub num_piles: usize,
    pub pile_feat_dim: usize,
    pub global_feat_dim: usize,
    pub card_vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub ffn_dim: usize,
}

#[derive(Debug, Clone)]
struct TransformerBlockWeights {
    norm1_w: Vec<f32>, // [d]
    norm1_b: Vec<f32>, // [d]
    qkv_w: Vec<f32>,   // [3*d, d]
    qkv_b: Vec<f32>,   // [3*d]
    proj_w: Vec<f32>,  // [d, d]
    proj_b: Vec<f32>,  // [d]
    norm2_w: Vec<f32>, // [d]
    norm2_b: Vec<f32>, // [d]
    fc1_w: Vec<f32>,   // [ffn, d]
    fc1_b: Vec<f32>,   // [ffn]
    fc2_w: Vec<f32>,   // [d, ffn]
    fc2_b: Vec<f32>,   // [d]
}

#[derive(Debug, Clone)]
pub struct RlModel {
    pub cfg: RlModelConfig,
    global_bias: Vec<f32>,       // [d]
    pile_proj_w: Vec<f32>,       // [d, pile_feat_dim]
    pile_proj_b: Vec<f32>,       // [d]
    card_id_emb: Vec<f32>,       // [vocab, d]
    global_proj_w: Vec<f32>,     // [d, global_feat_dim]
    global_proj_b: Vec<f32>,     // [d]
    blocks: Vec<TransformerBlockWeights>,
    final_norm_w: Vec<f32>,      // [d]
    final_norm_b: Vec<f32>,      // [d]
    pile_policy_w: Vec<f32>,     // [d]
    pile_policy_b: f32,
    pass_policy_w: Vec<f32>,     // [d]
    pass_policy_b: f32,
    value_fc1_w: Vec<f32>,       // [d/2, d]
    value_fc1_b: Vec<f32>,       // [d/2]
    value_fc2_w: Vec<f32>,       // [d/2]
    value_fc2_b: f32,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.pos + n > self.bytes.len() {
            return Err(format!(
                "Unexpected EOF reading {} bytes at offset {} (len={})",
                n,
                self.pos,
                self.bytes.len()
            ));
        }
        let slice = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32_vec(&mut self, len: usize) -> Result<Vec<f32>, String> {
        let b = self.read_bytes(len * 4)?;
        let mut out = Vec::with_capacity(len);
        for chunk in b.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

impl RlModel {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path_ref = path.as_ref();
        let bytes = fs::read(path_ref)
            .map_err(|e| format!("Failed to read RL weights '{}': {}", path_ref.display(), e))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut cur = Cursor::new(bytes);
        let magic = cur.read_bytes(8)?;
        if magic != MAGIC {
            return Err("Invalid RL weights header magic (expected DOMRL001)".to_string());
        }
        let num_piles = cur.read_u32()? as usize;
        let pile_feat_dim = cur.read_u32()? as usize;
        let global_feat_dim = cur.read_u32()? as usize;
        let card_vocab_size = cur.read_u32()? as usize;
        let d_model = cur.read_u32()? as usize;
        let n_heads = cur.read_u32()? as usize;
        let n_layers = cur.read_u32()? as usize;
        let ffn_dim = cur.read_u32()? as usize;
        let dtype_code = cur.read_u32()?;

        if dtype_code != DTYPE_F32 {
            return Err(format!("Unsupported RL weights dtype code {}", dtype_code));
        }
        if num_piles != NUM_PILES || pile_feat_dim != PILE_FEAT_DIM || global_feat_dim != GLOBAL_FEAT_DIM {
            return Err(format!(
                "Observation shape mismatch: weights expect ({}, {}, {}), engine uses ({}, {}, {})",
                num_piles, pile_feat_dim, global_feat_dim, NUM_PILES, PILE_FEAT_DIM, GLOBAL_FEAT_DIM
            ));
        }
        if d_model == 0 || n_heads == 0 || d_model % n_heads != 0 || d_model % 2 != 0 {
            return Err(format!(
                "Invalid Transformer dimensions d_model={}, n_heads={}",
                d_model, n_heads
            ));
        }

        let d = d_model;
        let global_bias = cur.read_f32_vec(d)?;
        let pile_proj_w = cur.read_f32_vec(d * pile_feat_dim)?;
        let pile_proj_b = cur.read_f32_vec(d)?;
        let card_id_emb = cur.read_f32_vec(card_vocab_size * d)?;
        let global_proj_w = cur.read_f32_vec(d * global_feat_dim)?;
        let global_proj_b = cur.read_f32_vec(d)?;

        let mut blocks = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            blocks.push(TransformerBlockWeights {
                norm1_w: cur.read_f32_vec(d)?,
                norm1_b: cur.read_f32_vec(d)?,
                qkv_w: cur.read_f32_vec(3 * d * d)?,
                qkv_b: cur.read_f32_vec(3 * d)?,
                proj_w: cur.read_f32_vec(d * d)?,
                proj_b: cur.read_f32_vec(d)?,
                norm2_w: cur.read_f32_vec(d)?,
                norm2_b: cur.read_f32_vec(d)?,
                fc1_w: cur.read_f32_vec(ffn_dim * d)?,
                fc1_b: cur.read_f32_vec(ffn_dim)?,
                fc2_w: cur.read_f32_vec(d * ffn_dim)?,
                fc2_b: cur.read_f32_vec(d)?,
            });
        }

        let final_norm_w = cur.read_f32_vec(d)?;
        let final_norm_b = cur.read_f32_vec(d)?;
        let pile_policy_w = cur.read_f32_vec(d)?;
        let pile_policy_b = cur.read_f32()?;
        let pass_policy_w = cur.read_f32_vec(d)?;
        let pass_policy_b = cur.read_f32()?;
        let value_fc1_w = cur.read_f32_vec((d / 2) * d)?;
        let value_fc1_b = cur.read_f32_vec(d / 2)?;
        let value_fc2_w = cur.read_f32_vec(d / 2)?;
        let value_fc2_b = cur.read_f32()?;

        if cur.pos != bytes.len() {
            return Err(format!(
                "Trailing bytes in RL weights file: read {}, file len {}",
                cur.pos,
                bytes.len()
            ));
        }

        Ok(Self {
            cfg: RlModelConfig {
                num_piles,
                pile_feat_dim,
                global_feat_dim,
                card_vocab_size,
                d_model,
                n_heads,
                n_layers,
                ffn_dim,
            },
            global_bias,
            pile_proj_w,
            pile_proj_b,
            card_id_emb,
            global_proj_w,
            global_proj_b,
            blocks,
            final_norm_w,
            final_norm_b,
            pile_policy_w,
            pile_policy_b,
            pass_policy_w,
            pass_policy_b,
            value_fc1_w,
            value_fc1_b,
            value_fc2_w,
            value_fc2_b,
        })
    }

    /// Runs an exact forward pass on `obs` and returns `(raw_logits[18], value_estimate)`.
    pub fn forward(&self, obs: &Observation) -> ([f32; NUM_ACTIONS], f32) {
        let seq = NUM_PILES + 1; // 18
        let d = self.cfg.d_model;
        let n_heads = self.cfg.n_heads;
        let head_dim = d / n_heads;
        let ffn = self.cfg.ffn_dim;
        let scale = (head_dim as f32).sqrt().recip();

        // Token buffer: [seq, d]
        let mut x = vec![0.0f32; seq * d];

        // 17 pile tokens: pile_proj(pile_feats[s]) + card_id_emb[card_ids[s]]
        for s in 0..NUM_PILES {
            let cid = obs.card_ids[s] as usize;
            debug_assert!(cid < self.cfg.card_vocab_size);
            let emb = &self.card_id_emb[cid * d..(cid + 1) * d];
            let dst = &mut x[s * d..(s + 1) * d];
            linear_vec(
                &obs.pile_feats[s],
                &self.pile_proj_w,
                &self.pile_proj_b,
                d,
                PILE_FEAT_DIM,
                dst,
            );
            for i in 0..d {
                dst[i] += emb[i];
            }
        }

        // 1 global token at index 17: global_proj(global_feats) + global_bias
        {
            let dst = &mut x[NUM_PILES * d..(NUM_PILES + 1) * d];
            linear_vec(
                &obs.global_feats,
                &self.global_proj_w,
                &self.global_proj_b,
                d,
                GLOBAL_FEAT_DIM,
                dst,
            );
            for i in 0..d {
                dst[i] += self.global_bias[i];
            }
        }

        // Reusable scratch buffers across layers
        let mut h = vec![0.0f32; seq * d];
        let mut qkv = vec![0.0f32; seq * 3 * d];
        let mut attn_out = vec![0.0f32; seq * d];
        let mut proj_out = vec![0.0f32; seq * d];
        let mut ffn_mid = vec![0.0f32; seq * ffn];
        let mut ffn_out = vec![0.0f32; seq * d];
        let mut scores = vec![0.0f32; seq];

        for blk in &self.blocks {
            // Pre-LN 1 + batched QKV projection (reads qkv_w once across all 18 tokens)
            for s in 0..seq {
                layer_norm(
                    &x[s * d..(s + 1) * d],
                    &blk.norm1_w,
                    &blk.norm1_b,
                    &mut h[s * d..(s + 1) * d],
                );
            }
            linear_seq(&h, &blk.qkv_w, &blk.qkv_b, seq, 3 * d, d, &mut qkv);

            // Multi-head Scaled Dot-Product Attention (unmasked, bidirectional across 18 tokens)
            for s in 0..seq {
                let out_s = &mut attn_out[s * d..(s + 1) * d];
                for head in 0..n_heads {
                    let h_off = head * head_dim;
                    let q_vec = &qkv[s * 3 * d + h_off..s * 3 * d + h_off + head_dim];

                    let mut max_score = f32::NEG_INFINITY;
                    for t in 0..seq {
                        let k_vec = &qkv[t * 3 * d + d + h_off..t * 3 * d + d + h_off + head_dim];
                        let sc = dot_slice(q_vec, k_vec) * scale;
                        scores[t] = sc;
                        if sc > max_score {
                            max_score = sc;
                        }
                    }

                    let mut sum_exp = 0.0f32;
                    for sc in &mut scores {
                        let e = (*sc - max_score).exp();
                        *sc = e;
                        sum_exp += e;
                    }
                    let inv_sum = sum_exp.recip();
                    for sc in &mut scores {
                        *sc *= inv_sum;
                    }

                    let dst = &mut out_s[h_off..h_off + head_dim];
                    dst.fill(0.0);
                    for t in 0..seq {
                        let w = scores[t];
                        let v_vec =
                            &qkv[t * 3 * d + 2 * d + h_off..t * 3 * d + 2 * d + h_off + head_dim];
                        for i in 0..head_dim {
                            dst[i] += w * v_vec[i];
                        }
                    }
                }
            }

            // Batched output projection + residual
            linear_seq(&attn_out, &blk.proj_w, &blk.proj_b, seq, d, d, &mut proj_out);
            for i in 0..seq * d {
                x[i] += proj_out[i];
            }

            // Pre-LN 2 + batched FFN (tanh-approximate GELU) + residual
            for s in 0..seq {
                layer_norm(
                    &x[s * d..(s + 1) * d],
                    &blk.norm2_w,
                    &blk.norm2_b,
                    &mut h[s * d..(s + 1) * d],
                );
            }
            linear_seq(&h, &blk.fc1_w, &blk.fc1_b, seq, ffn, d, &mut ffn_mid);
            for v in &mut ffn_mid {
                *v = gelu_tanh(*v);
            }
            linear_seq(&ffn_mid, &blk.fc2_w, &blk.fc2_b, seq, d, ffn, &mut ffn_out);
            for i in 0..seq * d {
                x[i] += ffn_out[i];
            }
        }

        // Final LayerNorm on all 18 tokens
        for s in 0..seq {
            layer_norm(
                &x[s * d..(s + 1) * d],
                &self.final_norm_w,
                &self.final_norm_b,
                &mut h[s * d..(s + 1) * d],
            );
        }

        // Policy head: 17 pile tokens + 1 pass logit from global token
        let mut logits = [0.0f32; NUM_ACTIONS];
        for s in 0..NUM_PILES {
            logits[s] = dot_slice(&self.pile_policy_w, &h[s * d..(s + 1) * d]) + self.pile_policy_b;
        }
        let glob_h = &h[NUM_PILES * d..(NUM_PILES + 1) * d];
        logits[ACTION_PASS] = dot_slice(&self.pass_policy_w, glob_h) + self.pass_policy_b;

        // Value head: Linear(d -> d/2) -> exact GELU -> Linear(d/2 -> 1)
        let v_dim = d / 2;
        let mut v_mid = vec![0.0f32; v_dim];
        linear_vec(glob_h, &self.value_fc1_w, &self.value_fc1_b, v_dim, d, &mut v_mid);
        for v in &mut v_mid {
            *v = gelu_exact(*v);
        }
        let value = dot_slice(&self.value_fc2_w, &v_mid) + self.value_fc2_b;

        (logits, value)
    }

    /// Selects the highest-logit legal action in `obs` and returns `(action, value)`.
    pub fn select_greedy(&self, obs: &Observation) -> (usize, f32) {
        let (logits, value) = self.forward(obs);
        let mut best_action = ACTION_PASS;
        let mut best_logit = f32::NEG_INFINITY;
        for a in 0..NUM_ACTIONS {
            if obs.legal_mask[a] && logits[a] > best_logit {
                best_logit = logits[a];
                best_action = a;
            }
        }
        (best_action, value)
    }
}

#[inline]
fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks_a = a.chunks_exact(4);
    let chunks_b = b.chunks_exact(4);
    let rem_a = chunks_a.remainder();
    let rem_b = chunks_b.remainder();
    for (ca, cb) in chunks_a.zip(chunks_b) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&x, &y) in rem_a.iter().zip(rem_b.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
fn linear_vec(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    out_dim: usize,
    in_dim: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), in_dim);
    debug_assert_eq!(b.len(), out_dim);
    debug_assert_eq!(out.len(), out_dim);
    debug_assert_eq!(w.len(), out_dim * in_dim);
    for row in 0..out_dim {
        let w_row = &w[row * in_dim..(row + 1) * in_dim];
        out[row] = dot_slice(w_row, x) + b[row];
    }
}

/// Applies `Linear(in_dim -> out_dim)` to all `seq` tokens while reading each weight row once
/// from cache/RAM instead of streaming `w` `seq` times.
#[inline]
fn linear_seq(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    seq: usize,
    out_dim: usize,
    in_dim: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), seq * in_dim);
    debug_assert_eq!(out.len(), seq * out_dim);
    debug_assert_eq!(b.len(), out_dim);
    debug_assert_eq!(w.len(), out_dim * in_dim);
    for row in 0..out_dim {
        let w_row = &w[row * in_dim..(row + 1) * in_dim];
        let bias = b[row];
        for s in 0..seq {
            let x_s = &x[s * in_dim..(s + 1) * in_dim];
            out[s * out_dim + row] = dot_slice(w_row, x_s) + bias;
        }
    }
}

#[inline]
fn layer_norm(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
    let n = x.len() as f32;
    let mut mean = 0.0f32;
    for &v in x {
        mean += v;
    }
    mean /= n;

    let mut var = 0.0f32;
    for &v in x {
        let diff = v - mean;
        var += diff * diff;
    }
    var /= n;
    let inv_std = (var + LAYER_NORM_EPS).sqrt().recip();

    for i in 0..x.len() {
        out[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    }
}

/// Exact match for PyTorch `F.gelu(x, approximate="tanh")`.
#[inline]
fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
    let inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// Exact match for PyTorch `nn.GELU()` (`0.5 * x * (1 + erf(x / sqrt(2)))`).
#[inline]
fn gelu_exact(x: f32) -> f32 {
    const INV_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    0.5 * x * (1.0 + erf_approx(x * INV_SQRT_2))
}

/// Abramowitz & Stegun 7.1.26 approximation of `erf(x)` (max error <= 1.5e-7).
#[inline]
fn erf_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = t
        * (0.254829592
            + t * (-0.284496736
                + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::FIRST_GAME_BOARD;
    use crate::state::{GameState, DEFAULT_MAX_TURNS_PER_PLAYER};
    use serde::Deserialize;
    use std::time::Instant;

    #[derive(Deserialize)]
    struct ParityCase {
        card_ids: Vec<u8>,
        pile_feats: Vec<Vec<f32>>,
        global_feats: Vec<f32>,
        legal_mask: Vec<bool>,
        logits: Vec<f32>,
        value: f32,
        action: usize,
    }

    #[derive(Deserialize)]
    struct ParityFixture {
        weights_path: String,
        cases: Vec<ParityCase>,
    }

    #[test]
    fn rl_model_rejects_bad_magic() {
        assert!(RlModel::from_bytes(b"BADMAGIC1234567890").is_err());
    }

    #[test]
    fn rl_model_permutation_equivariance_and_speed_when_weights_present() {
        let path = Path::new("runs/gb10_base2e_3m_20m_seed2/rl_bot_20m.bin");
        if !path.exists() {
            return;
        }
        let model = RlModel::load(path).expect("load 20M weights");
        let state = GameState::new_with_board(FIRST_GAME_BOARD, 42, DEFAULT_MAX_TURNS_PER_PLAYER);
        let obs = Observation::from_state(&state, 0);
        let (logits, val) = model.forward(&obs);

        // Permute the 10 kingdom slots (7..17) in reverse order; logits must follow and value stay invariant.
        let mut perm_obs = obs.clone();
        for i in 0..10 {
            let src = 7 + i;
            let dst = 16 - i;
            perm_obs.card_ids[dst] = obs.card_ids[src];
            perm_obs.pile_feats[dst] = obs.pile_feats[src];
            perm_obs.legal_mask[dst] = obs.legal_mask[src];
        }
        let (perm_logits, perm_val) = model.forward(&perm_obs);
        for i in 0..7 {
            assert!((logits[i] - perm_logits[i]).abs() < 1e-4);
        }
        for i in 0..10 {
            assert!((logits[7 + i] - perm_logits[16 - i]).abs() < 1e-4);
        }
        assert!((logits[ACTION_PASS] - perm_logits[ACTION_PASS]).abs() < 1e-4);
        assert!((val - perm_val).abs() < 1e-4);

        let n = 50;
        let t0 = Instant::now();
        for _ in 0..n {
            std::hint::black_box(model.forward(&obs));
        }
        let ms_per_call = t0.elapsed().as_secs_f64() * 1000.0 / (n as f64);
        eprintln!("Pure-Rust 3.23M Transformer forward: {:.2} ms/move", ms_per_call);
    }

    #[test]
    fn rl_model_matches_pytorch_fixture_if_provided() {
        let Ok(fix_path) = std::env::var("RL_PARITY_FIXTURE") else {
            return;
        };
        let raw = fs::read_to_string(&fix_path).expect("read RL_PARITY_FIXTURE");
        let fix: ParityFixture = serde_json::from_str(&raw).expect("parse RL_PARITY_FIXTURE");
        let model = RlModel::load(&fix.weights_path).expect("load weights");

        let mut max_logit_diff = 0.0f32;
        let mut max_val_diff = 0.0f32;
        for (idx, c) in fix.cases.iter().enumerate() {
            let mut card_ids = [0u8; NUM_PILES];
            card_ids.copy_from_slice(&c.card_ids);
            let mut pile_feats = [[0.0f32; PILE_FEAT_DIM]; NUM_PILES];
            for s in 0..NUM_PILES {
                pile_feats[s].copy_from_slice(&c.pile_feats[s]);
            }
            let mut global_feats = [0.0f32; GLOBAL_FEAT_DIM];
            global_feats.copy_from_slice(&c.global_feats);
            let mut legal_mask = [false; NUM_ACTIONS];
            legal_mask.copy_from_slice(&c.legal_mask);

            let obs = Observation {
                seat: 0,
                card_ids,
                pile_feats,
                global_feats,
                legal_mask,
            };
            let (logits, val) = model.forward(&obs);
            let (action, _) = model.select_greedy(&obs);
            assert_eq!(action, c.action, "Greedy action mismatch on case {}", idx);
            for a in 0..NUM_ACTIONS {
                let d = (logits[a] - c.logits[a]).abs();
                if d > max_logit_diff {
                    max_logit_diff = d;
                }
            }
            let vd = (val - c.value).abs();
            if vd > max_val_diff {
                max_val_diff = vd;
            }
        }
        eprintln!(
            "PyTorch vs Rust parity across {} real states: max_logit_diff={:.2e}, max_val_diff={:.2e}",
            fix.cases.len(),
            max_logit_diff,
            max_val_diff
        );
        assert!(max_logit_diff < 1e-4, "logit diff too large: {}", max_logit_diff);
        assert!(max_val_diff < 1e-4, "value diff too large: {}", max_val_diff);
    }
}
