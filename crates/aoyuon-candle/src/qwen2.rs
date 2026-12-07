//! Qwen2 / Qwen2.5 最小前向实现，支持外部环形 KV 注入。
//!
//! 与 `candle-transformers` 的 `qwen2` 不同：
//! - KV 不保存在模型内部，不做 `Tensor::cat` 追加；
//! - 注意力从 [`TokenKv`] 读取「环形窗口 + 草稿路径前缀」；
//! - 当前 Token 的 K/V 由调用方决定写入环形缓存还是草稿临时区。
//!
//! 一期只支持 `q_len == 1` 的逐 Token 前向（Draft 提案所需），
//! Prompt 通过逐 Token ingest 完成。

use std::path::Path;

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{Activation, Embedding, Linear, Module, RmsNorm, VarBuilder};

use crate::ring_buffer::RingBufferKVCache;

/// Qwen2 / Qwen2.5 配置（推理必需字段）。
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen2Config {
    /// 词表大小。
    pub vocab_size: usize,
    /// 隐藏维。
    pub hidden_size: usize,
    /// FFN 中间维。
    pub intermediate_size: usize,
    /// 层数。
    pub num_hidden_layers: usize,
    /// 注意力头数。
    pub num_attention_heads: usize,
    /// KV 头数（GQA）。
    pub num_key_value_heads: usize,
    /// 单个注意力头的维度。
    pub head_dim: usize,
    /// RMSNorm epsilon。
    pub rms_norm_eps: f64,
    /// RoPE base。
    pub rope_theta: f64,
    /// 最大位置数（RoPE 表长度）。
    pub max_position_embeddings: usize,
    /// lm_head 是否与词嵌入共享。
    pub tie_word_embeddings: bool,
}

impl Qwen2Config {
    /// 从 `config.json` 文本解析。
    ///
    /// # Errors
    ///
    /// JSON 非法或缺少必需字段时返回 Candle 错误。
    pub fn from_json_str(text: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| candle_core::Error::Msg(format!("invalid config json: {e}")))?;

        let hidden_size = req_usize(&v, "hidden_size")?;
        let num_attention_heads = req_usize(&v, "num_attention_heads")?;
        let head_dim = match opt_usize(&v, "head_dim") {
            Some(d) => d,
            None => {
                if hidden_size % num_attention_heads != 0 {
                    candle_core::bail!(
                        "hidden_size {hidden_size} is not divisible by num_attention_heads {num_attention_heads}"
                    );
                }
                hidden_size / num_attention_heads
            }
        };

        Ok(Self {
            vocab_size: req_usize(&v, "vocab_size")?,
            hidden_size,
            intermediate_size: req_usize(&v, "intermediate_size")?,
            num_hidden_layers: req_usize(&v, "num_hidden_layers")?,
            num_attention_heads,
            num_key_value_heads: opt_usize(&v, "num_key_value_heads")
                .unwrap_or(num_attention_heads),
            head_dim,
            rms_norm_eps: opt_f64(&v, "rms_norm_eps").unwrap_or(1e-6),
            rope_theta: opt_f64(&v, "rope_theta").unwrap_or(10_000.0),
            max_position_embeddings: opt_usize(&v, "max_position_embeddings").unwrap_or(32_768),
            tie_word_embeddings: v
                .get("tie_word_embeddings")
                .and_then(|x| x.as_bool())
                .unwrap_or(false),
        })
    }

    /// 从 `config.json` 文件解析。
    ///
    /// # Errors
    ///
    /// 文件读取或解析失败时返回 Candle 错误。
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .map_err(|e| candle_core::Error::Msg(format!("read config {}: {e}", path.display())))?;
        Self::from_json_str(&text)
    }
}

fn req_usize(v: &serde_json::Value, key: &str) -> Result<usize> {
    v.get(key)
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .ok_or_else(|| candle_core::Error::Msg(format!("missing or invalid config field `{key}`")))
}

fn opt_usize(v: &serde_json::Value, key: &str) -> Option<usize> {
    v.get(key).and_then(|x| x.as_u64()).map(|x| x as usize)
}

fn opt_f64(v: &serde_json::Value, key: &str) -> Option<f64> {
    v.get(key).and_then(|x| x.as_f64())
}

/// 当前步骤的 KV 读写接口。
///
/// `begin_token` → 逐层 `past_kv` / `write_layer` → `finish_token`。
/// 读取发生在写入之前：环形缓存满时，最旧槽位仍然参与当前 Token 的注意力，
/// 写入完成后才被覆盖。
pub(crate) trait TokenKv {
    /// 当前 Token 的写入槽位（不推进游标）。
    fn begin_token(&mut self) -> Result<usize>;

    /// 读取某层历史 K/V（`[1, H_kv, T, D]`）；无历史时返回 `None`。
    fn past_kv(&self, layer: usize) -> Result<Option<(Tensor, Tensor)>>;

    /// 写入某层当前 Token 的 K/V（`[1, H_kv, 1, D]`）。
    fn write_layer(&mut self, layer: usize, slot: usize, k: &Tensor, v: &Tensor) -> Result<()>;

    /// 推进游标并记录绝对位置。
    fn finish_token(&mut self, slot: usize, abs_pos: u64) -> Result<()>;
}

/// 草稿路径的临时 KV：固定 `max_len`，每次提案前 reset。
pub(crate) struct ScratchKv {
    k: Vec<Tensor>,
    v: Vec<Tensor>,
    len: usize,
    max_len: usize,
}

impl ScratchKv {
    pub(crate) fn new(
        num_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_len: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        if max_len == 0 {
            candle_core::bail!("scratch kv max_len must be non-zero");
        }
        let mut k = Vec::with_capacity(num_layers);
        let mut v = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            k.push(Tensor::zeros(
                (max_len, n_kv_heads, head_dim),
                dtype,
                device,
            )?);
            v.push(Tensor::zeros(
                (max_len, n_kv_heads, head_dim),
                dtype,
                device,
            )?);
        }
        Ok(Self {
            k,
            v,
            len: 0,
            max_len,
        })
    }

    pub(crate) fn reset(&mut self) {
        self.len = 0;
    }
}

impl TokenKv for ScratchKv {
    fn begin_token(&mut self) -> Result<usize> {
        if self.len >= self.max_len {
            candle_core::bail!(
                "scratch kv overflow: len {}, max {}",
                self.len,
                self.max_len
            );
        }
        Ok(self.len)
    }

    fn past_kv(&self, layer: usize) -> Result<Option<(Tensor, Tensor)>> {
        if self.len == 0 {
            return Ok(None);
        }
        let k = as_bhtd(&self.k[layer].narrow(0, 0, self.len)?)?;
        let v = as_bhtd(&self.v[layer].narrow(0, 0, self.len)?)?;
        Ok(Some((k, v)))
    }

    fn write_layer(&mut self, layer: usize, slot: usize, k: &Tensor, v: &Tensor) -> Result<()> {
        let k2 = k.squeeze(0)?.squeeze(1)?;
        let v2 = v.squeeze(0)?.squeeze(1)?;
        self.k[layer].slice_set(&k2.unsqueeze(0)?, 0, slot)?;
        self.v[layer].slice_set(&v2.unsqueeze(0)?, 0, slot)?;
        Ok(())
    }

    fn finish_token(&mut self, slot: usize, _abs_pos: u64) -> Result<()> {
        if slot != self.len {
            candle_core::bail!("scratch kv cursor mismatch: begin={slot}, len={}", self.len);
        }
        self.len += 1;
        Ok(())
    }
}

/// 已确认 Token 的环形 KV 写入器。
pub(crate) struct RingKv<'a> {
    pub(crate) ring: &'a mut RingBufferKVCache,
}

impl TokenKv for RingKv<'_> {
    fn begin_token(&mut self) -> Result<usize> {
        Ok(self.ring.begin_write())
    }

    fn past_kv(&self, layer: usize) -> Result<Option<(Tensor, Tensor)>> {
        if self.ring.filled() == 0 {
            return Ok(None);
        }
        let k = as_bhtd(&self.ring.k_window_cat(layer)?)?;
        let v = as_bhtd(&self.ring.v_window_cat(layer)?)?;
        Ok(Some((k, v)))
    }

    fn write_layer(&mut self, layer: usize, slot: usize, k: &Tensor, v: &Tensor) -> Result<()> {
        self.ring.write_layer(layer, slot, k, v)
    }

    fn finish_token(&mut self, slot: usize, abs_pos: u64) -> Result<()> {
        self.ring.finish_write(slot, abs_pos)
    }
}

/// `[T, H, D]` → `[1, H, T, D]`。
fn as_bhtd(x: &Tensor) -> Result<Tensor> {
    let (t, h, d) = x.dims3()?;
    x.reshape((1, t, h, d))?.transpose(1, 2)
}

/// GQA：把 KV 头复制到与 Q 头数一致。
fn repeat_kv(x: Tensor, n_rep: usize) -> Result<Tensor> {
    if n_rep == 1 {
        return Ok(x);
    }
    let (b, h, s, d) = x.dims4()?;
    x.unsqueeze(2)?
        .expand((b, h, n_rep, s, d))?
        .contiguous()?
        .reshape((b, h * n_rep, s, d))
}

fn apply_rope(
    q: &Tensor,
    k: &Tensor,
    abs_pos: usize,
    cos: &Tensor,
    sin: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let cos = cos.narrow(0, abs_pos, 1)?;
    let sin = sin.narrow(0, abs_pos, 1)?;
    let q = candle_nn::rotary_emb::rope(&q.contiguous()?, &cos, &sin)?;
    let k = candle_nn::rotary_emb::rope(&k.contiguous()?, &cos, &sin)?;
    Ok((q, k))
}

/// 单层前向所需的 KV 步骤参数。
#[derive(Debug, Clone, Copy)]
struct KvStep {
    layer: usize,
    abs_pos: usize,
    slot: usize,
}

#[derive(Debug, Clone)]
struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    hidden_size: usize,
}

/// Qwen2 的 q/k/v 投影在部分变体上带 bias；按权重实际内容选择。
fn linear_maybe_bias(in_dim: usize, out_dim: usize, vb: VarBuilder) -> Result<Linear> {
    if vb.contains_tensor("bias") {
        candle_nn::linear(in_dim, out_dim, vb)
    } else {
        candle_nn::linear_no_bias(in_dim, out_dim, vb)
    }
}

impl Attention {
    fn new(cfg: &Qwen2Config, vb: VarBuilder) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let head_dim = cfg.head_dim;
        let q_dim = cfg.num_attention_heads * head_dim;
        let kv_dim = cfg.num_key_value_heads * head_dim;
        if !cfg
            .num_attention_heads
            .is_multiple_of(cfg.num_key_value_heads)
        {
            candle_core::bail!(
                "num_attention_heads {} must be divisible by num_key_value_heads {}",
                cfg.num_attention_heads,
                cfg.num_key_value_heads
            );
        }
        Ok(Self {
            q_proj: linear_maybe_bias(hidden, q_dim, vb.pp("q_proj"))?,
            k_proj: linear_maybe_bias(hidden, kv_dim, vb.pp("k_proj"))?,
            v_proj: linear_maybe_bias(hidden, kv_dim, vb.pp("v_proj"))?,
            o_proj: candle_nn::linear_no_bias(q_dim, hidden, vb.pp("o_proj"))?,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim,
            hidden_size: hidden,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        step: KvStep,
        kv: &mut dyn TokenKv,
        rope: (&Tensor, &Tensor),
    ) -> Result<Tensor> {
        let (b, q_len, _) = xs.dims3()?;
        debug_assert_eq!(q_len, 1, "draft forward only supports one token");

        let q = self
            .q_proj
            .forward(xs)?
            .reshape((b, q_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(xs)?
            .reshape((b, q_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b, q_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        let (cos, sin) = rope;
        let (q, k) = apply_rope(&q, &k, step.abs_pos, cos, sin)?;

        let (k_all, v_all) = match kv.past_kv(step.layer)? {
            None => (k.clone(), v.clone()),
            Some((past_k, past_v)) => (
                Tensor::cat(&[&past_k, &k], 2)?,
                Tensor::cat(&[&past_v, &v], 2)?,
            ),
        };
        kv.write_layer(step.layer, step.slot, &k, &v)?;

        let n_rep = self.num_heads / self.num_kv_heads;
        let k_all = repeat_kv(k_all, n_rep)?;
        let v_all = repeat_kv(v_all, n_rep)?;

        let scale = 1f64 / (self.head_dim as f64).sqrt();
        let attn = (q.matmul(&k_all.transpose(2, 3)?)? * scale)?;
        let attn = candle_nn::ops::softmax_last_dim(&attn)?;
        let out = attn.matmul(&v_all)?;

        out.transpose(1, 2)?
            .reshape((b, q_len, self.hidden_size))?
            .apply(&self.o_proj)
    }
}

#[derive(Debug, Clone)]
struct Mlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl Mlp {
    fn new(cfg: &Qwen2Config, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            gate_proj: candle_nn::linear_no_bias(
                cfg.hidden_size,
                cfg.intermediate_size,
                vb.pp("gate_proj"),
            )?,
            up_proj: candle_nn::linear_no_bias(
                cfg.hidden_size,
                cfg.intermediate_size,
                vb.pp("up_proj"),
            )?,
            down_proj: candle_nn::linear_no_bias(
                cfg.intermediate_size,
                cfg.hidden_size,
                vb.pp("down_proj"),
            )?,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let gate = xs.apply(&self.gate_proj)?.apply(&Activation::Silu)?;
        let up = xs.apply(&self.up_proj)?;
        (gate * up)?.apply(&self.down_proj)
    }
}

#[derive(Debug, Clone)]
struct Layer {
    self_attn: Attention,
    mlp: Mlp,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
}

impl Layer {
    fn new(cfg: &Qwen2Config, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            self_attn: Attention::new(cfg, vb.pp("self_attn"))?,
            mlp: Mlp::new(cfg, vb.pp("mlp"))?,
            input_layernorm: candle_nn::rms_norm(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("input_layernorm"),
            )?,
            post_attention_layernorm: candle_nn::rms_norm(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
        })
    }

    fn forward(
        &self,
        xs: &Tensor,
        step: KvStep,
        kv: &mut dyn TokenKv,
        rope: (&Tensor, &Tensor),
    ) -> Result<Tensor> {
        let residual = xs;
        let xs = self.input_layernorm.forward(xs)?;
        let xs = self.self_attn.forward(&xs, step, kv, rope)?;
        let xs = (xs + residual)?;
        let residual = &xs;
        let xs = self.post_attention_layernorm.forward(&xs)?;
        let xs = self.mlp.forward(&xs)?;
        residual + xs
    }
}
/// Qwen2 权重 + 单 Token 前向。
///
/// `Clone` 只复制句柄：Candle 的 `Tensor` 内部是 `Arc`，权重不会重复驻留。
#[derive(Debug, Clone)]
struct Qwen2Model {
    embed: Embedding,
    layers: Vec<Layer>,
    norm: RmsNorm,
    lm_head: Linear,
    cos: Tensor,
    sin: Tensor,
    dtype: DType,
    device: Device,
}

impl Qwen2Model {
    fn new(cfg: &Qwen2Config, vb: VarBuilder) -> Result<Self> {
        let vb_m = vb.pp("model");
        let embed = candle_nn::embedding(cfg.vocab_size, cfg.hidden_size, vb_m.pp("embed_tokens"))?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Layer::new(cfg, vb_m.pp("layers").pp(i))?);
        }

        let norm = candle_nn::rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb_m.pp("norm"))?;
        let lm_head = if cfg.tie_word_embeddings || !vb.contains_tensor("lm_head.weight") {
            Linear::new(embed.embeddings().clone(), None)
        } else {
            candle_nn::linear_no_bias(cfg.hidden_size, cfg.vocab_size, vb.pp("lm_head"))?
        };

        let (cos, sin) = build_rope(cfg, vb.device(), vb.dtype())?;

        Ok(Self {
            embed,
            layers,
            norm,
            lm_head,
            cos,
            sin,
            dtype: vb.dtype(),
            device: vb.device().clone(),
        })
    }

    /// 逐 Token 前向：读取 `kv` 中的历史，写入当前 Token 的 K/V，返回 logits。
    fn forward_one(&self, token: u32, abs_pos: u64, kv: &mut dyn TokenKv) -> Result<Tensor> {
        let ids = Tensor::from_vec(vec![token], (1, 1), &self.device)?;
        let mut xs = self.embed.forward(&ids)?;
        let slot = kv.begin_token()?;
        for (i, layer) in self.layers.iter().enumerate() {
            let step = KvStep {
                layer: i,
                abs_pos: abs_pos as usize,
                slot,
            };
            xs = layer.forward(&xs, step, kv, (&self.cos, &self.sin))?;
        }
        kv.finish_token(slot, abs_pos)?;
        let xs = xs.apply(&self.norm)?;
        let logits = xs.apply(&self.lm_head)?;
        logits.squeeze(0)?.squeeze(0)
    }
}

fn build_rope(cfg: &Qwen2Config, device: &Device, dtype: DType) -> Result<(Tensor, Tensor)> {
    let dim = cfg.head_dim;
    let inv_freq: Vec<f32> = (0..dim)
        .step_by(2)
        .map(|i| 1.0f32 / (cfg.rope_theta as f32).powf(i as f32 / dim as f32))
        .collect();
    let half = inv_freq.len();
    let inv_freq = Tensor::from_vec(inv_freq, (1, half), device)?.to_dtype(dtype)?;
    let max = cfg.max_position_embeddings;
    let t = Tensor::arange(0u32, max as u32, device)?
        .to_dtype(dtype)?
        .reshape((max, 1))?;
    let freqs = t.matmul(&inv_freq)?;
    Ok((freqs.cos()?, freqs.sin()?))
}

/// Draft 侧运行时：权重 + 环形 KV + 草稿临时 KV。
///
/// 只维护最近 `window` 个已确认 Token 的 KV；候选路径的 KV 写入
/// [`ScratchKv`]，每次提案后丢弃。
pub struct DraftModel {
    model: Qwen2Model,
    cfg: Qwen2Config,
    ring: RingBufferKVCache,
    scratch: ScratchKv,
    next_abs: u64,
    last_logits: Option<Vec<f32>>,
}

impl DraftModel {
    /// 从 `VarBuilder` 构建（测试与自定义加载路径）。
    ///
    /// # Errors
    ///
    /// 权重缺失、窗口为 0 或张量分配失败时返回 Candle 错误。
    pub fn from_var_builder(
        cfg: Qwen2Config,
        vb: VarBuilder,
        window: usize,
        max_depth: usize,
    ) -> Result<Self> {
        if window == 0 {
            candle_core::bail!("draft window must be non-zero");
        }
        let model = Qwen2Model::new(&cfg, vb)?;
        let ring = RingBufferKVCache::new(
            cfg.num_hidden_layers,
            cfg.num_key_value_heads,
            cfg.head_dim,
            window,
            model.dtype,
            &model.device,
        )?;
        let scratch = ScratchKv::new(
            cfg.num_hidden_layers,
            cfg.num_key_value_heads,
            cfg.head_dim,
            max_depth.max(1),
            model.dtype,
            &model.device,
        )?;
        Ok(Self {
            model,
            cfg,
            ring,
            scratch,
            next_abs: 0,
            last_logits: None,
        })
    }

    /// 派生一个同权重、不同 KV 窗口/深度的实例（权重 `Arc` 共享，不复制）。
    ///
    /// 典型用途：Draft 侧用小窗口（如 50）提案，Main 代理侧用长窗口（如 512）校验，
    /// 两份实例共用同一份权重张量。
    ///
    /// # Errors
    ///
    /// `window` 为 0 或张量分配失败时返回 Candle 错误。
    pub fn fork(&self, window: usize, max_depth: usize) -> Result<Self> {
        if window == 0 {
            candle_core::bail!("draft window must be non-zero");
        }
        let ring = RingBufferKVCache::new(
            self.cfg.num_hidden_layers,
            self.cfg.num_key_value_heads,
            self.cfg.head_dim,
            window,
            self.model.dtype,
            &self.model.device,
        )?;
        let scratch = ScratchKv::new(
            self.cfg.num_hidden_layers,
            self.cfg.num_key_value_heads,
            self.cfg.head_dim,
            max_depth.max(1),
            self.model.dtype,
            &self.model.device,
        )?;
        Ok(Self {
            model: self.model.clone(),
            cfg: self.cfg.clone(),
            ring,
            scratch,
            next_abs: 0,
            last_logits: None,
        })
    }

    /// 模型配置（只读）。
    pub fn config(&self) -> &Qwen2Config {
        &self.cfg
    }

    /// 从 Hugging Face 目录加载（单文件 `model.safetensors`）。
    ///
    /// 目录需包含 `config.json` 与 `model.safetensors`；分片权重暂不支持。
    ///
    /// # Errors
    ///
    /// 配置文件、权重读取或模型构建失败时返回 Candle 错误。
    pub fn from_safetensors(
        model_dir: impl AsRef<Path>,
        window: usize,
        max_depth: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let dir = model_dir.as_ref();
        let cfg = Qwen2Config::from_json_file(dir.join("config.json"))?;
        let data = std::fs::read(dir.join("model.safetensors")).map_err(|e| {
            candle_core::Error::Msg(format!(
                "read {}: {e}",
                dir.join("model.safetensors").display()
            ))
        })?;
        let vb = VarBuilder::from_buffered_safetensors(data, dtype, device)?;
        Self::from_var_builder(cfg, vb, window, max_depth)
    }

    /// Prompt 预热：只保留最后 `window` 个 Token 的 KV。
    ///
    /// # Errors
    ///
    /// `prompt` 为空或前向失败时返回 Candle 错误。
    pub fn prime(&mut self, prompt: &[u32]) -> Result<()> {
        if prompt.is_empty() {
            candle_core::bail!("prompt must not be empty");
        }
        let tail_len = prompt.len().min(self.ring.window());
        let start = (prompt.len() - tail_len) as u64;
        self.ring.reset();
        self.last_logits = None;
        self.next_abs = start;
        self.ingest_at(&prompt[prompt.len() - tail_len..], start)
    }

    /// 写入主槽位刚确认的 Token（绝对位置接在已写入内容之后）。
    ///
    /// # Errors
    ///
    /// 前向失败时返回 Candle 错误。
    pub fn ingest(&mut self, tokens: &[u32]) -> Result<()> {
        let start = self.next_abs;
        self.ingest_at(tokens, start)
    }

    /// 写入 Token 并指定起始绝对位置（RoPE 用）。
    ///
    /// # Errors
    ///
    /// 前向失败时返回 Candle 错误。
    pub fn ingest_at(&mut self, tokens: &[u32], start_abs: u64) -> Result<()> {
        for (i, token) in tokens.iter().enumerate() {
            let abs = start_abs + i as u64;
            let logits = {
                let Self { model, ring, .. } = self;
                model.forward_one(*token, abs, &mut RingKv { ring })?
            };
            self.last_logits = Some(logits.to_dtype(DType::F32)?.to_vec1()?);
        }
        self.next_abs = start_abs + tokens.len() as u64;
        Ok(())
    }

    /// 路径末端的 logits：空路径返回最近一次 ingest 的缓存结果。
    ///
    /// # Errors
    ///
    /// 尚无缓存 logits 或前向失败时返回 Candle 错误。
    pub fn logits_for(&mut self, path: &[u32]) -> Result<Vec<f32>> {
        if path.is_empty() {
            return self.last_logits.clone().ok_or_else(|| {
                candle_core::Error::Msg("no logits yet; call prime/ingest first".into())
            });
        }
        self.scratch.reset();
        let start = self.next_abs;
        let mut last = None;
        for (i, token) in path.iter().enumerate() {
            let logits = {
                let Self { model, scratch, .. } = self;
                model.forward_one(*token, start + i as u64, scratch)?
            };
            last = Some(logits);
        }
        let logits = last.expect("path is non-empty");
        logits.to_dtype(DType::F32)?.to_vec1()
    }

    /// 环形 KV（只读，用于诊断与测试）。
    pub fn ring(&self) -> &RingBufferKVCache {
        &self.ring
    }

    /// 下一个待写入 Token 的绝对位置。
    pub fn next_abs(&self) -> u64 {
        self.next_abs
    }

    /// 最近一次 ingest 的 logits。
    pub fn last_logits(&self) -> Option<&[f32]> {
        self.last_logits.as_deref()
    }
}

impl aoyuon_core::LogitsSource for DraftModel {
    fn logits_for(&mut self, path: &[u32]) -> aoyuon_core::Result<Vec<f32>> {
        DraftModel::logits_for(self, path)
            .map_err(|e| aoyuon_core::CoreError::SourceError(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn tiny_cfg() -> Qwen2Config {
        Qwen2Config {
            vocab_size: 64,
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            max_position_embeddings: 128,
            tie_word_embeddings: true,
        }
    }

    fn put2(
        map: &mut HashMap<String, Tensor>,
        dev: &Device,
        name: &str,
        out_dim: usize,
        in_dim: usize,
    ) {
        let t = Tensor::randn(0f32, 0.02f32, (out_dim, in_dim), dev).unwrap();
        map.insert(name.to_string(), t);
    }

    fn put1(map: &mut HashMap<String, Tensor>, dev: &Device, name: &str, len: usize) {
        let t = Tensor::randn(0f32, 0.02f32, (len,), dev).unwrap();
        map.insert(name.to_string(), t);
    }

    fn put_ones(map: &mut HashMap<String, Tensor>, dev: &Device, name: &str, len: usize) {
        map.insert(
            name.to_string(),
            Tensor::ones((len,), DType::F32, dev).unwrap(),
        );
    }

    fn tiny_weights(cfg: &Qwen2Config) -> HashMap<String, Tensor> {
        let dev = Device::Cpu;
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let mut m = HashMap::new();

        put2(&mut m, &dev, "model.embed_tokens.weight", cfg.vocab_size, h);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            put2(
                &mut m,
                &dev,
                &format!("{p}.self_attn.q_proj.weight"),
                q_dim,
                h,
            );
            put1(&mut m, &dev, &format!("{p}.self_attn.q_proj.bias"), q_dim);
            put2(
                &mut m,
                &dev,
                &format!("{p}.self_attn.k_proj.weight"),
                kv_dim,
                h,
            );
            put1(&mut m, &dev, &format!("{p}.self_attn.k_proj.bias"), kv_dim);
            put2(
                &mut m,
                &dev,
                &format!("{p}.self_attn.v_proj.weight"),
                kv_dim,
                h,
            );
            put1(&mut m, &dev, &format!("{p}.self_attn.v_proj.bias"), kv_dim);
            put2(
                &mut m,
                &dev,
                &format!("{p}.self_attn.o_proj.weight"),
                h,
                q_dim,
            );
            put2(&mut m, &dev, &format!("{p}.mlp.gate_proj.weight"), inter, h);
            put2(&mut m, &dev, &format!("{p}.mlp.up_proj.weight"), inter, h);
            put2(&mut m, &dev, &format!("{p}.mlp.down_proj.weight"), h, inter);
            put_ones(&mut m, &dev, &format!("{p}.input_layernorm.weight"), h);
            put_ones(
                &mut m,
                &dev,
                &format!("{p}.post_attention_layernorm.weight"),
                h,
            );
        }
        put_ones(&mut m, &dev, "model.norm.weight", h);
        m
    }

    fn tiny_model(window: usize, max_depth: usize) -> (Qwen2Config, DraftModel) {
        let cfg = tiny_cfg();
        let vb = VarBuilder::from_tensors(tiny_weights(&cfg), DType::F32, &Device::Cpu);
        let draft = DraftModel::from_var_builder(cfg.clone(), vb, window, max_depth).unwrap();
        (cfg, draft)
    }

    #[test]
    fn parses_qwen25_config() {
        let cfg = Qwen2Config::from_json_str(
            r#"{
                "hidden_size": 1536,
                "intermediate_size": 8960,
                "num_hidden_layers": 28,
                "num_attention_heads": 12,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "vocab_size": 151936,
                "rms_norm_eps": 1e-06,
                "rope_theta": 1000000.0,
                "max_position_embeddings": 32768,
                "tie_word_embeddings": true,
                "hidden_act": "silu"
            }"#,
        )
        .unwrap();
        assert_eq!(cfg.hidden_size, 1536);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.num_key_value_heads, 2);
        assert!(cfg.tie_word_embeddings);
        assert_eq!(cfg.head_dim * cfg.num_attention_heads, cfg.hidden_size);
    }

    #[test]
    fn forward_is_finite_and_deterministic() {
        let (cfg, mut draft) = tiny_model(8, 4);
        draft.prime(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(draft.ring().filled(), 5);

        let root = draft.logits_for(&[]).unwrap();
        assert_eq!(root.len(), cfg.vocab_size);
        assert!(root.iter().all(|v| v.is_finite()));

        let a = draft.logits_for(&[7, 8]).unwrap();
        let b = draft.logits_for(&[7, 8]).unwrap();
        assert_eq!(a.len(), cfg.vocab_size);
        assert!(a.iter().all(|v| v.is_finite()));
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((x - y).abs() < 1e-6, "draft logits must be deterministic");
        }
    }

    #[test]
    fn ring_wraps_with_ingest() {
        let (_cfg, mut draft) = tiny_model(4, 4);
        draft.prime(&[1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(draft.ring().filled(), 4);
        assert_eq!(draft.ring().write_pos(), 0);
        assert_eq!(draft.next_abs(), 6);

        draft.ingest(&[7]).unwrap();
        assert_eq!(draft.ring().filled(), 4);
        assert_eq!(draft.ring().write_pos(), 1);
        assert_eq!(draft.next_abs(), 7);
        assert_eq!(draft.ring().abs_pos(0), Some(6));
    }

    #[test]
    fn empty_path_before_prime_errors() {
        let (_cfg, mut draft) = tiny_model(4, 4);
        assert!(draft.logits_for(&[]).is_err());
    }

    #[test]
    fn works_as_core_logits_source() {
        let (cfg, mut draft) = tiny_model(8, 4);
        draft.prime(&[1, 2, 3]).unwrap();
        let logits = aoyuon_core::LogitsSource::logits_for(&mut draft, &[9]).unwrap();
        assert_eq!(logits.len(), cfg.vocab_size);
    }
}
