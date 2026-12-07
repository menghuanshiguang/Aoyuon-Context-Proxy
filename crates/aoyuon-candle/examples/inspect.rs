//! 真实权重数值探针：加载 Qwen2.5-1.5B-Instruct，prime 固定 prompt，输出末位 Top-10 logits。
//!
//! 用途：与 `scripts/reference_topk.py`（transformers）逐 Token 对齐，确认外部 KV
//! 前向与 HF 参考实现一致。输出 JSON 到 stdout，可选把完整 logits 落成 f32 原始字节。
//!
//! 用法：
//! ```text
//! cargo run --release --example inspect -- \
//!   --model-dir models/Qwen2.5-1.5B-Instruct \
//!   --tokens tokens.json --window 512 --device cpu --dtype f32
//! ```

use std::path::PathBuf;
use std::time::Instant;

use candle_core::{DType, Device};
use serde_json::json;

fn parse_args() -> std::collections::HashMap<String, String> {
    let mut out = std::collections::HashMap::new();
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let key = argv[i].clone();
        if let Some(stripped) = key.strip_prefix("--") {
            let mut it = stripped.splitn(2, '=');
            let name = it.next().unwrap_or("").to_string();
            match it.next() {
                Some(v) => {
                    out.insert(name, v.to_string());
                    i += 1;
                }
                None => {
                    let v = argv.get(i + 1).cloned().unwrap_or_default();
                    out.insert(name, v);
                    i += 2;
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

fn device_from(name: &str) -> candle_core::Result<Device> {
    match name {
        "cpu" => Ok(Device::Cpu),
        other => {
            let ordinal = other.strip_prefix("cuda:").unwrap_or("0");
            let index: usize = ordinal.parse().map_err(|_| {
                candle_core::Error::Msg(format!("unsupported device `{other}` (cpu|cuda:N)"))
            })?;
            Device::new_cuda(index)
        }
    }
}

fn dtype_from(name: &str) -> candle_core::Result<DType> {
    match name {
        "f32" => Ok(DType::F32),
        "f16" => Ok(DType::F16),
        "bf16" => Ok(DType::BF16),
        other => candle_core::bail!("unsupported dtype `{other}` (f32|f16|bf16)"),
    }
}

fn top_n(logits: &[f32], n: usize) -> Vec<(u32, f32)> {
    let mut ids: Vec<usize> = (0..logits.len()).collect();
    ids.sort_unstable_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    ids.into_iter()
        .take(n)
        .map(|i| (i as u32, logits[i]))
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args();
    let model_dir = PathBuf::from(args_get(&args, "model-dir")?);
    let tokens_path = PathBuf::from(args_get(&args, "tokens")?);
    let window: usize = args
        .get("window")
        .map_or(Ok(512), |s| s.parse())
        .map_err(|e| format!("--window: {e}"))?;
    let device_name = args.get("device").cloned().unwrap_or_else(|| "cpu".into());
    let dtype_name = args.get("dtype").cloned().unwrap_or_else(|| "f32".into());

    let tokens_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&tokens_path)?)?;
    let tokens: Vec<u32> = tokens_json["tokens"]
        .as_array()
        .ok_or("tokens.json must contain {\"tokens\": [...]}")?
        .iter()
        .map(|v| v.as_u64().unwrap_or(0) as u32)
        .collect();
    if tokens.is_empty() {
        return Err("empty token list".into());
    }

    let device = device_from(&device_name)?;
    let dtype = dtype_from(&dtype_name)?;

    let load_t0 = Instant::now();
    let mut model = aoyuon_candle::DraftModel::from_safetensors(
        &model_dir,
        window,
        crate::MAX_DEPTH_FOR_INSPECT,
        dtype,
        &device,
    )?;
    let load_ms = load_t0.elapsed().as_secs_f64() * 1e3;

    let prime_t0 = Instant::now();
    model.prime(&tokens)?;
    let prime_ms = prime_t0.elapsed().as_secs_f64() * 1e3;

    let logits = model.last_logits().ok_or("no logits after prime")?.to_vec();
    let top = top_n(&logits, 10);

    if let Some(path) = args.get("logits-out") {
        let mut bytes = Vec::with_capacity(logits.len() * 4);
        for v in &logits {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(path, &bytes)?;
    }

    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "model_dir": model_dir.display().to_string(),
            "device": device_name,
            "dtype": dtype_name,
            "window": window,
            "n_tokens": tokens.len(),
            "tokens": tokens,
            "load_ms": load_ms,
            "prime_ms": prime_ms,
            "ms_per_token": if tokens.is_empty() { 0.0 } else { prime_ms / tokens.len() as f64 },
            "vocab": logits.len(),
            "top10": top.iter().map(|(id, v)| json!({"id": id, "logit": v})).collect::<Vec<_>>(),
        }))?
    );
    Ok(())
}

/// 数值校验只关心单条路径，深度取 1 即可（不展开候选树）。
const MAX_DEPTH_FOR_INSPECT: usize = 1;

fn args_get(
    args: &std::collections::HashMap<String, String>,
    key: &str,
) -> Result<String, Box<dyn std::error::Error>> {
    args.get(key)
        .cloned()
        .ok_or_else(|| format!("missing --{key}").into())
}
