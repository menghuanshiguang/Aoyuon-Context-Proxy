//! Draft(W) → Main 长窗口代理 的贪心树接受率标定。
//!
//! 单个进程加载一次权重（`fork` 走 `Tensor` 的 `Arc` 共享），Draft 侧用短窗口，
//! Main 代理侧用长窗口，逐步执行「熵调度 → 候选树展开 → 逐节点主槽位 argmax →
//! 贪心验证 → 双模型 ingest」，把每步指标写入 CSV，并在末尾打印汇总 JSON。
//!
//! 用法：
//! ```text
//! cargo run --release --example calibrate -- \
//!   --model-dir models/Qwen2.5-1.5B-Instruct --tokens calib_tokens.json \
//!   --window 50 --main-window 1024 --top-k 2 --depth 2 --steps 200 \
//!   --device cpu --dtype f32 --out out/calib_k2_d2.csv
//! ```

use std::collections::HashMap;
use std::io::Write;
use std::time::Instant;

use aoyuon_candle::DraftModel;
use aoyuon_core::{
    argmax, coverage_gate, coverage_ratio, decide_budget, decide_mode, softmax_entropy,
    CalibrationReport, DraftBudget, EngineConfig, Mode,
};
use candle_core::{DType, Device};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = parse_args();
    if args.contains_key("help") {
        println!("{USAGE}");
        return Ok(());
    }
    let model_dir = args_take(&mut args, "model-dir")?;
    let tokens_path = args_take(&mut args, "tokens")?;
    let draft_tokens_path = args.get("draft-tokens").cloned();
    let prime_full = args.contains_key("prime-full");
    let coverage_flag = args.contains_key("coverage-gate");
    let coverage_min: f32 = match args.get("coverage-min") {
        Some(v) => v.parse().map_err(|e| format!("--coverage-min: {e}"))?,
        None => 0.98,
    };
    let draft_layers_arg = args.get("draft-layers").cloned();
    let draft_stride: usize = opt_num(&args, "draft-stride", 1)?;
    if draft_stride == 0 {
        return Err("--draft-stride must be >= 1".into());
    }
    let prime_select = args.get("prime-select").cloned();
    let window: usize = opt_num(&args, "window", 50)?;
    let main_window: usize = opt_num(&args, "main-window", 512)?;
    let steps: usize = opt_num(&args, "steps", 200)?;
    let max_nodes: usize = opt_num(&args, "max-nodes", 32)?;
    let top_k_override = opt_opt_num(&args, "top-k")?;
    let depth_override = opt_opt_num(&args, "depth")?;
    let device_name = args.get("device").cloned().unwrap_or_else(|| "cpu".into());
    let dtype_name = args.get("dtype").cloned().unwrap_or_else(|| "f32".into());
    let out_path = args
        .get("out")
        .cloned()
        .unwrap_or_else(|| "calibration.csv".into());

    let cfg = EngineConfig {
        draft_window: window,
        max_tree_nodes: max_nodes,
        ..EngineConfig::default()
    };
    let max_depth = depth_override
        .unwrap_or(cfg.max_draft_depth)
        .max(cfg.max_draft_depth);
    let dtype = dtype_from(&dtype_name)?;
    let device = device_from(&device_name)?;

    let tokens = read_tokens(&tokens_path)?;
    if tokens.is_empty() {
        return Err("empty token list".into());
    }
    let draft_tokens = match &draft_tokens_path {
        Some(path) => read_tokens(path)?,
        None => tokens.clone(),
    };

    let load_t0 = Instant::now();
    let select_indices = match &prime_select {
        Some(spec) => {
            let (head, tail) = spec
                .split_once(':')
                .ok_or_else(|| format!("--prime-select expects H:T, got `{spec}`"))?;
            let head: usize = head.parse()?;
            let tail: usize = tail.parse()?;
            if head + tail == 0 || head + tail > tokens.len() {
                return Err(format!("--prime-select {spec}: out of range").into());
            }
            let mut idx: Vec<usize> = (0..head).collect();
            idx.extend((tokens.len() - tail)..tokens.len());
            Some(idx)
        }
        None => None,
    };
    let draft_window = if let Some(idx) = &select_indices {
        idx.len().max(1)
    } else if draft_tokens_path.is_some() {
        draft_tokens.len().max(1)
    } else {
        window
    };
    let mut drafter =
        DraftModel::from_safetensors(&model_dir, draft_window, max_depth, dtype, &device)?;
    let layer_subset = if let Some(layers) = &draft_layers_arg {
        let n: usize = layers.parse().map_err(|e| format!("--draft-layers: {e}"))?;
        if n == 0 || n > drafter.num_layers() {
            return Err(format!("--draft-layers {n} out of range").into());
        }
        Some((0..n).collect::<Vec<_>>())
    } else if draft_stride > 1 {
        Some((0..drafter.num_layers()).step_by(draft_stride).collect())
    } else {
        None
    };
    let draft_layer_count = layer_subset
        .as_ref()
        .map(|v| v.len())
        .unwrap_or_else(|| drafter.num_layers());
    if let Some(layers) = layer_subset {
        drafter = drafter.with_layers(layers)?;
    }
    let mut verifier = drafter.fork(main_window, max_depth)?;
    let load_ms = load_t0.elapsed().as_secs_f64() * 1e3;

    // 上下文边界提示：主窗口必须装得下 prompt + 全部输出，否则环形覆盖会污染标定。
    let main_budget = tokens.len() + steps;
    if main_window < main_budget {
        eprintln!(
            "[warn] main_window={main_window} < prompt_len+steps={main_budget}: \
             主槽位将从第 {} 步起环形覆盖旧上下文，读到的 logits 与全上下文不等价",
            main_window.saturating_sub(tokens.len())
        );
    }
    if window < tokens.len() {
        eprintln!(
            "[info] draft window={window} 只保留 prompt 末尾 {} 个 Token（截断即实验变量）",
            window
        );
    }

    let draft_prime_t0 = Instant::now();
    if let Some(indices) = &select_indices {
        drafter.prime_select(&tokens, indices)?;
    } else if prime_full {
        drafter.prime_full(&tokens, window)?;
    } else {
        drafter.prime(&draft_tokens)?;
    }
    let draft_prime_ms = draft_prime_t0.elapsed().as_secs_f64() * 1e3;
    let verifier_prime_t0 = Instant::now();
    verifier.prime(&tokens)?;
    let verifier_prime_ms = verifier_prime_t0.elapsed().as_secs_f64() * 1e3;
    let prime_ms = draft_prime_ms + verifier_prime_ms;

    let mut file = std::fs::File::create(&out_path)?;
    writeln!(
        file,
        "step,mode,entropy,top_k,depth,nodes,accepted,bonus_token,emitted_len,draft_ms,verify_ms,ingest_ms"
    )?;

    let mut report = CalibrationReport::default();
    let mut draft_ms = 0.0f64;
    let mut verify_ms = 0.0f64;
    let mut ingest_ms = 0.0f64;
    let mut forwards: u64 = 0;
    let mut draft_tokens_total: u64 = 0;
    let mut modes = [0u64; 3];
    let mut last_coverage = 1.0f32;
    let steps_t0 = Instant::now();

    for step in 0..steps {
        let entropy = softmax_entropy(
            drafter
                .last_logits()
                .ok_or("drafter has no logits; prime first")?,
        );
        let coverage = coverage_ratio(window, tokens.len(), report.emitted as usize);
        last_coverage = coverage;
        let gated = coverage_flag
            && !coverage_gate(window, tokens.len(), report.emitted as usize, coverage_min);
        let mode = if gated {
            Mode::Fused
        } else {
            decide_mode(entropy, &cfg)
        };
        match mode {
            Mode::Fused => modes[0] += 1,
            Mode::Normal => modes[1] += 1,
            Mode::Aggressive => modes[2] += 1,
        }
        let budget = if gated {
            DraftBudget {
                top_k: 0,
                max_depth: 0,
                max_nodes: 0,
            }
        } else {
            match (top_k_override, depth_override) {
                (Some(k), Some(d)) => DraftBudget {
                    top_k: k,
                    max_depth: d,
                    max_nodes,
                },
                _ => decide_budget(mode, &cfg),
            }
        };

        // 1) Draft 侧展开候选树（内部按 BFS 逐节点前向）。
        let d_t0 = Instant::now();
        let root_logits = drafter
            .last_logits()
            .ok_or("drafter has no logits; prime first")?
            .to_vec();
        let (tree, draft_forwards) =
            drafter.propose_tree_with_forwarded(&root_logits, budget, &cfg)?;
        draft_tokens_total += draft_forwards as u64;
        draft_ms += d_t0.elapsed().as_secs_f64() * 1e3;
        forwards += tree.len() as u64;

        // 2) 主槽位惰性验证：只沿实际匹配路径前向，不遍历全部候选节点。
        let v_t0 = Instant::now();
        let root = argmax(
            verifier
                .last_logits()
                .ok_or("verifier has no logits; prime first")?,
        );
        let plan = verifier.verify_tree(&tree, root)?;
        forwards += tree.len() as u64;
        verify_ms += v_t0.elapsed().as_secs_f64() * 1e3;
        report.record(&plan);

        // 3) 双模型 ingest 已确认输出（接受 Token + bonus）。
        let i_t0 = Instant::now();
        let mut emitted = plan.accepted_tokens.clone();
        emitted.push(plan.bonus_token);
        drafter.ingest(&emitted)?;
        verifier.ingest(&emitted)?;
        ingest_ms += i_t0.elapsed().as_secs_f64() * 1e3;
        forwards += 2 * emitted.len() as u64;

        writeln!(
            file,
            "{step},{},{entropy:.6},{},{},{},{},{},{},{:.3},{:.3},{:.3}",
            mode_name(mode),
            budget.top_k,
            budget.max_depth,
            tree.len(),
            plan.accepted_len(),
            plan.bonus_token,
            emitted.len(),
            d_t0.elapsed().as_secs_f64() * 1e3,
            v_t0.elapsed().as_secs_f64() * 1e3,
            i_t0.elapsed().as_secs_f64() * 1e3,
        )?;
        if step + 1 == steps || (step + 1) % 10 == 0 {
            eprintln!(
                "[step {:>4}] mode={:<10} nodes={:<3} accepted={} emitted={} acc={:.3}",
                step + 1,
                mode_name(mode),
                tree.len(),
                plan.accepted_len(),
                emitted.len(),
                report.acceptance_rate(),
            );
        }
    }

    let wall_s = steps_t0.elapsed().as_secs_f64();
    writeln!(file)?;
    writeln!(file, "# summary")?;
    writeln!(
        file,
        "# steps={} proposed={} accepted={} emitted={} acceptance_rate={:.6} mean_accepted_len={:.6} mean_emitted_per_step={:.6}",
        report.steps,
        report.proposed,
        report.accepted,
        report.emitted,
        report.acceptance_rate(),
        report.mean_accepted_len(),
        report.mean_emitted_per_step()
    )?;
    writeln!(
        file,
        "# wall_s={wall_s:.3} draft_ms={draft_ms:.1} verify_ms={verify_ms:.1} ingest_ms={ingest_ms:.1} forwards={forwards}"
    )?;
    drop(file);

    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "csv": out_path,
            "model_dir": model_dir,
            "device": device_name,
            "dtype": dtype_name,
            "window": window,
            "main_window": main_window,
            "prompt_tokens": tokens.len(),
            "draft_tokens": draft_tokens.len(),
            "steps": report.steps,
            "top_k_override": top_k_override,
            "depth_override": depth_override,
            "max_nodes": max_nodes,
            "proposed": report.proposed,
            "accepted": report.accepted,
            "emitted": report.emitted,
            "acceptance_rate": report.acceptance_rate(),
            "mean_accepted_len": report.mean_accepted_len(),
            "mean_emitted_per_step": report.mean_emitted_per_step(),
            "modes": {"fused": modes[0], "normal": modes[1], "aggressive": modes[2]},
            "load_ms": load_ms,
            "prime_ms": prime_ms,
            "draft_prime_ms": draft_prime_ms,
            "verifier_prime_ms": verifier_prime_ms,
            "draft_layers": draft_layer_count,
            "coverage_final": last_coverage,
            "coverage_gate": coverage_flag,
            "coverage_min": coverage_min,
            "draft_tokens_total": draft_tokens_total,
            "main_ms_per_token": if tokens.is_empty() { 0.0 } else { verifier_prime_ms / tokens.len() as f64 },
            "draft_ms_per_token": if draft_tokens_total == 0 { 0.0 } else { draft_ms / draft_tokens_total as f64 },
            "c_estimate": if tokens.is_empty() || draft_tokens_total == 0 { 0.0 } else {
                (draft_ms / draft_tokens_total as f64) / (verifier_prime_ms / tokens.len() as f64)
            },
            "wall_s": wall_s,
            "draft_ms": draft_ms,
            "verify_ms": verify_ms,
            "ingest_ms": ingest_ms,
            "forward_calls": forwards,
            "ms_per_step": if report.steps > 0 { wall_s * 1e3 / report.steps as f64 } else { 0.0 },
        }))?
    );
    Ok(())
}

const USAGE: &str = "\
calibrate --model-dir DIR --tokens FILE [--window 50] [--main-window 512]
          [--draft-tokens FILE] [--prime-full] [--prime-select H:T]
          [--draft-layers L] [--draft-stride N] [--coverage-gate] [--coverage-min 0.98]
          [--top-k K] [--depth D] [--max-nodes 32] [--steps 200]
          [--device cpu|cuda:0] [--dtype f32|f16] [--out calibration.csv]";

fn mode_name(mode: Mode) -> &'static str {
    match mode {
        Mode::Fused => "fused",
        Mode::Normal => "normal",
        Mode::Aggressive => "aggressive",
    }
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

fn read_tokens(path: &str) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    Ok(json["tokens"]
        .as_array()
        .ok_or("tokens file must contain {\"tokens\": [...]}")?
        .iter()
        .map(|v| v.as_u64().unwrap_or(0) as u32)
        .collect())
}

fn parse_args() -> HashMap<String, String> {
    let mut out = HashMap::new();
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let cur = &argv[i];
        if let Some(stripped) = cur.strip_prefix("--") {
            let mut it = stripped.splitn(2, '=');
            let name = it.next().unwrap_or("").to_string();
            if let Some(v) = it.next() {
                out.insert(name, v.to_string());
                i += 1;
            } else if matches!(name.as_str(), "prime-full" | "coverage-gate") {
                out.insert(name, "true".into());
                i += 1;
            } else {
                let v = argv.get(i + 1).cloned().unwrap_or_default();
                out.insert(name, v);
                i += 2;
            }
        } else {
            i += 1;
        }
    }
    out
}

fn args_take(
    args: &mut HashMap<String, String>,
    key: &str,
) -> Result<String, Box<dyn std::error::Error>> {
    args.remove(key)
        .ok_or_else(|| format!("missing --{key}").into())
}

fn opt_num(
    args: &HashMap<String, String>,
    key: &str,
    default: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
    match args.get(key) {
        Some(v) => Ok(v.parse().map_err(|e| format!("--{key}: {e}"))?),
        None => Ok(default),
    }
}

fn opt_opt_num(
    args: &HashMap<String, String>,
    key: &str,
) -> Result<Option<usize>, Box<dyn std::error::Error>> {
    match args.get(key) {
        Some(v) => Ok(Some(v.parse().map_err(|e| format!("--{key}: {e}"))?)),
        None => Ok(None),
    }
}
