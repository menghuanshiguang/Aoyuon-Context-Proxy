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
    argmax, decide_budget, decide_mode, expand_tree, softmax_entropy, AcceptPlan,
    CalibrationReport, CandidateTree, DraftBudget, EngineConfig, Mode,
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

    let load_t0 = Instant::now();
    let mut drafter = DraftModel::from_safetensors(&model_dir, window, max_depth, dtype, &device)?;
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

    let prime_t0 = Instant::now();
    drafter.prime(&tokens)?;
    verifier.prime(&tokens)?;
    let prime_ms = prime_t0.elapsed().as_secs_f64() * 1e3;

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
    let mut modes = [0u64; 3];
    let steps_t0 = Instant::now();

    for step in 0..steps {
        let entropy = softmax_entropy(
            drafter
                .last_logits()
                .ok_or("drafter has no logits; prime first")?,
        );
        let mode = decide_mode(entropy, &cfg);
        match mode {
            Mode::Fused => modes[0] += 1,
            Mode::Normal => modes[1] += 1,
            Mode::Aggressive => modes[2] += 1,
        }
        let budget = match (top_k_override, depth_override) {
            (Some(k), Some(d)) => DraftBudget {
                top_k: k,
                max_depth: d,
                max_nodes,
            },
            _ => decide_budget(mode, &cfg),
        };

        // 1) Draft 侧展开候选树（内部按 BFS 逐节点前向）。
        let d_t0 = Instant::now();
        let root_logits = drafter
            .last_logits()
            .ok_or("drafter has no logits; prime first")?
            .to_vec();
        let tree = expand_tree(&root_logits, budget, &cfg, &mut drafter)?;
        draft_ms += d_t0.elapsed().as_secs_f64() * 1e3;
        forwards += tree.len().saturating_sub(budget.top_k.min(tree.len())) as u64;

        // 2) 主槽位惰性验证：只沿实际匹配路径前向，不遍历全部候选节点。
        let v_t0 = Instant::now();
        let root = argmax(
            verifier
                .last_logits()
                .ok_or("verifier has no logits; prime first")?,
        );
        let (plan, v_forwards) = verify_lazy(&tree, root, &mut verifier)?;
        forwards += v_forwards;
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

/// 惰性贪心验证：只对实际被接受的路径做 verifier 前向。
///
/// 与 `verify_greedy` 等价（兄弟分支不参与判定），但复杂度从
/// `O(节点数 × 深度)` 降到 `O(深度²)`。
fn verify_lazy(
    tree: &CandidateTree,
    root_token: u32,
    verifier: &mut DraftModel,
) -> Result<(AcceptPlan, u64), Box<dyn std::error::Error>> {
    let mut accepted_nodes: Vec<usize> = Vec::new();
    let mut current: Option<usize> = None;
    let mut expected = root_token;
    let mut forwards = 0u64;

    loop {
        let parent = current.unwrap_or(usize::MAX);
        let next = tree
            .nodes()
            .iter()
            .enumerate()
            .find(|(_, n)| n.parent == parent && n.token_id == expected)
            .map(|(i, _)| i);
        let Some(idx) = next else { break };

        accepted_nodes.push(idx);
        let chain = tree.ancestor_chain(idx)?;
        let path: Vec<u32> = chain
            .iter()
            .rev()
            .map(|&j| tree.nodes()[j].token_id)
            .collect();
        let logits = verifier.logits_for(&path)?;
        forwards += path.len() as u64;
        expected = argmax(&logits);
        current = Some(idx);
    }

    let discarded_nodes = tree.len() - accepted_nodes.len();
    let accepted_tokens = accepted_nodes
        .iter()
        .map(|&i| tree.nodes()[i].token_id)
        .collect();

    Ok((
        AcceptPlan {
            accepted_nodes,
            accepted_tokens,
            bonus_token: expected,
            discarded_nodes,
        },
        forwards,
    ))
}

const USAGE: &str = "\
calibrate --model-dir DIR --tokens FILE [--window 50] [--main-window 512]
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
