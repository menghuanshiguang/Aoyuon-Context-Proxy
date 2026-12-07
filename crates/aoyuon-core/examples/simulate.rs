//! 合成模型接受率演示（无需权重、无需 GPU）：
//!
//! ```bash
//! cargo run -p aoyuon-core --example simulate
//! ```

use aoyuon_core::{
    expand_tree, verify_greedy, CalibrationReport, CandidateTree, DraftBudget, EngineConfig,
    LogitsSource, Result,
};

const VOCAB: usize = 64;
const BOS: u32 = 0;

struct SyntheticModel {
    context: Vec<u32>,
    dropout_every: u64,
}

impl SyntheticModel {
    fn new(dropout_every: u64) -> Self {
        Self {
            context: vec![BOS],
            dropout_every,
        }
    }

    fn hash(&self, path: &[u32]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &t in self.context.iter().chain(path.iter()) {
            h ^= t as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    fn truth(&self, path: &[u32]) -> u32 {
        (self.hash(path) % VOCAB as u64) as u32
    }

    fn logits(&self, path: &[u32]) -> Vec<f32> {
        let truth = self.truth(path) as usize;
        let mut logits = vec![0.0f32; VOCAB];
        if self.dropout_every > 0 && self.hash(path) % self.dropout_every == 0 {
            logits[(truth + 7) % VOCAB] = 20.0;
            logits[(truth + 13) % VOCAB] = 15.0;
            logits[truth] = -5.0;
        } else {
            logits[truth] = 20.0;
            logits[(truth + 1) % VOCAB] = 10.0;
        }
        logits
    }

    fn commit(&mut self, tokens: &[u32], window: usize) {
        self.context.extend_from_slice(tokens);
        if self.context.len() > window {
            let start = self.context.len() - window;
            self.context.drain(..start);
        }
    }
}

impl LogitsSource for SyntheticModel {
    fn logits_for(&mut self, path: &[u32]) -> Result<Vec<f32>> {
        Ok(self.logits(path))
    }
}

fn node_paths(tree: &CandidateTree) -> Vec<Vec<u32>> {
    (0..tree.len())
        .map(|i| {
            let mut chain = tree.ancestor_chain(i).expect("node in range");
            chain.reverse();
            chain.iter().map(|&n| tree.nodes()[n].token_id).collect()
        })
        .collect()
}

fn run(top_k: usize, depth: usize, dropout_every: u64) -> CalibrationReport {
    let cfg = EngineConfig {
        draft_window: 32,
        top_k,
        max_draft_depth: depth,
        max_tree_nodes: 64,
        ..EngineConfig::default()
    };
    let budget = DraftBudget {
        top_k,
        max_depth: depth,
        max_nodes: 64,
    };
    let mut model = SyntheticModel::new(dropout_every);
    let mut report = CalibrationReport::default();

    for _ in 0..64 {
        let tree = expand_tree(&model.logits(&[]), budget, &cfg, &mut model).expect("expand");
        let paths = node_paths(&tree);
        let root = model.truth(&[]);
        let main_top1: Vec<u32> = paths.iter().map(|p| model.truth(p)).collect();
        let plan = verify_greedy(&tree, root, &main_top1).expect("verify");
        report.record(&plan);

        let mut emitted = plan.accepted_tokens.clone();
        emitted.push(plan.bonus_token);
        model.commit(&emitted, cfg.draft_window);
    }

    report
}

fn main() {
    println!("Aoyuon-Shadow-Decoder · 合成模型标定（64 步）\n");
    println!(
        "{:<22} {:>10} {:>12} {:>10} {:>12}",
        "配置 (top_k/depth)", "接受率", "平均接受", "每步产出", "加速比"
    );
    println!("{}", "-".repeat(72));

    for &depth in &[2usize, 4, 8] {
        for &top_k in &[2usize, 4] {
            let report = run(top_k, depth, 0);
            println!(
                "{:<22} {:>9.2}% {:>12.2} {:>10.2} {:>11.2}x",
                format!("{top_k} / {depth}"),
                report.acceptance_rate() * 100.0,
                report.mean_accepted_len(),
                report.mean_emitted_per_step(),
                report.speedup_vs_sequential()
            );
        }
    }

    println!("\n盲区模型（每 5 条路径把 truth 挤出 Top-2）：");
    for &depth in &[2usize, 4, 8] {
        let report = run(2, depth, 5);
        println!(
            "  top_k=2 depth={depth}: 接受率 {:.2}% · 平均接受 {:.2} · 每步产出 {:.2}",
            report.acceptance_rate() * 100.0,
            report.mean_accepted_len(),
            report.mean_emitted_per_step()
        );
    }
}
