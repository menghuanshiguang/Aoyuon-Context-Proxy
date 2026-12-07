//! 端到端闭环：合成模型 → 树展开 → 贪心验证 → 标定。
//!
//! 不加载任何真实权重、不依赖张量库，验证完整状态推进：
//! 环形窗口上下文随接受 Token 前移，候选树每步重新展开。

use aoyuon_core::{
    expand_tree, verify_greedy, CalibrationReport, CandidateTree, DraftBudget, EngineConfig,
    LogitsSource, Result,
};

const VOCAB: usize = 32;
const BOS: u32 = 0;

/// 确定性合成模型：truth = FNV(context ++ path) % VOCAB。
///
/// - `dropout_every == 0`：Draft 永远把 truth 放在 Top-1，主槽位全接受；
/// - `dropout_every > 0`：每 `dropout_every` 个路径触发一次"盲区"，
///   把 truth 挤出 Top-2，迫使验证提前停止。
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
        let mut h: u64 = 0xcbf2_9ce4_8422_2325; // FNV-1a offset
        for &t in self.context.iter().chain(path.iter()) {
            h ^= t as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// 模型真实的下一个 Token。
    fn truth(&self, path: &[u32]) -> u32 {
        (self.hash(path) % VOCAB as u64) as u32
    }

    /// 构造 logits：正常时 truth=20、次优=10；盲区时 truth 被挤出 Top-2。
    fn make_logits(&self, path: &[u32]) -> Vec<f32> {
        let truth = self.truth(path) as usize;
        let mut logits = vec![0.0f32; VOCAB];
        let blind = self.dropout_every > 0 && self.hash(path) % self.dropout_every == 0;
        if blind {
            let wrong = (truth + 7) % VOCAB;
            let other = (truth + 13) % VOCAB;
            logits[wrong] = 20.0;
            logits[other] = 15.0;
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
        Ok(self.make_logits(path))
    }
}

/// 每个树节点的根→节点 Token 路径。
fn node_paths(tree: &CandidateTree) -> Vec<Vec<u32>> {
    (0..tree.len())
        .map(|i| {
            let mut chain = tree.ancestor_chain(i).expect("node in range");
            chain.reverse();
            chain.iter().map(|&n| tree.nodes()[n].token_id).collect()
        })
        .collect()
}

fn run(dropout_every: u64, steps: usize) -> CalibrationReport {
    let cfg = EngineConfig {
        draft_window: 24,
        top_k: 2,
        max_draft_depth: 4,
        max_tree_nodes: 32,
        ..EngineConfig::default()
    };
    let budget = DraftBudget {
        top_k: 2,
        max_depth: 4,
        max_nodes: 32,
    };
    let mut model = SyntheticModel::new(dropout_every);
    let mut report = CalibrationReport::default();

    for _ in 0..steps {
        let root_logits = model.make_logits(&[]);
        let tree = expand_tree(&root_logits, budget, &cfg, &mut model).expect("expand");

        let paths = node_paths(&tree);
        let root_token = model.truth(&[]);
        let main_top1: Vec<u32> = paths.iter().map(|p| model.truth(p)).collect();

        let plan = verify_greedy(&tree, root_token, &main_top1).expect("verify");
        report.record(&plan);

        let mut emitted = plan.accepted_tokens.clone();
        emitted.push(plan.bonus_token);
        model.commit(&emitted, cfg.draft_window);

        assert_eq!(
            emitted.len(),
            plan.accepted_len() + 1,
            "accepted tokens + bonus"
        );
    }

    report
}

#[test]
fn clean_model_accepts_full_depth_every_step() {
    let report = run(0, 64);
    assert_eq!(report.steps, 64);
    assert!(
        (report.mean_accepted_len() - 4.0).abs() < 1e-6,
        "full tree should accept 4 tokens/step, got {}",
        report.mean_accepted_len()
    );
    assert!((report.mean_emitted_per_step() - 5.0).abs() < 1e-6);
    assert!((report.speedup_vs_sequential() - 5.0).abs() < 1e-6);
}

#[test]
fn noisy_draft_accepts_partially() {
    let report = run(5, 64);
    let mean = report.mean_accepted_len();
    assert!(mean > 0.0, "some steps must still accept: {mean}");
    assert!(mean < 4.0, "dropout must cut acceptance: {mean}");
    assert!(
        report.acceptance_rate() > 0.0 && report.acceptance_rate() < 1.0,
        "rate = {}",
        report.acceptance_rate()
    );
}

#[test]
fn emitted_tokens_always_match_oracle_truth() {
    // 单独验证：每一步的 accepted + bonus 必须是主槽位真实链上的 Token。
    let cfg = EngineConfig::default();
    let budget = DraftBudget {
        top_k: 2,
        max_depth: 3,
        max_nodes: 16,
    };
    let mut model = SyntheticModel::new(7);

    for _ in 0..32 {
        let root_logits = model.make_logits(&[]);
        let tree = expand_tree(&root_logits, budget, &cfg, &mut model).unwrap();
        let paths = node_paths(&tree);
        let root_token = model.truth(&[]);
        let main_top1: Vec<u32> = paths.iter().map(|p| model.truth(p)).collect();
        let plan = verify_greedy(&tree, root_token, &main_top1).unwrap();

        let mut expected = Vec::new();
        let mut path = Vec::new();
        expected.push(root_token);
        for &token in &plan.accepted_tokens {
            path.push(token);
            expected.push(model.truth(&path));
        }
        assert_eq!(plan.accepted_tokens, expected[..plan.accepted_len()]);
        assert_eq!(plan.bonus_token, *expected.last().unwrap());

        let mut emitted = plan.accepted_tokens.clone();
        emitted.push(plan.bonus_token);
        model.commit(&emitted, cfg.draft_window);
    }
}
