//! Draft 侧一步提案：预算受限的候选树展开。
//!
//! 本模块只依赖抽象接口 [`LogitsSource`]，不绑定任何张量后端：
//! 测试用确定性假实现，生产环境由 `aoyuon-candle` 用环形 KV + 模型前向实现。

use crate::candidate_tree::CandidateTree;
use crate::error::Result;
use crate::sampling::top_k;
use crate::types::{DraftBudget, EngineConfig};

/// 提案器依赖的最小模型接口。
///
/// 给定「虚拟根到当前节点」的 Token 路径（不含历史窗口上下文），返回该位置之后的
/// logits。实现方负责把环形窗口里的历史上下文拼在路径之前。
pub trait LogitsSource {
    /// 返回路径末尾位置的 logits（长度 = 词表大小）。
    fn logits_for(&mut self, path: &[u32]) -> Result<Vec<f32>>;
}

/// 展开一棵预算受限的候选树。
///
/// 规则：
/// - 第 1 层：对 `root_logits` 取 `top_k`，节点父为虚拟根；
/// - 第 d 层（`2..=max_depth`）：对上一层的每个节点调用 `source` 取 logits，
///   再取 `top_k` 作为其子节点；
/// - 节点总数不超过 `max_nodes`（同时受 [`EngineConfig`] 上限约束）；
/// - 任一预算为 0 时返回空树（熔断）。
///
/// 注意：当前实现按 BFS 逐节点调用 `source`，节点数上限 32 时最多 32 次前向；
/// 生产后端可把同一层节点合并为一次 batched 前向（Phase 3）。
pub fn expand_tree<S: LogitsSource>(
    root_logits: &[f32],
    budget: DraftBudget,
    cfg: &EngineConfig,
    source: &mut S,
) -> Result<CandidateTree> {
    let top_k_n = budget.top_k.min(cfg.top_k);
    let max_depth = budget.max_depth.min(cfg.max_draft_depth);
    let max_nodes = budget.max_nodes.min(cfg.max_tree_nodes);

    let mut tree = CandidateTree::new();
    if top_k_n == 0 || max_depth == 0 || max_nodes == 0 {
        return Ok(tree);
    }

    // 第 1 层：根 logits
    let mut frontier: Vec<(usize, Vec<u32>)> = Vec::new();
    for (token, score) in top_k(root_logits, top_k_n) {
        if tree.len() >= max_nodes {
            break;
        }
        let idx = tree.push(token, usize::MAX, score)?;
        frontier.push((idx, vec![token]));
    }

    // 第 2..=max_depth 层
    let mut depth = 1usize;
    'outer: while depth < max_depth && !frontier.is_empty() {
        let mut next: Vec<(usize, Vec<u32>)> = Vec::new();
        for (parent_idx, path) in frontier {
            if tree.len() >= max_nodes {
                break 'outer;
            }
            let logits = source.logits_for(&path)?;
            for (token, score) in top_k(&logits, top_k_n) {
                if tree.len() >= max_nodes {
                    break 'outer;
                }
                let idx = tree.push(token, parent_idx, score)?;
                let mut child_path = path.clone();
                child_path.push(token);
                next.push((idx, child_path));
            }
        }
        frontier = next;
        depth += 1;
    }

    Ok(tree)
}

/// 校验预算与配置，返回 (top_k, max_depth, max_nodes)。
///
/// 供上层日志/调试复用；不使用 [`CoreError`] 以免把函数签名变复杂。
pub fn effective_budget(budget: DraftBudget, cfg: &EngineConfig) -> DraftBudget {
    DraftBudget {
        top_k: budget.top_k.min(cfg.top_k),
        max_depth: budget.max_depth.min(cfg.max_draft_depth),
        max_nodes: budget.max_nodes.min(cfg.max_tree_nodes),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::CoreError;

    /// 记录调用路径的确定性假 logits 源。
    struct FakeSource {
        vocab: usize,
        calls: usize,
        paths: Vec<Vec<u32>>,
    }

    impl FakeSource {
        fn new(vocab: usize) -> Self {
            Self {
                vocab,
                calls: 0,
                paths: Vec::new(),
            }
        }
    }

    impl LogitsSource for FakeSource {
        fn logits_for(&mut self, path: &[u32]) -> Result<Vec<f32>> {
            self.calls += 1;
            self.paths.push(path.to_vec());
            let seed = path
                .iter()
                .fold(17u32, |acc, &t| acc.wrapping_mul(31).wrapping_add(t));
            Ok((0..self.vocab)
                .map(|i| ((seed.wrapping_add(i as u32) % 101) as f32) * 0.1)
                .collect())
        }
    }

    struct FailingSource;

    impl LogitsSource for FailingSource {
        fn logits_for(&mut self, _path: &[u32]) -> Result<Vec<f32>> {
            Err(CoreError::SourceError("boom".into()))
        }
    }

    fn cfg() -> EngineConfig {
        EngineConfig::default()
    }

    #[test]
    fn zero_budget_yields_empty_tree() {
        let mut src = FakeSource::new(8);
        let tree = expand_tree(
            &[0.0; 8],
            DraftBudget {
                top_k: 0,
                max_depth: 0,
                max_nodes: 0,
            },
            &cfg(),
            &mut src,
        )
        .unwrap();
        assert!(tree.is_empty());
        assert_eq!(src.calls, 0);
    }

    #[test]
    fn budget_is_clamped_by_config() {
        let cfg = EngineConfig {
            top_k: 2,
            max_draft_depth: 2,
            max_tree_nodes: 3,
            ..EngineConfig::default()
        };
        let mut src = FakeSource::new(8);
        let tree = expand_tree(
            &[0.0; 8],
            DraftBudget {
                top_k: 99,
                max_depth: 99,
                max_nodes: 99,
            },
            &cfg,
            &mut src,
        )
        .unwrap();
        assert_eq!(tree.len(), 3);
        assert!(tree.max_depth() <= 2);
    }

    #[test]
    fn full_binary_tree_shape_and_calls() {
        // top_k=2, depth=3 → 2 + 4 + 8 = 14 个节点；内部节点 2+4=6 次前向
        let vocab = 8usize;
        let mut src = FakeSource::new(vocab);
        let budget = DraftBudget {
            top_k: 2,
            max_depth: 3,
            max_nodes: 100,
        };
        let logits = vec![0.0; vocab];
        let tree = expand_tree(&logits, budget, &cfg(), &mut src).unwrap();

        assert_eq!(tree.len(), 14);
        assert_eq!(tree.max_depth(), 3);
        assert_eq!(src.calls, 6);
        // 每个节点的父下标都必须在自己之前
        for (i, node) in tree.nodes().iter().enumerate() {
            assert!(node.parent == usize::MAX || node.parent < i);
        }
        assert_eq!(tree.children_of(usize::MAX).count(), 2);
    }

    #[test]
    fn max_nodes_caps_expansion() {
        let mut src = FakeSource::new(16);
        let budget = DraftBudget {
            top_k: 4,
            max_depth: 8,
            max_nodes: 10,
        };
        let logits = vec![0.0; 16];
        let tree = expand_tree(&logits, budget, &cfg(), &mut src).unwrap();
        assert_eq!(tree.len(), 10);
    }

    #[test]
    fn paths_passed_to_source_are_root_to_node() {
        let mut src = FakeSource::new(8);
        let budget = DraftBudget {
            top_k: 1,
            max_depth: 2,
            max_nodes: 8,
        };
        let logits = vec![0.0; 8];
        let tree = expand_tree(&logits, budget, &cfg(), &mut src).unwrap();
        assert_eq!(tree.len(), 2);
        let first_token = tree.nodes()[0].token_id;
        assert_eq!(src.paths, vec![vec![first_token]]);
    }

    #[test]
    fn source_error_propagates() {
        let budget = DraftBudget {
            top_k: 1,
            max_depth: 2,
            max_nodes: 8,
        };
        let logits = vec![0.0; 4];
        let err = expand_tree(&logits, budget, &cfg(), &mut FailingSource).unwrap_err();
        assert_eq!(err, CoreError::SourceError("boom".into()));
    }

    #[test]
    fn effective_budget_clamps_all_fields() {
        let cfg = EngineConfig {
            top_k: 3,
            max_draft_depth: 5,
            max_tree_nodes: 20,
            ..EngineConfig::default()
        };
        let eff = effective_budget(
            DraftBudget {
                top_k: 9,
                max_depth: 9,
                max_nodes: 99,
            },
            &cfg,
        );
        assert_eq!(
            eff,
            DraftBudget {
                top_k: 3,
                max_depth: 5,
                max_nodes: 20
            }
        );
    }
}
