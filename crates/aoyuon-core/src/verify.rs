//! 贪心树验证：只接受根 → 叶的前缀路径（非连续接受）。
//!
//! 主槽位对树中每个节点做一次 argmax，Draft 提案与主槽位 argmax 逐节点比对：
//! 一致则沿该分支继续，第一次不一致即停止，接受此前缀并输出主槽位的修正 Token。

use crate::{CandidateTree, CoreError, Result};

/// 一次树验证的接受结果。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AcceptPlan {
    /// 被接受的节点下标（根 → 叶顺序）。
    pub accepted_nodes: Vec<usize>,
    /// 被接受的 Draft Token（与 `accepted_nodes` 对齐）。
    pub accepted_tokens: Vec<u32>,
    /// 主槽位在最后接受节点处给出的修正 Token（总会输出）。
    pub bonus_token: u32,
    /// 树中被废弃的节点数（KV 逻辑截断依据）。
    pub discarded_nodes: usize,
}

impl AcceptPlan {
    /// 接受的 Draft Token 数（不含 bonus token）。
    pub fn accepted_len(&self) -> usize {
        self.accepted_nodes.len()
    }
}

/// 在主槽位的逐节点 argmax 上做贪心树验证。
///
/// - `root_token`：主槽位在已提交前缀末尾的 argmax（即"第一个 Token"）；
/// - `main_top1[i]`：主槽位在树节点 `i` 位置的 argmax（读取该节点 Token 之后的下一 Token）。
///
/// # Errors
///
/// `main_top1.len() != tree.len()` 时返回 [`CoreError::MainTop1LenMismatch`]。
pub fn verify_greedy(
    tree: &CandidateTree,
    root_token: u32,
    main_top1: &[u32],
) -> Result<AcceptPlan> {
    if main_top1.len() != tree.len() {
        return Err(CoreError::MainTop1LenMismatch {
            expected: tree.len(),
            got: main_top1.len(),
        });
    }

    let mut accepted_nodes = Vec::new();
    let mut current: Option<usize> = None;
    let mut expected = root_token;

    loop {
        let parent_key = current.unwrap_or(usize::MAX);
        let next = tree
            .nodes()
            .iter()
            .enumerate()
            .find(|(_, node)| node.parent == parent_key && node.token_id == expected)
            .map(|(i, _)| i);

        match next {
            Some(i) => {
                accepted_nodes.push(i);
                expected = main_top1[i];
                current = Some(i);
            }
            None => break,
        }
    }

    let accepted_tokens = accepted_nodes
        .iter()
        .map(|&i| tree.nodes()[i].token_id)
        .collect();
    let discarded_nodes = tree.len() - accepted_nodes.len();

    Ok(AcceptPlan {
        accepted_nodes,
        accepted_tokens,
        bonus_token: expected,
        discarded_nodes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 构造分支树：
    /// 根下：0(10)、1(11)
    /// 0 下：2(12)、3(13)
    fn branching_tree() -> CandidateTree {
        let mut tree = CandidateTree::new();
        tree.push(10, usize::MAX, 0.9).unwrap();
        tree.push(11, usize::MAX, 0.8).unwrap();
        tree.push(12, 0, 0.7).unwrap();
        tree.push(13, 0, 0.6).unwrap();
        tree
    }

    #[test]
    fn no_candidate_matches_returns_only_bonus() {
        let tree = branching_tree();
        // 主槽位第一个 Token 是 42，树里没有 → 全部废弃
        let plan = verify_greedy(&tree, 42, &[0, 0, 0, 0]).unwrap();
        assert!(plan.accepted_nodes.is_empty());
        assert!(plan.accepted_tokens.is_empty());
        assert_eq!(plan.bonus_token, 42);
        assert_eq!(plan.discarded_nodes, 4);
    }

    #[test]
    fn accepts_deepest_matching_path_and_discards_siblings() {
        let tree = branching_tree();
        // 根 argmax=10 → 接受 0；节点 0 的 argmax=12 → 接受 2；节点 2 argmax=99，无子节点 → 停止
        let main_top1 = [12, 0, 99, 0];
        let plan = verify_greedy(&tree, 10, &main_top1).unwrap();
        assert_eq!(plan.accepted_nodes, vec![0, 2]);
        assert_eq!(plan.accepted_tokens, vec![10, 12]);
        assert_eq!(plan.bonus_token, 99);
        assert_eq!(plan.discarded_nodes, 2);
        assert_eq!(plan.accepted_len(), 2);
    }

    #[test]
    fn stops_at_first_mismatch_even_if_later_sibling_matches() {
        // 根下 0(10)、1(11)；0 下 2(20)；1 下 3(21)
        let mut tree = CandidateTree::new();
        tree.push(10, usize::MAX, 0.5).unwrap();
        tree.push(11, usize::MAX, 0.5).unwrap();
        tree.push(20, 0, 0.5).unwrap();
        tree.push(21, 1, 0.5).unwrap();

        // 根接受 10；节点 0 的 argmax=77（不匹配其子节点 2）→ 停止
        // 即使节点 1 的分支 11→21 也"匹配"，不能被接受（非连续接受）
        let plan = verify_greedy(&tree, 10, &[77, 21, 0, 0]).unwrap();
        assert_eq!(plan.accepted_nodes, vec![0]);
        assert_eq!(plan.bonus_token, 77);
        assert_eq!(plan.discarded_nodes, 3);
    }

    #[test]
    fn length_mismatch_is_an_error() {
        let tree = branching_tree();
        assert_eq!(
            verify_greedy(&tree, 10, &[10, 11]),
            Err(CoreError::MainTop1LenMismatch {
                expected: 4,
                got: 2
            })
        );
    }

    #[test]
    fn empty_tree_returns_root_bonus() {
        let tree = CandidateTree::new();
        let plan = verify_greedy(&tree, 5, &[]).unwrap();
        assert!(plan.accepted_nodes.is_empty());
        assert_eq!(plan.bonus_token, 5);
        assert_eq!(plan.discarded_nodes, 0);
    }
}
