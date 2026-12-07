//! Tree Attention Mask 构建（ancestor-closure）。
//!
//! **注意**：树的注意力掩码不是下三角矩阵。下三角只对应单链（chain）这一特例；
//! 树中兄弟分支必须互相不可见，否则候选概率会被污染。
//!
//! 约定：
//! - 节点按拓扑序排列，`parent[i] < i`，根节点父亲为 `usize::MAX`；
//! - mask 为 additive 形式：`0.0` = 可见，`f32::NEG_INFINITY` = 不可见；
//! - mask 形状 `[n, past_len + n]`（行主序），前 `past_len` 列是历史前缀（全可见）。

use crate::{CoreError, Result};

/// 校验 parent 数组：拓扑序、无越界。
///
/// 根节点（虚拟根）的父亲写为 `usize::MAX`。
pub fn validate_parent(parent: &[usize]) -> Result<()> {
    for (i, &p) in parent.iter().enumerate() {
        if p != usize::MAX && p >= i {
            return Err(CoreError::NotTopological { node: i, parent: p });
        }
    }
    Ok(())
}

/// 判断 `candidate` 是否为 `node` 的祖先或自身。
///
/// `parent` 需满足拓扑序；非法输入返回 `false`（函数内部有步数上限保护）。
pub fn is_ancestor_or_self(parent: &[usize], node: usize, candidate: usize) -> bool {
    let mut cur = node;
    for _ in 0..=parent.len() {
        if cur >= parent.len() {
            return false;
        }
        if cur == candidate {
            return true;
        }
        match parent[cur] {
            usize::MAX => return false,
            p => cur = p,
        }
    }
    false
}

/// 构建 `[n, past_len + n]` 的 additive 树掩码（行主序）。
///
/// 对每个节点 `i`：
/// - 历史列 `0..past_len` 全部可见；
/// - 树列 `past_len + j` 仅当 `j` 是 `i` 的祖先或自身时可见。
///
/// # Errors
///
/// `parent` 不满足拓扑序时返回 [`CoreError::NotTopological`]。
pub fn build_tree_mask(parent: &[usize], past_len: usize) -> Result<Vec<f32>> {
    validate_parent(parent)?;
    let n = parent.len();
    let cols = past_len + n;
    let mut mask = vec![f32::NEG_INFINITY; n * cols];

    for (i, row) in mask.chunks_mut(cols).enumerate() {
        row[..past_len].fill(0.0);
        let mut cur = i;
        loop {
            row[past_len + cur] = 0.0;
            match parent[cur] {
                usize::MAX => break,
                p => cur = p,
            }
        }
    }

    Ok(mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    const NEG_INF: f32 = f32::NEG_INFINITY;

    fn chain_parents(n: usize) -> Vec<usize> {
        (0..n)
            .map(|i| if i == 0 { usize::MAX } else { i - 1 })
            .collect()
    }

    fn visible(mask: &[f32], cols: usize, row: usize, col: usize) -> bool {
        mask[row * cols + col] == 0.0
    }

    #[test]
    fn rejects_non_topological_parents() {
        assert_eq!(
            validate_parent(&[usize::MAX, 1]),
            Err(CoreError::NotTopological { node: 1, parent: 1 })
        );
        assert!(validate_parent(&[usize::MAX, 0]).is_ok());
    }

    #[test]
    fn history_columns_are_always_visible() {
        let parent = [usize::MAX, 0, 0];
        let past = 3usize;
        let mask = build_tree_mask(&parent, past).unwrap();
        let cols = past + parent.len();
        for i in 0..parent.len() {
            for col in 0..past {
                assert!(visible(&mask, cols, i, col), "row {i}, history col {col}");
            }
        }
    }

    #[test]
    fn siblings_are_isolated() {
        // 0 是根；1、2 是兄弟；3 是 1 的孩子。
        let parent = [usize::MAX, 0, 0, 1];
        let past = 1usize;
        let mask = build_tree_mask(&parent, past).unwrap();
        let cols = past + parent.len();

        // 行 1（节点 1）：可见自身 1、祖先 0，不可见兄弟 2 与 3。
        assert!(visible(&mask, cols, 1, past));
        assert!(visible(&mask, cols, 1, past + 1));
        assert!(
            !visible(&mask, cols, 1, past + 2),
            "sibling 2 must be blocked"
        );
        assert!(!visible(&mask, cols, 1, past + 3));

        // 行 2（节点 2）：可见自身 2、祖先 0，不可见 1。
        assert!(visible(&mask, cols, 2, past));
        assert!(
            !visible(&mask, cols, 2, past + 1),
            "sibling 1 must be blocked"
        );
        assert!(visible(&mask, cols, 2, past + 2));

        // 行 3（节点 3）：可见 0、1、3；不可见 2。
        assert!(visible(&mask, cols, 3, past));
        assert!(visible(&mask, cols, 3, past + 1));
        assert!(!visible(&mask, cols, 3, past + 2));
        assert!(visible(&mask, cols, 3, past + 3));
    }

    #[test]
    fn chain_equals_lower_triangular() {
        let n = 6usize;
        let past = 2usize;
        let parent = chain_parents(n);
        let mask = build_tree_mask(&parent, past).unwrap();
        let cols = past + n;
        for i in 0..n {
            for j in 0..n {
                let expect = j <= i; // 单链：祖先闭包 == 下三角（含自身）
                assert_eq!(visible(&mask, cols, i, past + j), expect, "row {i} col {j}");
            }
        }
    }

    #[test]
    fn empty_tree_yields_empty_mask() {
        let mask = build_tree_mask(&[], 5).unwrap();
        assert!(mask.is_empty());
    }

    #[test]
    fn non_finite_entries_are_only_negative_infinity() {
        let parent = [usize::MAX, 0, 0, 1];
        let mask = build_tree_mask(&parent, 2).unwrap();
        for v in mask {
            assert!(v == 0.0 || v == NEG_INF);
        }
    }

    #[test]
    fn ancestor_helper_matches_mask() {
        let parent = [usize::MAX, 0, 0, 1, 2];
        for node in 0..parent.len() {
            for cand in 0..parent.len() {
                assert_eq!(
                    is_ancestor_or_self(&parent, node, cand),
                    build_tree_mask(&parent, 0).unwrap()[node * parent.len() + cand] == 0.0
                );
            }
        }
    }

    #[test]
    fn out_of_range_inputs_return_false() {
        let parent = [usize::MAX, 0];
        assert!(!is_ancestor_or_self(&parent, 9, 0));
        assert!(!is_ancestor_or_self(&parent, 0, 9));
    }
}
