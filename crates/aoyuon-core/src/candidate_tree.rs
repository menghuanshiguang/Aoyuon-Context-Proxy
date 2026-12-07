//! 候选树：BFS 拓扑序存储，`parent < index`。

use crate::{CoreError, Result};

/// 候选树节点。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CandidateNode {
    /// 候选 Token id。
    pub token_id: u32,
    /// 父节点下标；`usize::MAX` 表示直接挂在虚拟根下。
    pub parent: usize,
    /// Draft 给出的排序分数（当前为 logit；用于日志与调度，不参与贪心判定）。
    pub score: f32,
}

/// 候选树。
///
/// 节点按下标递增的拓扑序插入：父节点必须先于子节点存在。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CandidateTree {
    nodes: Vec<CandidateNode>,
}

impl CandidateTree {
    /// 创建空树。
    pub fn new() -> Self {
        Self::default()
    }

    /// 节点数。
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// 全部节点（拓扑序）。
    pub fn nodes(&self) -> &[CandidateNode] {
        &self.nodes
    }

    /// 追加一个节点，返回其下标。
    ///
    /// # Errors
    ///
    /// - 父节点下标不是 `usize::MAX` 且不位于当前节点之前时，返回
    ///   [`CoreError::NotTopological`]。
    pub fn push(&mut self, token_id: u32, parent: usize, score: f32) -> Result<usize> {
        let idx = self.nodes.len();
        if parent != usize::MAX && parent >= idx {
            return Err(CoreError::NotTopological { node: idx, parent });
        }
        self.nodes.push(CandidateNode {
            token_id,
            parent,
            score,
        });
        Ok(idx)
    }

    /// 读取节点。
    ///
    /// # Errors
    ///
    /// 下标越界时返回 [`CoreError::NodeOutOfRange`]。
    pub fn node(&self, i: usize) -> Result<&CandidateNode> {
        self.nodes.get(i).ok_or(CoreError::NodeOutOfRange(i))
    }

    /// 父节点下标；根节点返回 `usize::MAX`。
    pub fn parent_of(&self, i: usize) -> Result<usize> {
        Ok(self.node(i)?.parent)
    }

    /// 某个节点的全部子节点（按插入顺序）。
    ///
    /// `parent == usize::MAX` 表示取虚拟根的直接孩子。
    pub fn children_of(&self, parent: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.nodes.len()).filter(move |&i| self.nodes[i].parent == parent)
    }

    /// 从节点到根（含自身）的祖先链。
    ///
    /// # Errors
    ///
    /// 下标越界时返回 [`CoreError::NodeOutOfRange`]。
    pub fn ancestor_chain(&self, i: usize) -> Result<Vec<usize>> {
        self.node(i)?;
        let mut chain = Vec::new();
        let mut cur = i;
        loop {
            chain.push(cur);
            match self.nodes[cur].parent {
                usize::MAX => break,
                p => cur = p,
            }
        }
        Ok(chain)
    }

    /// 节点深度：直接挂在虚拟根下的节点深度为 1。
    ///
    /// # Errors
    ///
    /// 下标越界时返回 [`CoreError::NodeOutOfRange`]。
    pub fn depth_of(&self, i: usize) -> Result<usize> {
        Ok(self.ancestor_chain(i)?.len())
    }

    /// 树的最大深度（空树为 0）。
    pub fn max_depth(&self) -> usize {
        (0..self.nodes.len())
            .map(|i| self.depth_of(i).unwrap_or(0))
            .max()
            .unwrap_or(0)
    }

    /// 与 [`crate::tree_mask::build_tree_mask`] 直接对接的 parent 数组。
    pub fn parent_links(&self) -> Vec<usize> {
        self.nodes.iter().map(|n| n.parent).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 构造一个典型树：
    /// 0(10) 1(20) 挂在根下；2(30) 挂在 0 下；3(40) 挂在 1 下；4(50) 挂在 2 下。
    fn sample_tree() -> CandidateTree {
        let mut tree = CandidateTree::new();
        tree.push(10, usize::MAX, 0.9).unwrap();
        tree.push(20, usize::MAX, 0.8).unwrap();
        tree.push(30, 0, 0.7).unwrap();
        tree.push(40, 1, 0.6).unwrap();
        tree.push(50, 2, 0.5).unwrap();
        tree
    }

    #[test]
    fn push_requires_topological_order() {
        let mut tree = CandidateTree::new();
        assert_eq!(
            tree.push(1, 0, 0.1),
            Err(CoreError::NotTopological { node: 0, parent: 0 })
        );
        assert!(tree.is_empty());
        tree.push(7, usize::MAX, 0.1).unwrap();
        assert_eq!(tree.len(), 1);
    }

    #[test]
    fn children_and_depth() {
        let tree = sample_tree();
        let roots: Vec<usize> = tree.children_of(usize::MAX).collect();
        assert_eq!(roots, vec![0, 1]);

        let children_of_0: Vec<usize> = tree.children_of(0).collect();
        assert_eq!(children_of_0, vec![2]);

        assert_eq!(tree.depth_of(0).unwrap(), 1);
        assert_eq!(tree.depth_of(4).unwrap(), 3);
        assert_eq!(tree.max_depth(), 3);
        assert_eq!(tree.ancestor_chain(4).unwrap(), vec![4, 2, 0]);
    }

    #[test]
    fn parent_links_match_nodes() {
        let tree = sample_tree();
        assert_eq!(tree.parent_links(), vec![usize::MAX, usize::MAX, 0, 1, 2]);
    }

    #[test]
    fn node_out_of_range() {
        let tree = sample_tree();
        assert_eq!(tree.node(9), Err(CoreError::NodeOutOfRange(9)));
        assert_eq!(tree.parent_of(9), Err(CoreError::NodeOutOfRange(9)));
    }
}
