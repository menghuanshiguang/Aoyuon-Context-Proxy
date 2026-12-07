//! 全局配置与基础类型。

/// 引擎配置（一期覆盖 Draft 侧预测算法）。
#[derive(Debug, Clone, PartialEq)]
pub struct EngineConfig {
    /// 副槽位环形窗口容量 W（默认 50）。
    pub draft_window: usize,
    /// 单次提案候选树最大节点数（默认 32）。
    pub max_tree_nodes: usize,
    /// 最大预测深度，根到叶的节点数上限（默认 8）。
    pub max_draft_depth: usize,
    /// Top-K 分支宽度（默认 4）。
    pub top_k: usize,
    /// 熵熔断阈值（nats，默认 3.0）：高于此值本步不提案。
    pub entropy_fuse: f32,
    /// 低熵加长阈值（nats，默认 1.0）：低于此值加宽加深。
    pub entropy_grow: f32,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            draft_window: 50,
            max_tree_nodes: 32,
            max_draft_depth: 8,
            top_k: 4,
            entropy_fuse: 3.0,
            entropy_grow: 1.0,
        }
    }
}

/// 单步提案预算，由 [`crate::scheduler`] 根据熵值给出。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftBudget {
    /// Top-K 分支宽度；0 表示本步不提案（熔断降级）。
    pub top_k: usize,
    /// 最大预测深度（根到叶的节点数）；0 表示不提案。
    pub max_depth: usize,
    /// 候选树最大节点数；0 表示不提案。
    pub max_nodes: usize,
}

/// 一个已确认 Token 及其来源。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcceptedToken {
    /// Token id（模型词表下标）。
    pub id: u32,
    /// 是否由 Draft 提案并被接受。
    pub from_draft: bool,
}
