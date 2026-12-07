//! 统一错误类型（零依赖，手写 `Display`/`Error`）。

use std::fmt;

/// 预测核心的错误。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreError {
    /// 环形窗口容量为 0。
    ZeroWindow,

    /// 节点下标越界。
    NodeOutOfRange(usize),

    /// 父节点必须位于当前节点之前（BFS 拓扑序）。
    NotTopological {
        /// 当前节点下标。
        node: usize,
        /// 非法的父节点下标。
        parent: usize,
    },

    /// 候选树节点数超过配置上限。
    TooManyNodes {
        /// 配置的最大节点数。
        max: usize,
    },

    /// 主槽位逐节点 argmax 数量与树节点数不一致。
    MainTop1LenMismatch {
        /// 树节点数。
        expected: usize,
        /// 主槽位给出的 argmax 数量。
        got: usize,
    },

    /// 模型侧 logits 源返回错误（字符串透传）。
    SourceError(String),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CoreError::ZeroWindow => write!(f, "ring window must be non-zero"),
            CoreError::NodeOutOfRange(i) => write!(f, "node index {i} out of range"),
            CoreError::NotTopological { node, parent } => write!(
                f,
                "parent index {parent} must be < node index {node} (topological order required)"
            ),
            CoreError::TooManyNodes { max } => {
                write!(f, "candidate tree exceeds max nodes ({max})")
            }
            CoreError::MainTop1LenMismatch { expected, got } => write!(
                f,
                "main top1 length mismatch: tree has {expected} nodes, got {got}"
            ),
            CoreError::SourceError(msg) => write!(f, "logits source error: {msg}"),
        }
    }
}

impl std::error::Error for CoreError {}

/// 核心库结果类型。
pub type Result<T> = std::result::Result<T, CoreError>;
