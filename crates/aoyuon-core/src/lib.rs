//! # aoyuon-core
//!
//! Draft 侧投机解码预测算法核心，零张量依赖、零模型权重依赖：
//!
//! - [`ring`]：环形 KV 的逻辑步 ↔ 物理槽位指针数学；
//! - [`tree_mask`]：ancestor-closure Tree Attention Mask（非下三角）；
//! - [`candidate_tree`]：BFS 拓扑序候选树；
//! - [`draft`]：通过 [`draft::LogitsSource`] 展开预算受限的候选树；
//! - [`verify`]：贪心树验证与非连续前缀接受；
//! - [`calibration`]：接受率 / 每步产出的标定统计；
//! - [`scheduler`]：基于输出熵的分支深度调度；
//! - [`sampling`]：argmax / Top-K。
//!
//! 设计目标：本 crate 可在秒级完成 `cargo test`，供 GitHub Actions 快速验证，
//! 并可在后续以 C ABI 形式嵌入 kvmem。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod calibration;
pub mod candidate_tree;
pub mod coverage;
pub mod draft;
pub mod error;
pub mod ring;
pub mod sampling;
pub mod scheduler;
pub mod tree_mask;
pub mod types;
pub mod verify;

pub use calibration::CalibrationReport;
pub use candidate_tree::{CandidateNode, CandidateTree};
pub use coverage::{coverage_gate, coverage_ratio, decide_mode_with_coverage};
pub use draft::{effective_budget, expand_tree, LogitsSource};
pub use error::{CoreError, Result};
pub use ring::RingIndex;
pub use sampling::{argmax, top_k};
pub use scheduler::{decide_budget, decide_mode, softmax_entropy, Mode};
pub use tree_mask::{build_tree_mask, is_ancestor_or_self, validate_parent};
pub use types::{AcceptedToken, DraftBudget, EngineConfig};
pub use verify::{verify_greedy, AcceptPlan};
