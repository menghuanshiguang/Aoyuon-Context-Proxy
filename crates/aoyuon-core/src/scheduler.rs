//! 动态熵调度：监控输出分布熵值，低熵加宽加深，高熵熔断降级。

use crate::{DraftBudget, EngineConfig};

/// 调度模式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// 熔断：本步不提案，退化为单 Token 顺序生成。
    Fused,
    /// 常规：中等分支预算。
    Normal,
    /// 激进：低熵场景，最大化分支宽度与深度。
    Aggressive,
}

/// 数值稳定的 softmax 熵（自然对数，nats）。
///
/// - 忽略 `NaN` / `±inf` 的非有限 logits；
/// - 没有任何有限值时返回 [`f32::INFINITY`]（宁可熔断，不可乱猜）。
pub fn softmax_entropy(logits: &[f32]) -> f32 {
    let mut max = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max {
            max = v;
        }
    }
    if !max.is_finite() {
        return f32::INFINITY;
    }

    let mut sum = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            sum += ((v - max) as f64).exp();
        }
    }
    if sum <= 0.0 {
        return f32::INFINITY;
    }

    let ln_sum = sum.ln();
    let mut h = 0.0f64;
    for &v in logits {
        if !v.is_finite() {
            continue;
        }
        let p = ((v - max) as f64).exp() / sum;
        if p > 0.0 {
            // ln(p) = (v - max) - ln(sum)，避免再次取对数
            let ln_p = f64::from(v - max) - ln_sum;
            h -= p * ln_p;
        }
    }

    if !h.is_finite() || h <= 0.0 {
        0.0
    } else {
        h as f32
    }
}

/// 根据熵值选择调度模式。
pub fn decide_mode(entropy: f32, cfg: &EngineConfig) -> Mode {
    if !entropy.is_finite() || entropy >= cfg.entropy_fuse {
        Mode::Fused
    } else if entropy <= cfg.entropy_grow {
        Mode::Aggressive
    } else {
        Mode::Normal
    }
}

/// 根据模式给出单步提案预算。
pub fn decide_budget(mode: Mode, cfg: &EngineConfig) -> DraftBudget {
    match mode {
        Mode::Fused => DraftBudget {
            top_k: 0,
            max_depth: 0,
            max_nodes: 0,
        },
        Mode::Normal => DraftBudget {
            top_k: cfg.top_k.clamp(1, 2),
            max_depth: (cfg.max_draft_depth / 2).max(1),
            max_nodes: (cfg.max_tree_nodes / 2).max(1),
        },
        Mode::Aggressive => DraftBudget {
            top_k: cfg.top_k.max(1),
            max_depth: cfg.max_draft_depth.max(1),
            max_nodes: cfg.max_tree_nodes.max(1),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_distribution_entropy_is_ln_vocab() {
        let logits = vec![0.0f32; 100];
        let h = softmax_entropy(&logits);
        assert!((h - 100f32.ln()).abs() < 1e-4, "h = {h}");
    }

    #[test]
    fn peaked_distribution_entropy_is_near_zero() {
        let mut logits = vec![0.0f32; 100];
        logits[7] = 50.0;
        assert!(softmax_entropy(&logits) < 1e-3);
    }

    #[test]
    fn entropy_is_shift_invariant_and_nan_safe() {
        let a = softmax_entropy(&[1.0, 2.0, 3.0]);
        let b = softmax_entropy(&[1001.0, 1002.0, 1003.0]);
        assert!((a - b).abs() < 1e-4);

        assert_eq!(softmax_entropy(&[f32::NAN]), f32::INFINITY);
        assert_eq!(softmax_entropy(&[]), f32::INFINITY);
        assert_eq!(
            softmax_entropy(&[f32::NEG_INFINITY, f32::INFINITY]),
            f32::INFINITY
        );
    }

    #[test]
    fn modes_follow_thresholds() {
        let cfg = EngineConfig::default(); // fuse 3.0 / grow 1.0
        assert_eq!(decide_mode(4.5, &cfg), Mode::Fused);
        assert_eq!(decide_mode(3.0, &cfg), Mode::Fused);
        assert_eq!(decide_mode(2.0, &cfg), Mode::Normal);
        assert_eq!(decide_mode(1.0, &cfg), Mode::Aggressive);
        assert_eq!(decide_mode(0.2, &cfg), Mode::Aggressive);
        assert_eq!(decide_mode(f32::INFINITY, &cfg), Mode::Fused);
        assert_eq!(decide_mode(f32::NAN, &cfg), Mode::Fused);
    }

    #[test]
    fn budgets_are_ordered_by_aggressiveness() {
        let cfg = EngineConfig::default();
        let fused = decide_budget(Mode::Fused, &cfg);
        let normal = decide_budget(Mode::Normal, &cfg);
        let aggressive = decide_budget(Mode::Aggressive, &cfg);

        assert_eq!(
            fused,
            DraftBudget {
                top_k: 0,
                max_depth: 0,
                max_nodes: 0
            }
        );
        assert!(normal.top_k >= 1 && normal.top_k <= 2);
        assert!(aggressive.top_k >= normal.top_k);
        assert!(aggressive.max_depth >= normal.max_depth);
        assert!(aggressive.max_nodes >= normal.max_nodes);
    }
}
