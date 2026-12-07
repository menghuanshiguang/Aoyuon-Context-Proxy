//! 上下文覆盖门控：Draft 窗口是否还能看到完整上下文。
//!
//! 标定结论：Draft 窗口一旦小于 prompt + 已生成长度，接受率会从 ~100% 跌到 ~20%。
//! 因此调度层必须显式门控，避免“越投机越慢”。

use crate::{decide_mode, EngineConfig, Mode};

/// 窗口对完整上下文的覆盖率（0.0–1.0）。
pub fn coverage_ratio(window: usize, prompt_len: usize, generated: usize) -> f32 {
    if window == 0 {
        return 0.0;
    }
    let total = prompt_len.saturating_add(generated).max(1);
    (window as f32 / total as f32).min(1.0)
}

/// 覆盖率是否达到阈值（低于阈值时应熔断提案）。
pub fn coverage_gate(
    window: usize,
    prompt_len: usize,
    generated: usize,
    min_ratio: f32,
) -> bool {
    coverage_ratio(window, prompt_len, generated) >= min_ratio
}

/// 结合熵与覆盖率选择模式：覆盖率不足时强制 Fused。
pub fn decide_mode_with_coverage(
    entropy: f32,
    coverage: f32,
    cfg: &EngineConfig,
) -> Mode {
    if coverage < 1.0 {
        Mode::Fused
    } else {
        decide_mode(entropy, cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ratio_caps_at_one() {
        assert_eq!(coverage_ratio(512, 296, 0), 1.0);
        assert!((coverage_ratio(50, 296, 0) - 50.0 / 296.0).abs() < 1e-6);
        assert_eq!(coverage_ratio(0, 296, 0), 0.0);
    }

    #[test]
    fn gate_reacts_to_generation_growth() {
        assert!(coverage_gate(512, 296, 100, 0.98));
        assert!(!coverage_gate(512, 296, 400, 0.98));
        assert!(!coverage_gate(50, 296, 0, 0.98));
    }

    #[test]
    fn low_coverage_forces_fused() {
        let cfg = EngineConfig::default();
        assert_eq!(decide_mode_with_coverage(0.5, 0.5, &cfg), Mode::Fused);
        assert_eq!(
            decide_mode_with_coverage(0.5, 1.0, &cfg),
            decide_mode(0.5, &cfg)
        );
    }
}
