//! 接受率标定：把逐步验证结果聚合成可比较的指标。
//!
//! 该模块用于 Phase 2 的真实 logits 校准：对同一段文本重复执行
//! 「Draft 提案 → Main 贪心验证」，统计接受率与每步产出，用于比较不同
//! Top-K / 深度 / 熵阈值配置。

use crate::verify::AcceptPlan;

/// 接受率报告（可跨多步累计）。
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct CalibrationReport {
    /// 已记录的验证步数。
    pub steps: u64,
    /// 累计提出的候选节点数（接受 + 废弃）。
    pub proposed: u64,
    /// 累计被接受的 Draft Token 数。
    pub accepted: u64,
    /// 累计实际输出的 Token 数（接受数 + 每步 1 个 bonus）。
    pub emitted: u64,
}

impl CalibrationReport {
    /// 记录一步验证结果。
    pub fn record(&mut self, plan: &AcceptPlan) {
        self.steps += 1;
        self.proposed += (plan.accepted_len() + plan.discarded_nodes) as u64;
        self.accepted += plan.accepted_len() as u64;
        self.emitted += (plan.accepted_len() + 1) as u64;
    }

    /// 接受率 = 接受数 / 提出数；无提案时为 0。
    pub fn acceptance_rate(&self) -> f32 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f32 / self.proposed as f32
        }
    }

    /// 平均每步接受的 Draft Token 数。
    pub fn mean_accepted_len(&self) -> f32 {
        if self.steps == 0 {
            0.0
        } else {
            self.accepted as f32 / self.steps as f32
        }
    }

    /// 平均每步输出的 Token 数（含 bonus）。
    pub fn mean_emitted_per_step(&self) -> f32 {
        if self.steps == 0 {
            0.0
        } else {
            self.emitted as f32 / self.steps as f32
        }
    }

    /// 相对「每步 1 Token」的加速比。
    pub fn speedup_vs_sequential(&self) -> f32 {
        self.mean_emitted_per_step()
    }

    /// 合并另一份报告（并行评测不同区间时使用）。
    pub fn merge(&mut self, other: &Self) {
        self.steps += other.steps;
        self.proposed += other.proposed;
        self.accepted += other.accepted;
        self.emitted += other.emitted;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(accepted: usize, discarded: usize) -> AcceptPlan {
        AcceptPlan {
            accepted_nodes: (0..accepted).collect(),
            accepted_tokens: vec![0; accepted],
            bonus_token: 7,
            discarded_nodes: discarded,
        }
    }

    #[test]
    fn empty_report_is_zero() {
        let r = CalibrationReport::default();
        assert_eq!(r.acceptance_rate(), 0.0);
        assert_eq!(r.mean_accepted_len(), 0.0);
        assert_eq!(r.speedup_vs_sequential(), 0.0);
    }

    #[test]
    fn records_acceptance_and_emission() {
        let mut r = CalibrationReport::default();
        r.record(&plan(3, 1)); // 4 proposed, 3 accepted, 4 emitted
        r.record(&plan(0, 2)); // 2 proposed, 0 accepted, 1 emitted

        assert_eq!(r.steps, 2);
        assert_eq!(r.proposed, 6);
        assert_eq!(r.accepted, 3);
        assert_eq!(r.emitted, 5);
        assert!((r.acceptance_rate() - 0.5).abs() < 1e-6);
        assert!((r.mean_accepted_len() - 1.5).abs() < 1e-6);
        assert!((r.mean_emitted_per_step() - 2.5).abs() < 1e-6);
        assert!((r.speedup_vs_sequential() - 2.5).abs() < 1e-6);
    }

    #[test]
    fn merge_adds_all_counters() {
        let mut a = CalibrationReport::default();
        a.record(&plan(1, 0));
        let mut b = CalibrationReport::default();
        b.record(&plan(2, 2));
        a.merge(&b);

        assert_eq!(a.steps, 2);
        assert_eq!(a.proposed, 5);
        assert_eq!(a.accepted, 3);
        assert_eq!(a.emitted, 5);
    }
}
