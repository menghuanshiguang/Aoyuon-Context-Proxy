//! Logits 采样工具（一期：贪心 + Top-K 候选，不做 rejection sampling）。

use std::cmp::Ordering;

/// 取 logits 的 argmax；NaN 视为 `-inf`。空输入返回 0（调用方保证非空）。
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        let v = if v.is_nan() { f32::NEG_INFINITY } else { v };
        if v > best_v {
            best_v = v;
            best = i as u32;
        }
    }
    best
}

/// Top-K：按 logit 降序返回 `(token_id, logit)`；平局按 token id 升序；NaN 丢弃。
pub fn top_k(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut items: Vec<(u32, f32)> = logits
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, v)| !v.is_nan())
        .map(|(i, v)| (i as u32, v))
        .collect();
    items.sort_unstable_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    items.truncate(k);
    items
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_picks_largest_and_ignores_nan() {
        assert_eq!(argmax(&[0.1, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[f32::NAN, 0.5, 0.4]), 1);
        assert_eq!(argmax(&[f32::NAN]), 0);
    }

    #[test]
    fn top_k_sorted_and_truncated() {
        let logits = [0.1, 5.0, 2.0, 4.0];
        assert_eq!(top_k(&logits, 2), vec![(1, 5.0), (3, 4.0)]);
        assert_eq!(top_k(&logits, 10).len(), 4);
        assert!(top_k(&logits, 0).is_empty());
    }

    #[test]
    fn top_k_ties_break_by_token_id() {
        let logits = [3.0, 3.0, 3.0];
        assert_eq!(top_k(&logits, 3), vec![(0, 3.0), (1, 3.0), (2, 3.0)]);
    }

    #[test]
    fn top_k_drops_nan() {
        let logits = [f32::NAN, 1.0, 2.0];
        assert_eq!(top_k(&logits, 3), vec![(2, 2.0), (1, 1.0)]);
    }
}
