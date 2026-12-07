//! 环形 KV Cache 的纯指针数学（与张量无关）。
//!
//! [`RingIndex`] 只负责“逻辑时间步 ↔ 物理槽位”的映射与游标推进，
//! 真实的 KV 读写由 `aoyuon-candle::RingBufferKVCache` 在其之上完成。

/// 环形缓冲游标状态。
///
/// 不变量：
/// - `window > 0`
/// - `write_ptr < window`
/// - `filled <= window`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingIndex {
    window: usize,
    write_ptr: usize,
    filled: usize,
}

impl RingIndex {
    /// 创建空的环形游标。
    ///
    /// # Panics
    ///
    /// `window == 0` 时 panic。
    pub fn new(window: usize) -> Self {
        assert!(window > 0, "ring window must be non-zero");
        Self {
            window,
            write_ptr: 0,
            filled: 0,
        }
    }

    /// 固定容量 W。
    #[inline]
    pub fn window(&self) -> usize {
        self.window
    }

    /// 已填充槽位数（`0..=window`）。
    #[inline]
    pub fn filled(&self) -> usize {
        self.filled
    }

    /// 下一个待写入的物理槽位（环形游标）。
    #[inline]
    pub fn write_pos(&self) -> usize {
        self.write_ptr
    }

    /// 缓冲是否已填满。
    #[inline]
    pub fn is_full(&self) -> bool {
        self.filled == self.window
    }

    /// 是否为空。
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.filled == 0
    }

    /// 窗口最旧一条的物理槽位；空时为 `None`。
    ///
    /// - 未满：最旧位置固定为 0；
    /// - 已满：最旧位置 == `write_ptr`（下一个被覆盖的槽位）。
    pub fn oldest_index(&self) -> Option<usize> {
        if self.filled == 0 {
            None
        } else if self.filled == self.window {
            Some(self.write_ptr)
        } else {
            Some(0)
        }
    }

    /// 窗口最新一条的物理槽位；空时为 `None`。
    pub fn newest_index(&self) -> Option<usize> {
        if self.filled == 0 {
            None
        } else {
            Some((self.write_ptr + self.window - 1) % self.window)
        }
    }

    /// 逻辑时间步 `t`（0 = 窗口最旧）对应的物理槽位。
    ///
    /// 公式：`physical = (oldest + t) mod W`；`t >= filled` 时返回 `None`。
    pub fn physical_index(&self, logical_t: usize) -> Option<usize> {
        if logical_t >= self.filled {
            return None;
        }
        let oldest = self.oldest_index()?;
        Some((oldest + logical_t) % self.window)
    }

    /// 逻辑窗口在物理缓冲上的分段区间 `(第一段, 第二段)`。
    ///
    /// 未回卷时第二段为空；回卷时按逻辑顺序为两段连续区间。
    pub fn segments(&self) -> (core::ops::Range<usize>, core::ops::Range<usize>) {
        match self.oldest_index() {
            None => (0..0, 0..0),
            Some(start) => {
                let end = start + self.filled;
                if end <= self.window {
                    (start..end, 0..0)
                } else {
                    (start..self.window, 0..end - self.window)
                }
            }
        }
    }

    /// 推进游标，返回本次写入的物理槽位（O(1)）。
    #[inline]
    pub fn advance(&mut self) -> usize {
        let slot = self.write_ptr;
        self.write_ptr = (self.write_ptr + 1) % self.window;
        self.filled = (self.filled + 1).min(self.window);
        slot
    }

    /// 清空（会话重置），不改变容量。
    pub fn reset(&mut self) {
        self.write_ptr = 0;
        self.filled = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    #[test]
    fn empty_ring_has_no_slots() {
        let ring = RingIndex::new(4);
        assert!(ring.is_empty());
        assert!(!ring.is_full());
        assert_eq!(ring.oldest_index(), None);
        assert_eq!(ring.newest_index(), None);
        assert_eq!(ring.physical_index(0), None);
        assert_eq!(ring.segments(), (0..0, 0..0));
    }

    #[test]
    fn filling_uses_ascending_slots() {
        let mut ring = RingIndex::new(4);
        assert_eq!(ring.advance(), 0);
        assert_eq!(ring.advance(), 1);
        assert_eq!(ring.advance(), 2);
        assert_eq!(ring.filled(), 3);
        assert_eq!(ring.oldest_index(), Some(0));
        assert_eq!(ring.newest_index(), Some(2));
        assert_eq!(ring.physical_index(0), Some(0));
        assert_eq!(ring.physical_index(2), Some(2));
        assert_eq!(ring.physical_index(3), None);
        assert_eq!(ring.segments(), (0..3, 0..0));
    }

    #[test]
    fn full_ring_wraps_and_overwrites_oldest() {
        let mut ring = RingIndex::new(4);
        for _ in 0..4 {
            ring.advance();
        }
        assert!(ring.is_full());
        assert_eq!(ring.write_pos(), 0);
        assert_eq!(ring.oldest_index(), Some(0));
        assert_eq!(ring.newest_index(), Some(3));

        // 再写一条：覆盖槽位 0，逻辑顺序变为 1,2,3,0
        assert_eq!(ring.advance(), 0);
        assert_eq!(ring.write_pos(), 1);
        assert_eq!(ring.oldest_index(), Some(1));
        assert_eq!(ring.newest_index(), Some(0));
        let logical: Vec<usize> = (0..4).map(|t| ring.physical_index(t).unwrap()).collect();
        assert_eq!(logical, vec![1, 2, 3, 0]);
        assert_eq!(ring.segments(), (1..4, 0..1));
    }

    #[test]
    fn segments_are_empty_or_single_when_not_wrapped() {
        let mut ring = RingIndex::new(5);
        for _ in 0..5 {
            ring.advance();
        }
        assert_eq!(ring.segments(), (0..5, 0..0));

        ring.advance();
        assert_eq!(ring.segments(), (1..5, 0..1));

        ring.reset();
        assert!(ring.is_empty());
        assert_eq!(ring.write_pos(), 0);
    }

    /// 与 VecDeque 参考模型逐步比对：每个逻辑位置的物理槽都能读回正确的时间步。
    #[test]
    fn matches_vecdeque_reference_over_xorshift_sequence() {
        let window = 7usize;
        let mut ring = RingIndex::new(window);
        let mut reference: VecDeque<u64> = VecDeque::new();
        let mut slots = vec![u64::MAX; window];

        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for step in 0..10_000u64 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;

            let slot = ring.advance();
            slots[slot] = step;
            if reference.len() == window {
                reference.pop_front();
            }
            reference.push_back(step);

            assert_eq!(ring.filled(), reference.len());
            for (t, &expected) in reference.iter().enumerate() {
                let phys = ring.physical_index(t).expect("logical index in range");
                assert_eq!(slots[phys], expected, "step {step}, logical {t}");
            }
            // 越界必须返回 None
            assert_eq!(ring.physical_index(reference.len()), None);
        }
    }
}
