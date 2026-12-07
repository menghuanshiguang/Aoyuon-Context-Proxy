//! 副槽位环形 KV Cache（Candle 张量后端）。
//!
//! 存储布局：每层一张 `[window, n_kv_heads, head_dim]` 的连续张量。
//! 新 Token 通过 `Tensor::slice_set` **原地覆盖**最旧槽位：O(1)、不 realloc、
//! 不追加 `[MASK]`。逻辑窗口用 `narrow` 零拷贝暴露，回卷时拆成两段。

use std::ops::Range;

use aoyuon_core::RingIndex;
use candle_core::{DType, Device, Result, Tensor};

/// 固定容量环形 KV Cache。
#[derive(Debug)]
pub struct RingBufferKVCache {
    /// 逻辑步 ↔ 物理槽位指针数学（aoyuon-core）。
    index: RingIndex,
    /// 每层 K：`[window, n_kv_heads, head_dim]`。
    k: Vec<Tensor>,
    /// 每层 V：`[window, n_kv_heads, head_dim]`。
    v: Vec<Tensor>,
    /// 每个物理槽位的绝对 Token 位置（RoPE 用）。
    abs_pos: Vec<u64>,
    /// 缓存 dtype（一期 FP16/BF16，预留 FP8）。
    dtype: DType,
    /// 张量所在设备。
    device: Device,
}

impl RingBufferKVCache {
    /// 预分配全部层缓冲（一次性分配，此后永不扩容）。
    ///
    /// # Errors
    ///
    /// `window == 0` 或张量分配失败时返回 Candle 错误。
    pub fn new(
        num_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        window: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        if window == 0 {
            candle_core::bail!("ring window must be non-zero");
        }
        let mut k = Vec::with_capacity(num_layers);
        let mut v = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            k.push(Tensor::zeros(
                (window, n_kv_heads, head_dim),
                dtype,
                device,
            )?);
            v.push(Tensor::zeros(
                (window, n_kv_heads, head_dim),
                dtype,
                device,
            )?);
        }
        Ok(Self {
            index: RingIndex::new(window),
            k,
            v,
            abs_pos: vec![0; window],
            dtype,
            device: device.clone(),
        })
    }

    /// 固定容量 W。
    pub fn window(&self) -> usize {
        self.index.window()
    }

    /// 已填充槽位数。
    pub fn filled(&self) -> usize {
        self.index.filled()
    }

    /// 下一个待覆盖的物理槽位。
    pub fn write_pos(&self) -> usize {
        self.index.write_pos()
    }

    /// 是否已填满。
    pub fn is_full(&self) -> bool {
        self.index.is_full()
    }

    /// 缓存 dtype。
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// 缓存所在设备。
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// 层数。
    pub fn num_layers(&self) -> usize {
        self.k.len()
    }

    /// 物理槽位保存的绝对 Token 位置；越界返回 `None`。
    pub fn abs_pos(&self, physical_slot: usize) -> Option<u64> {
        self.abs_pos.get(physical_slot).copied()
    }

    /// 逻辑窗口的分段物理区间：`(第一段, 第二段)`；未回卷时第二段为空。
    pub fn segments(&self) -> (Range<usize>, Range<usize>) {
        self.index.segments()
    }

    /// 写入一个 Token 在所有层的 KV：原地覆盖最旧槽位，返回物理槽位。
    ///
    /// `ks[l]` / `vs[l]` 形状必须为 `[n_kv_heads, head_dim]`（rank 2），
    /// 内部 `unsqueeze(0)` 成 `[1, n_kv_heads, head_dim]` 后原地写入。
    ///
    /// # Errors
    ///
    /// 层数或单层形状不匹配、dtype/device 不一致时返回 Candle 错误。
    pub fn push_token(&mut self, ks: &[Tensor], vs: &[Tensor], abs_pos: u64) -> Result<usize> {
        let layers = self.k.len();
        if ks.len() != layers || vs.len() != layers {
            candle_core::bail!(
                "layer count mismatch: push {} k / {} v, cache has {} layers",
                ks.len(),
                vs.len(),
                layers
            );
        }

        let slot = self.index.advance();
        for (layer, k_new) in ks.iter().enumerate() {
            // [H, D] -> [1, H, D]，slice_set 要求 rank 一致
            let src = k_new.unsqueeze(0)?;
            self.k[layer].slice_set(&src, 0, slot)?;
        }
        for (layer, v_new) in vs.iter().enumerate() {
            let src = v_new.unsqueeze(0)?;
            self.v[layer].slice_set(&src, 0, slot)?;
        }
        self.abs_pos[slot] = abs_pos;
        Ok(slot)
    }

    /// 某层 K 的逻辑窗口视图（零拷贝 `narrow`，返回一段或两段）。
    ///
    /// # Errors
    ///
    /// 层下标越界时返回 Candle 错误。
    pub fn k_window(&self, layer: usize) -> Result<(Tensor, Option<Tensor>)> {
        Self::window_view(&self.k, layer, self.segments())
    }

    /// 某层 V 的逻辑窗口视图（零拷贝 `narrow`，返回一段或两段）。
    ///
    /// # Errors
    ///
    /// 层下标越界时返回 Candle 错误。
    pub fn v_window(&self, layer: usize) -> Result<(Tensor, Option<Tensor>)> {
        Self::window_view(&self.v, layer, self.segments())
    }

    fn window_view(
        buffers: &[Tensor],
        layer: usize,
        segments: (Range<usize>, Range<usize>),
    ) -> Result<(Tensor, Option<Tensor>)> {
        let Some(buffer) = buffers.get(layer) else {
            candle_core::bail!("layer {layer} out of range ({} layers)", buffers.len());
        };
        let (first, second) = segments;
        if first.is_empty() {
            // 空窗口：返回一个形状合法的空视图
            return Ok((buffer.narrow(0, 0, 0)?, None));
        }
        let head = buffer.narrow(0, first.start, first.len())?;
        let tail = if second.is_empty() {
            None
        } else {
            Some(buffer.narrow(0, second.start, second.len())?)
        };
        Ok((head, tail))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn micro(step: f32, heads: usize, dim: usize) -> Tensor {
        let data: Vec<f32> = (0..heads * dim).map(|i| step * 100.0 + i as f32).collect();
        Tensor::from_vec(data, (heads, dim), &Device::Cpu).unwrap()
    }

    #[test]
    fn push_wraps_and_overwrites_oldest_in_place() -> Result<()> {
        let mut cache = RingBufferKVCache::new(1, 2, 3, 4, DType::F32, &Device::Cpu)?;
        for step in 0..6u32 {
            let k = micro(step as f32, 2, 3);
            let v = micro(step as f32, 2, 3);
            let slot = cache.push_token(&[k], &[v], step as u64)?;
            assert_eq!(slot as u32, step % 4);
        }

        assert_eq!(cache.filled(), 4);
        assert!(cache.is_full());
        assert_eq!(cache.write_pos(), 2);
        assert_eq!(cache.window(), 4);

        // 逻辑窗口：物理 [2,3,0,1] → 时间步 [4,3,2,5]
        assert_eq!(cache.segments(), (2..4, 0..2));
        assert_eq!(cache.abs_pos(2), Some(4));
        assert_eq!(cache.abs_pos(3), Some(3));
        assert_eq!(cache.abs_pos(0), Some(2));
        assert_eq!(cache.abs_pos(1), Some(5));

        let (head, tail) = cache.k_window(0)?;
        let tail = tail.expect("wrapped window must have a second segment");
        let head = head.to_vec3::<f32>()?;
        let tail = tail.to_vec3::<f32>()?;
        assert_eq!(head.len(), 2);
        assert_eq!(tail.len(), 2);
        assert_eq!(head[0][0][0], 4.0 * 100.0);
        assert_eq!(head[1][0][0], 3.0 * 100.0);
        assert_eq!(tail[0][0][0], 2.0 * 100.0);
        assert_eq!(tail[1][0][0], 5.0 * 100.0);
        Ok(())
    }

    #[test]
    fn unwrapped_window_is_single_segment() -> Result<()> {
        let mut cache = RingBufferKVCache::new(2, 1, 2, 8, DType::F32, &Device::Cpu)?;
        for step in 0..3u32 {
            cache.push_token(
                &[micro(step as f32, 1, 2), micro(step as f32, 1, 2)],
                &[micro(step as f32, 1, 2), micro(step as f32, 1, 2)],
                step as u64,
            )?;
        }
        assert_eq!(cache.segments(), (0..3, 0..0));
        let (head, tail) = cache.k_window(1)?;
        assert!(tail.is_none());
        assert_eq!(head.dims(), &[3, 1, 2]);
        Ok(())
    }

    #[test]
    fn empty_window_is_zero_length_view() -> Result<()> {
        let cache = RingBufferKVCache::new(1, 1, 2, 8, DType::F32, &Device::Cpu)?;
        let (head, tail) = cache.k_window(0)?;
        assert_eq!(head.dims(), &[0, 1, 2]);
        assert!(tail.is_none());
        Ok(())
    }

    #[test]
    fn layer_and_shape_mismatches_are_rejected() -> Result<()> {
        let mut cache = RingBufferKVCache::new(2, 1, 2, 4, DType::F32, &Device::Cpu)?;
        let k = micro(0.0, 1, 2);
        let err = cache.push_token(&[k], &[], 0);
        assert!(err.is_err());

        let mut cache = RingBufferKVCache::new(1, 1, 2, 4, DType::F32, &Device::Cpu)?;
        let bad = micro(0.0, 2, 3); // 形状不匹配
        let err = cache.push_token(&[bad], &[micro(0.0, 2, 3)], 0);
        assert!(err.is_err());
        Ok(())
    }

    #[test]
    fn zero_window_is_rejected() {
        assert!(RingBufferKVCache::new(1, 1, 2, 0, DType::F32, &Device::Cpu).is_err());
    }
}
