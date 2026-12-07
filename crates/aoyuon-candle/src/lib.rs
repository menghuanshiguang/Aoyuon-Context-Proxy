//! # aoyuon-candle
//!
//! [`aoyuon-core`] 的 Candle 张量后端：
//!
//! - [`ring_buffer::RingBufferKVCache`]：副槽位固定容量环形 KV Cache，
//!   使用 `Tensor::slice_set` 原地覆盖最旧槽位，O(1) 增量更新、不 realloc；
//! - 逻辑窗口以 `narrow` 零拷贝视图暴露（回卷时拆成两段）。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod ring_buffer;

pub use ring_buffer::RingBufferKVCache;
