//! # aoyuon-candle
//!
//! [`aoyuon-core`] 的 Candle 张量后端：
//!
//! - [`ring_buffer::RingBufferKVCache`]：副槽位固定容量环形 KV Cache，
//!   使用 `Tensor::slice_set` 原地覆盖最旧槽位，O(1) 增量更新、不 realloc；
//! - [`qwen2::DraftModel`]：Qwen2 / Qwen2.5 外部 KV 前向 + 环形窗口 +
//!   草稿路径临时 KV，可直接作为 `aoyuon_core::LogitsSource` 使用。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod qwen2;
pub mod ring_buffer;

pub use qwen2::{DraftModel, Qwen2Config};
pub use ring_buffer::RingBufferKVCache;
