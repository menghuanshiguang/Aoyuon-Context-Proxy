# Aoyuon-Shadow-Decoder

双槽位投机解码的 **Draft 侧预测算法**（Rust + Candle），目标是在单卡 8GB 显存上配合
[kvmem](https://github.com/kvmem/kvmem) 加速 Qwen-35B-A3B 级别的 MoE 推理。

> 一期只做预测算法与环形 KV，不加载任何大模型权重；Main 槽位（全量验证）由
> kvmem + llama.cpp 承担，二期通过 C ABI 接入。

## 核心能力

- **环形 KV Cache**：固定窗口（默认 50 Token），新 Token 原地覆盖最旧槽位，O(1)、
  不 realloc、不重复 Prefill；
- **树状分支提案**：复用窗口末尾 Logits 做 Top-K，不追加 `[MASK]`；
- **Ancestor-closure Tree Mask**：兄弟分支互不可见（下三角只是单链特例）；
- **贪心树验证**：只接受根→叶前缀，非连续分支即使匹配也不接受；
- **熵调度**：低熵加宽加深，高熵熔断降级为单 Token。

## 快速开始

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
cargo test -p aoyuon-core     # 零依赖，秒级
cargo test -p aoyuon-candle   # Candle CPU 微型张量测试
cargo run -p aoyuon-core --example simulate   # 合成模型标定（无权重）
```

> 本地 iSH 环境提示：若 `target/` 位于 `/var/minis/workspace` 下，cargo 的 dep-info
> 解析会失败，可设置 `CARGO_TARGET_DIR=/tmp/aoyuon-target` 规避（普通桌面环境无此问题）。

## 仓库结构

```
crates/
├── aoyuon-core/     # 零依赖：RingIndex / Tree Mask / 候选树 / 贪心验证 / 熵调度
└── aoyuon-candle/   # Candle 张量后端：RingBufferKVCache
```

## 文档

- [ARCHITECTURE.md](ARCHITECTURE.md)：环形指针公式、Tree Mask 维度与构建、
  回滚与碎片防范、kvmem 集成契约。

## 状态

- [x] `aoyuon-core`：44 项测试通过（41 单测 + 3 端到端闭环）
- [x] `aoyuon-candle`：环形 KV + Qwen2 外部 KV 前向（13 项 CPU 微型张量测试，CI 验证）
- [x] CI：fmt + clippy + test（core 秒级 / candle CPU）
- [x] `expand_tree` + `CalibrationReport`（Phase 2a）
- [ ] Qwen2.5-1.5B 端到端（Phase 2b）：external-KV forward 已实现，等待 CI 编译验证
- [ ] kvmem C ABI 接入（Phase 3）
