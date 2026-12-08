# Aoyuon-Shadow-Decoder

双槽位投机解码的 **Draft 侧预测算法**（Rust + Candle），目标是在单卡 8GB 显存上配合
[kvmem](https://github.com/kvmem/kvmem) 加速 Qwen-35B-A3B 级别的 MoE 推理。

> Main / Draft 共享同一份权重；Main 槽位（全量验证）由 kvmem + llama.cpp 承担，
> 本仓库负责 Draft 侧环形 KV、树提案、tree mask、接受率标定与调度。

## 核心能力

- **环形 KV Cache**：固定窗口，新 Token 原地覆盖最旧槽位，O(1)、不 realloc；
- **整树一次前向**：`forward_tree` 用 ancestor-closure mask 一次性计算整棵候选树，
  提案与验证都不再逐节点/逐路径重放；
- **树状分支提案**：复用窗口末尾 Logits 做 Top-K，不追加 `[MASK]`；
- **贪心树验证**：只接受根→叶前缀，非连续分支即使匹配也不接受；
- **熵调度**：低熵加宽加深，高熵熔断降级为单 Token；
- **全上下文 prime**：`prime_full` / `prime_select` 支持全上下文 prefill 后只保留
  窗口 KV（短窗口实验用）。

## 标定结果（Qwen2.5-1.5B，CPU Actions）

| 场景 | 配置 | 平均接受 | 产出/步 |
|---|---|---|---|
| 完整上下文（W=512，296 token） | k=2 d=2 | 2.00 | 3.00 |
| 完整上下文（W=512，296 token） | **k=2 d=3** | **3.00** | **4.00** |
| 短窗口（W=50） | k=2 d=2 | 0.68 | 1.68 |
| 完整上下文（W=2048，1729 token） | k=2 d=3 | 3.00 | 4.00 |
| 短窗口（W=256） | k=2 d=2 | 0.53 | 1.53 |

**结论**：上下文装得下（W ≥ prompt）时，depth=3 可以 100% 吃满、4 tokens/步；
短窗口一旦丢掉 prompt 前缀，接受率会崩（即使只缺 8 个 token）。完整数据、口径与
实验过程见 [calibration/RESULTS.md](calibration/RESULTS.md)。

## 快速开始

```bash
cargo test -p aoyuon-core     # 零依赖，秒级
cargo test -p aoyuon-candle   # Candle CPU 微型张量测试
cargo run -p aoyuon-core --example simulate   # 合成模型标定（无权重）
```

真实模型标定（需要 Qwen2.5-1.5B-Instruct 目录）：

```bash
cargo run --release -p aoyuon-candle --example calibrate -- \
  --model-dir models/Qwen2.5-1.5B-Instruct \
  --tokens calibration/tokens/tokens_verify_zh.json \
  --window 512 --main-window 1024 --top-k 2 --depth 3 --steps 60 \
  --device cpu --dtype f32 --out out/calib.csv
```

或直接在 GitHub Actions 手动触发 `Calibration` workflow（可调 window/steps/configs，
artifact 里带 CSV/JSON/汇总表）。

> 本地 iSH 环境提示：若 `target/` 位于 `/var/minis/workspace` 下，cargo 的 dep-info
> 解析会失败，可设置 `CARGO_TARGET_DIR=/tmp/aoyuon-target` 规避。

## 仓库结构

```
crates/
├── aoyuon-core/     # 零依赖：RingIndex / Tree Mask / 候选树 / 贪心验证 / 熵调度
└── aoyuon-candle/   # Candle 后端：RingBufferKVCache / Qwen2 外部 KV / DraftModel
    ├── src/qwen2.rs
    └── examples/{inspect,calibrate}.rs
calibration/         # 标定报告、prompt、token fixtures
scripts/             # tokenizer / HF 参考 Top-K / 对比脚本
```

## 文档

- [ARCHITECTURE.md](ARCHITECTURE.md)：环形指针公式、Tree Mask、回滚与碎片防范、kvmem 契约
- [calibration/RESULTS.md](calibration/RESULTS.md)：真实权重标定数据、修正记录与结论
- [OPTIMIZATION_PLAN.md](OPTIMIZATION_PLAN.md)：c 优先的优化路线
- [docs/MTP_TREE_INTEGRATION.md](docs/MTP_TREE_INTEGRATION.md)：kvmem MTP 树接入方案与 C ABI

## 状态

- [x] `aoyuon-core`：44 项测试（41 单测 + 3 端到端）
- [x] `aoyuon-candle`：15 项 CPU 微型张量测试（环形 + Qwen2 + tree forward 等价）
- [x] 真实权重数值对齐：Top-10 与 HF transformers 完全一致
- [x] 整树一次前向 + GitHub Actions CPU 标定 workflow
- [ ] kvmem C ABI 接入（Phase 3）

## 关键限制

同权重短窗口 Draft 在长上下文下不可用：Draft 只能 attend 到窗口内 Token，丢失的
前缀无法取回，接受率会从 100% 跌到 ~20%。长上下文需要 Draft 共享 Main 的完整 KV，
或改用更便宜的 learned draft（kvmem 的 MTP head / early-exit）。
