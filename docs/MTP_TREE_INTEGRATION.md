# B：MTP 树提案接入方案（kvmem / PolyStrata）

## 1. 现状（2026-12-08 实测/源码确认）

- kvmem 0.20.poly1 的 PolyStrata 后端使用**引擎内置 MTP**（Qwen4 `nextn_predict_layers=1`）。
- 参数：`--mtp-drafts 0..3`、`--draft-method {none,mtp,guess}`、`--draft-policy adaptive|fixed`；
  可选 `--draft-model`（GGUF，同模型）。
- 源码：`engine/src/core/mtp.cpp`、`engine/src/program/generate.cpp`、`engine/src/core/verify.cpp`。
- **MTP 是单链**：`mtp_draft(max_steps, drafts, ...)` 只生成一条链，verify 窗口也是链式；
  没有 tree/parent/mask 概念。

### 现有基线（Qwen4-35B-A3B，RTX 4060 8G）

| 配置 | tg | pp | 接受率 | mean len |
|---|---|---|---|---|
| 不开投机 | 36–37 | 277 | — | — |
| draft-mtp n-max 1 | 38.3–40.4 | 113 | — | — |
| draft-mtp n-max 2 | 38.7–41.5 | 111 | 0.61–0.67 | 2.2–2.3 |
| draft-mtp n-max 3 | 29.8–31.2 | 198 | — | — |

现有 MTP：+8–12% tg，pp 掉 60%。树 MTP 必须显著提高每次验证的接受数才值得。

## 2. 收益上界

```
speedup ≈ (a + 1) / (v + N × c)
```

MTP head 的 c 约 0.05–0.1；关键是 a/v。链式 depth2 现在 a≈2.2；
树 width 2–4、depth 2–3 理论上 a 可到 3–4，但 verify 要算 N 个节点。

## 3. 引擎改造点

1. `mtp.cpp::mtp_draft`：链式 → 按层 top-k 展开，输出 `tokens[] + parents[] + depth`；
2. `generate.cpp`：draft/verify 循环接收树；
3. `verify.cpp`：causal mask → ancestor-closure，节点绝对位置，只保留接受路径 KV；
4. `session.cpp` / KV 截断：按接受路径截断（与 core 语义一致）；
5. 参数：`--mtp-tree-width`、`--mtp-tree-depth`、`--mtp-tree-nodes`。

## 4. 复用本仓库

- `aoyuon-core::build_tree_mask` / `verify_greedy` / `CalibrationReport`；
- C ABI 草案：`aoyuon_propose_tree` / `aoyuon_verify_tree`。

## 5. 构建与验证

- 安装包是二进制 worker，不能直接打补丁；需从 PolyStrata 源码重建；
- PolyStrata `engine/CMakePresets.json` 有 `cuda-compile`（无需 GPU 的编译 preset）；
- 本机无 MSVC，改用 GitHub Actions + CUDA toolkit 编译；
- 运行验证仍在 PC（35B + 8G）。

## 6. 推进顺序

1. 云端编译基线 PolyStrata（workflow: `polystrata-compile.yml`）；
2. 在基线通过后提交树 MTP 补丁，继续云端编译；
3. PC 端运行树宽/深度矩阵，记录 a、verify 时间、tg/pp；
4. 若 a/N 不达标，回退链式 MTP。


## 7. C ABI（已实现）

`crates/aoyuon-ffi` + `include/aoyuon_shadow.h`：

```c
int aoyuon_tree_mask(const uint16_t *parents, uint32_t n, uint32_t past_len, float *out);
int aoyuon_verify_tree(const uint32_t *tokens, const uint16_t *parents, uint32_t n,
                       uint32_t root_token, const uint32_t *main_top1,
                       uint32_t *out_accepted_len, uint32_t *out_bonus, uint32_t *out_discarded);
```

引擎侧只需把树节点（tokens/parents）和主槽位逐节点 argmax 传进来，mask 与接受路径
由 Rust 侧计算；树宽/深度策略可以继续在 Rust 侧迭代，不必改 C++。
