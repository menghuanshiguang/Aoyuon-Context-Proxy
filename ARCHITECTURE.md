# Aoyuon-Shadow-Decoder — 架构设计文档

> 版本：v0.2 · 2026-12-07 · 状态：Draft 侧算法核心已实现，31 项单测通过
>
> 本文件是唯一规范源；代码与本文档冲突时，以本文档为准，并同步修订。

---

## 0. 定位与仓库边界

Aoyuon-Shadow-Decoder 是**独立仓库**，专注投机解码的 **Draft 侧预测算法**：

- 维护固定窗口的环形 KV（默认 50 Token），O(1) 增量更新；
- 复用窗口末尾 Logits 做 Top-K 多分支树提案，不追加 `[MASK]`、不重复 Prefill；
- 熵值调度决定分支宽度与深度；
- 只处理「候选树 + 掩码 + 接受路径」，不加载完整模型权重。

**Main 槽位**（全量上下文、并行树验证、非连续回滚）由 **kvmem + llama.cpp** 承担。
kvmem 已实现 MTP follower 池（与 target 同一 slot pool 的 draft 缓存），二期通过
C ABI 把本仓库的候选树接入其树验证路径；一期两者完全解耦。

**为什么独立仓库先行**：预测算法需要高频迭代（Top-K、深度、熵阈值、树剪枝），
零依赖的 `aoyuon-core` 能在秒级 CI 中验证；接受率稳定后再合入 kvmem，避免早期在
C++/CUDA 工程里反复改动。

---

## 1. 架构总览

| 维度 | Main 槽位（kvmem，二期接入） | Draft 槽位（本仓库） |
|---|---|---|
| 角色 | 裁判 / 最终输出 | 影子预测器 |
| 上下文 | 全量（数万 Token） | 固定窗口 W（默认 50） |
| KV 存储 | llama.cpp block-slot pool（budget + gen_reserve） | 环形 `[W, H_kv, D]` 连续张量 |
| 更新 | 树并行前向 + block 表重排 | 新 Token 覆盖最旧槽位，O(1) |
| 权重 | 常驻 / offload（kvmem 决定） | 与 Main 共享同一份，不额外加载 |
| 产出 | 接受/拒绝、最终 Token | 候选树、Top-K logits |
| 回滚 | block 表逻辑截断，slab 复用 | 环形无需回滚，覆盖即失效 |

### 数据流

```mermaid
sequenceDiagram
    participant D as Draft Slot (aoyuon)
    participant S as Entropy Scheduler (aoyuon-core)
    participant M as Main Slot (kvmem + llama.cpp)

    M->>S: 已接受前缀的末尾 logits
    S->>S: softmax_entropy → Mode/Budget
    alt 低熵 (H ≤ 1.0)
        S->>D: Aggressive: top_k=4, depth=8
    else 常规 (1.0 < H < 3.0)
        S->>D: Normal: top_k≤2, depth=4
    else 高熵 (H ≥ 3.0)
        S-->>S: Fused：本步不提案
    end
    D->>D: 环形窗口末尾 logits → Top-K → 候选树
    D->>M: 候选树（tokens + parent + prob）
    M->>M: ancestor-closure Tree Mask，单次前向并行验证
    M->>M: 贪心逐节点比对，接受根→叶前缀
    M-->>D: 接受 Token 序列
    D->>D: 新 Token 仅算 KV，覆盖最旧槽位（O(1)）
```

---

## 2. 环形 KV 指针偏移

### 2.1 状态

```
RingIndex { window: W, write_ptr: p ∈ [0, W), filled: f ∈ [0, W] }
```

### 2.2 映射公式

- 写入：`slot = write_ptr`；`write_ptr = (write_ptr + 1) mod W`；`filled = min(filled+1, W)`
- 最旧位置：`f == W ? write_ptr : 0`
- 逻辑步 `t`（0 = 最旧）→ 物理槽：`(oldest + t) mod W`，`t ≥ f` 时无定义
- 最新位置：`(write_ptr + W - 1) mod W`

### 2.3 零拷贝窗口视图

回卷时逻辑窗口在物理缓冲上分两段：`(oldest..W, 0..end-W)`，用两次 `narrow` 暴露，
**不 `cat`、不 `clone`、不 realloc**。

### 2.4 RoPE 位置

环形覆盖后物理槽位不再对应绝对位置，因此每个槽位单独记录 `abs_pos[slot]`；
RoPE 一律用绝对位置计算，**禁止用 `write_ptr` 推导**。

### 2.5 同步不变量

> **I1**：Draft 环形窗口内的 Token 序列 == Main 已接受 Token 流的最后 `min(filled, W)` 个。
> 每次接受后校验；debug 下 `debug_assert!`。

Draft 不追加 `[MASK]`：候选分支直接复用窗口末尾的 logits，避免额外一次前向。

---

## 3. Tree Attention Mask

### 3.1 为什么不是下三角

下三角对应 **单链（chain）**。树的兄弟分支必须互相不可见，否则候选概率被污染。
正确形式是 **ancestor-closure**：

```
M[i][j] = 0   当且仅当 j == i 或 j 是 i 的祖先
M[i][j] = -inf 其余（含兄弟、表兄弟）
前 past_len 列全部为 0（历史前缀对每个候选可见）
```

若树退化为链，则 `j ≤ i`，恰好等于下三角——下三角只是特例。

### 3.2 张量维度

```
mask: [n, past_len + n] 行主序（additive: 0 / -inf），广播为 [1, 1, n, past_len + n]
```

`n ≤ max_tree_nodes`（默认 32），mask 最多 32×64 个 f32 ≈ 8 KB，代价可忽略。

### 3.3 构建算法

```
for i in 0..n:
    前 past_len 列置 0
    cur = i
    loop:
        mask[i][past_len + cur] = 0
        cur = parent[cur]   // parent == usize::MAX 时结束
```

复杂度 `O(n · depth)`；`parent[i] < i` 的拓扑序保证无环。实现见
`crates/aoyuon-core/src/tree_mask.rs`，测试覆盖兄弟隔离与「链 == 下三角」。

---

## 4. 贪心树验证与非连续接受

主槽位对树中每个节点做一次 argmax（`main_top1[i]`），按下面规则接受：

```
current = 虚拟根；expected = 主槽位在已提交前缀末尾的 argmax
loop:
    在 current 的子节点中找 token == expected
    找到 → 接受该节点；expected = main_top1[node]；current = node
    找不到 → 停止
输出：accepted_tokens（根→叶）+ bonus_token = expected
```

性质：

1. **只接受一条根→叶前缀**；兄弟分支即使"碰巧匹配"也不接受（非连续接受）。
2. `discarded_nodes = n - accepted_len`，作为 KV 逻辑截断的依据。
3. 无需概率重归一化（一期贪心 Top-1），验证成本 = 一次主前向 + O(n) 比对。

### 4.4 提案管线与接受率标定

`expand_tree(root_logits, budget, cfg, source)` 按 BFS 展开候选树：`LogitsSource`
只回答「给定根到节点的 Token 路径，该位置的 logits」，因此树展开逻辑可以用假实现
完整测试，Candle 后端只需实现该 trait。预算同时受 `DraftBudget` 与 `EngineConfig`
双重钳制，节点数上限默认 32。

`CalibrationReport` 聚合逐步 `AcceptPlan`，输出接受率、平均接受长度、每步产出与
相对顺序生成的加速比，用于 Phase 2 的 Top-K / 深度 / 熵阈值校准。

### 4.5 Candle 模型接入（Phase 2b）

`aoyuon-candle::DraftModel` 实现 `LogitsSource`：

- 已确认 Token 逐 Token 前向，K/V 写入环形缓存（读取窗口先于覆盖写入）；
- 候选路径的 K/V 写入固定 `max_depth` 的 Scratch KV，每次提案前 reset；
- Qwen2 前向：逐 Token、绝对位置 RoPE、GQA（KV 头复制到 Q 头数）、无 Mask
  （窗口内全部可见）。

注意：环形窗口满时，最旧槽位仍参与当前 Token 的注意力（读取先于覆盖），
因此单次注意力最多可见 `W + 1` 个位置。

---

## 5. 回滚与显存碎片

### 5.1 为什么不是「按指针精确 free」

CUDA 的 `cudaFree` 只能整块释放，无法按 Token 粒度归还；按节点 malloc/free 反而
制造碎片。正确做法是 **预分配 slab + 逻辑长度截断**：

```
Main KV slab: [max_seq_len, H_kv, D]  一次性分配
len: usize                            当前有效长度
rollback(m): len -= m                 O(1)，不改内容、不 dealloc
```

废弃分支的数据留在 slab 内，下一次写入自然覆盖；无 memcpy、无空洞、无碎片。

### 5.2 Draft 侧

固定窗口 `W`，覆盖写，容量恒定；内存占用与上下文长度无关（默认 50 Token × 层数 ×
head × dtype，约数 MB），与 kvmem 的 `gen_reserve` **完全隔离**，不借用其 slot。

---
## 6. 动态熵调度

`softmax_entropy(logits)` 数值稳定（减最大值、f64 累加），忽略非有限值；无有限 logits
时返回 `+inf`（宁可熔断）。

| 条件 | 模式 | top_k | max_depth | max_nodes |
|---|---|---|---|---|
| `H ≥ 3.0`（或非有限） | `Fused` | 0 | 0 | 0 |
| `1.0 < H < 3.0` | `Normal` | ≤ 2 | 4 | 16 |
| `H ≤ 1.0` | `Aggressive` | 4 | 8 | 32 |

数值来自 `EngineConfig` 默认值，可按模型校准。实现见
`crates/aoyuon-core/src/scheduler.rs`。

---

## 7. 仓库结构

```
Aoyuon-Shadow-Decoder/
├── Cargo.toml                     # workspace（resolver 2）
├── ARCHITECTURE.md
├── README.md
├── .github/workflows/ci.yml
└── crates/
    ├── aoyuon-core/               # 零依赖：指针数学 / 树 / 验证 / 调度
    │   ├── src/lib.rs
    │   ├── src/ring.rs
    │   ├── src/tree_mask.rs
    │   ├── src/candidate_tree.rs
    │   ├── src/draft.rs            # LogitsSource + 预算受限树展开
    │   ├── src/calibration.rs      # 接受率标定
    │   ├── src/sampling.rs
    │   ├── src/verify.rs
    │   ├── src/scheduler.rs
    │   ├── src/types.rs
    │   └── src/error.rs
    └── aoyuon-candle/             # Candle 张量后端（CI 编译，CPU 微型张量测试）
        ├── src/ring_buffer.rs
        └── src/qwen2.rs           # Qwen2 外部 KV 前向 + DraftModel
```

依赖原则：`aoyuon-core` **零依赖**（不引入 thiserror/proc-macro/tensor），保证
CI 秒级、可静态链入 kvmem 的 C ABI；Candle 只在 `aoyuon-candle` 中出现。

---

## 8. 测试策略

- 全部单测使用纯 CPU、**不加载任何模型权重**；
- `aoyuon-core`：指针回卷（含 10k 步 xorshift 与 VecDeque 参考模型逐步比对）、
  兄弟隔离、链==下三角、Top-K 平局、贪心接受路径、熵与预算单调性；
- `aoyuon-candle`：`Tensor::zeros` 微型张量验证覆盖写、回卷分段、层/形状错误；
- `tests/draft_loop.rs`：合成模型端到端闭环（环形窗口 → 树展开 → 贪心验证 → 标定），
  校验接受率、每步产出与「接受 Token 必在主槽位真实链上」；
- CI 两个 job：`core`（fmt + clippy + test，秒级）与 `candle`（build + clippy + test）。

---

## 9. kvmem 集成契约（二期）

### 9.1 C ABI 草案

```c
typedef struct {
    const int32_t *tokens;   // 候选 Token（拓扑序）
    const uint16_t *parents; // 父节点下标，0xFFFF = 直接挂根
    const float   *probs;    // Draft 概率（日志用）
    uint32_t n_nodes;
    uint32_t max_depth;
} AoyuonTree;

int  aoyuon_create(const AoyuonConfig *cfg, void **out);
int  aoyuon_ingest(void *h, const int32_t *new_tokens, uint32_t n);
int  aoyuon_propose(void *h, const float *last_logits, uint32_t vocab,
                    AoyuonTree *out);
int  aoyuon_feedback(void *h, const int32_t *accepted, uint32_t n);
void aoyuon_destroy(void *h);
```

`aoyuon-core` 零依赖，可直接静态编译进 kvmem 侧 adapter（或编译为 `.so` 动态加载）。

### 9.2 边界

- **谁分配 KV**：Draft 的环形 KV 由 Aoyuon 自管（Candle 后端），不占 kvmem 的
  `budget` / `gen_reserve`；Main 的 KV 完全由 kvmem 管。
- **谁做 Mask**：候选树 → `build_tree_mask` 由本仓库给出祖先闭包 mask；kvmem 的
  MTP follower 从单链升级为树时直接消费该 mask（或等价布局）。
- **谁持有权重**：权重只在 Main 侧；Draft 以「同模型共享」方式工作，二期在
  kvmem 内部直接读同一份权重，不二次加载。

---

## 10. 决策记录（ADR）

| # | 决策 | 理由 |
|---|---|---|
| 1 | 一期验证模型 Qwen2.5-1.5B | CI 可跑、结构同源，验证环形/树/mask 足够 |
| 2 | Draft/Main 同模型共享权重 | 显存最省，接受率靠短窗一致 |
| 3 | 采样：贪心 Top-1 | 无需 rejection sampling，验证逻辑减半 |
| 4 | KV 精度 FP16/BF16，结构预留 FP8 | 一期求稳，dtype 泛型不锁死 |
| 5 | 逻辑双流先跑通 | tokio 通道 + 逻辑双流；真 CUDA Stream 二期 |
| 6 | Offload 不做，接口预留 | 权重 offload/边际收益属 kvmem 职责 |
| 7 | 回滚 = slab + 逻辑 len 截断 | CUDA 不能按 Token free，避免碎片 |
| 8 | Tree Mask = ancestor-closure | 下三角只适用于单链 |
| 9 | 独立仓库先行，C ABI 后接 | 预测算法迭代快，避免早期 C++ 返工 |

---

## 11. 路线图

- **Phase 1（当前）**：core 算法 + candle 环形 KV + CI。✅
- **Phase 2a（当前）**：`LogitsSource` 树展开 + `CalibrationReport` 标定框架 + 合成模型端到端闭环。✅
- **Phase 2b（当前）**：Qwen2 / Qwen2.5 外部 KV 前向（`DraftModel`）已落地：
  逐 Token 前向、绝对位置 RoPE、GQA、草稿 Scratch KV。等待 CI 编译验证后，
  用真实 logits 校准 Top-K / 深度 / 熵阈值并输出接受率报告。
- **Phase 3**：C ABI 接入 kvmem，把 MTP follower 的单链升级为树验证；8GB 卡上
  对比「单链 MTP vs 多分支树」的接受率与吞吐。
