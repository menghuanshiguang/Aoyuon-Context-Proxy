# kvmem 缺口分析（2026-12-08）

基于 kvmem 0.20.poly1 文档、源码和 100 个 open issues。目的是回答：**哪些是 kvmem 已经做好的，
哪些是真空白**，避免重复造轮子。

## 1. 你的 6 个猜想 → kvmem 现状

| 猜想 | kvmem 现状 | 结论 |
|---|---|---|
| 1. KV INT8 量化 | 支持 f16/q8_0/q4_0/int8/int8k/fp8（capability）；但文档明确「additional KV formats ... outside this validation」 | **已实现，缺系统验证**（Qwen4 + MTP 组合） |
| 2. 滑窗 + 头部 sink | PolyStrata 启动参数有 `--sink` / `--recent`（`Sink`/`Recent`），KVMem 本身按 block 保留 | **已实现，缺 Qwen4 实测** |
| 3. H2O 注意力驱逐 | KVMem 用 QSA/graph recall + mean-K 打分，**block 级检索**；没有 token 级 attention-score 驱逐 | **真空白** |
| 4. Attention Sink 崩溃测试 | 可用 `--sink 0` vs `--sink 4` 直接做 | **可测，不用改代码** |
| 5. MTP + 量化/裁剪 | 文档只说 MTP/DFlash2 与 KV 格式的组合「outside this validation」；issues #89/#183/#377 暴露 MTP 与 layer split/tool-call/checkpoint 的冲突 | **真空白：组合稳定性** |
| 6. PagedAttention | KVMem 本身就是 **block-slot pool**（`--kvmem-block-tokens 32/64`），按 block 分配/回收 | **已有，重复造轮子** |

## 2. 文档承认的硬限制

### 2.1 `gen_reserve` 边界（architecture.md）

> If the last GPU block is full and there is no free slot left, `prepare_working_set`
> fails with `no free GPU slot for block N` ... One generation therefore cannot exceed
> `--kvmem-gen-reserve`.

官方 follow-up（**尚未实现**）：在 `gen_reserve` 内做环形：
1. pin 时记录 `gen_start_pos`；
2. `alloc_slot` 失败时，只驱逐最旧的**已完成**生成 block；
3. 绝不驱逐 in-progress block / selected / pinned block；
4. 每次 spill 一个 block（`--kvmem-block-tokens` 粒度）；
5. spilled KV 留在 host store，下一轮可被 retrieval 选中。

这是 kvmem 自己列出的、最有价值的未完成项。

### 2.2 OOM 直接 abort（issue #56）

请求超过 `budget + gen_reserve` 时，进程被 kill，而不是返回 400。
已有 guard patch，但未合并/未覆盖所有路径。

### 2.3 Capture staging 固定高水位（issue #55）

capture staging pair 按进程高水位固定分配（最高 **448 MB pinned + 448 MB VRAM**），
不随请求大小调整；在 8GB 卡上是实打实的浪费。

### 2.4 Prefill 成本随 GPU 窗口增长（issue #34）

prefill 每 token 成本与 `budget + gen_reserve` 成正比，超过某个深度后饱和；
长上下文 prefill 是 kvmem 的主要成本之一。

### 2.5 llama.cpp SSD tiering 不生效（issue #277）
`--kvmem-host-mib` 没有真正约束 retained history，SSD tier 从不 spill。

### 2.6 MTP 相关稳定性
- #89：双卡 layer split + draft-mtp，历史越过 `gen_reserve` 后**整机硬复位**；
- #183：xgrammar + MTP 长时间会话 tool-call 参数损坏；
- #377：NInfer Layerwise + MTP，生成结束时的重建 checkpoint 被跳过。

## 3. 推荐的项目切入点（按 ROI）

| 优先级 | 方向 | 为什么适合我们 | 预期 |
|---|---|---|---|
| P0 | **gen_reserve 内环形 spill** | 与我们的 KV slab/逻辑截断/回滚经验完全对口；官方 follow-up 未实现 | 解除 16K 生成长度上限，长输出不再崩 |
| P0 | **OOM 优雅 400** | 纯策略/守卫，风险低 | 服务不因单请求死亡 |
| P1 | **Capture staging 动态化** | 448MB 固定项，8GB 卡收益直接 | 释放数百 MB VRAM |
| P1 | **MTP + KV 量化/稀疏组合验证** | 你列的猜想 5，正好是官方未验证区 | 给出可用/不可用矩阵 |
| P2 | **H2O / attention-score 驱逐** | kvmem 只有 block 级 mean-K 检索，无 token 级 | 研究性强，需改 adapter |
| P2 | **Prefill 窗口自适应** | issue #34 的成本模型 | 长上下文 pp 改善 |
| — | 树 MTP / PagedAttention | 前者负收益，后者已有 | 不做 |

## 4. 结论

- 你的 6 个猜想里，**1/2/4/6 已有实现**，3/5 是真空白；
- 但比这些更值钱的是 kvmem 自己承认的 **gen_reserve 环形 spill** 和 **OOM 优雅处理**；
- 项目如果要从“0 收益”变成正收益，最现实的定位是：**给 kvmem 补它文档里列出的 follow-up**，
  而不是继续在 8GB 上做同权重投机解码。
