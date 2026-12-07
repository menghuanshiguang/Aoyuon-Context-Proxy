# 优化方案（2026-12-08）

## 0. 目标与判据

目标：Qwen-35B-A3B、单卡 8GB、端到端 **≥1.5×**（相对顺序解码）。

投机解码的近似收益：

```
speedup ≈ (accepted + 1) / (1 + k × c)
k = 每步提案 token 数（depth）
c = Draft 单 token 成本 / Main 单 token 成本
```

当前数据：完整上下文时 accepted=3（depth3），但 **c≈1（同权重同层数）**，
所以 speedup≈1.0；短窗口时 accepted 掉到 0.3–0.9，更是负收益。

**结论：优化主战场是 c，不是窗口。** 本方案按 c 的下降幅度排序。

## 1. 工作流总览

| 编号 | 工作流 | 目标 | 预期 c | 预期收益 | 优先级 |
|---|---|---|---|---|---|
| A | 层子集 / Early-exit Draft（同权重） | 少算层数 + 轻量头 | 0.35–0.5 | 1.5–1.8× | **P0** |
| B | kvmem MTP head 接入 | 现成便宜 Draft | 0.05–0.1 | 2–3× | **P0** |
| C | 上下文覆盖门控 + 自适应调度 | 消除负收益 | — | 保底 | **P0** |
| D | KV 选择/压缩（SnapKV/H2O） | 短窗接受率 | ≈1 | 仅接受率，无加速 | P1 备选 |
| E | 量化 Draft（int8/int4） | 带宽下降 | 0.3–0.5 | 1.4–1.8× | P1 |
| F | 工程测量（GPU/35B） | 真实 tokens/s | — | 验收 | P0 |

## 2. P0-A：层子集 / Early-exit Draft

### A1. 不训练层跳过实验（1–2 天）

代码：

- `Qwen2Model::forward_one_subset(token, abs_pos, kv, layers: &[usize])`：
  只执行指定层（其余层跳过），最后 norm + lm_head；
- `DraftModel::with_layer_subset(layers)`；
- `calibrate --draft-stride 2` / `--draft-layers "0-13"`；
- 报告新增 `draft_ms_per_token`、`main_ms_per_token`、`c`。

实验矩阵（1.5B，W=512 完整上下文，depth=3）：

| 配置 | 层数 | 预期 c | Go 条件 |
|---|---|---|---|
| 全层（基线） | 28 | 1.0 | accepted 3.0 |
| 前 20 层 | 20 | 0.71 | accepted ≥2.5 |
| 前 14 层 | 14 | 0.50 | accepted ≥2.0 |
| 前 10 层 | 10 | 0.36 | accepted ≥1.5 |
| 隔层（14 层） | 14 | 0.50 | accepted ≥2.0 |

Go/No-Go：找到 **accepted ≥2.5 且 c ≤0.6** 的配置 → 进入 A2；
否则直接转 B（MTP）。

### A2. 蒸馏适配头（3–5 天）

如果 A1 的原始 lm_head 在浅层 hidden 上接受率不够：

- 数据：在目标语料（代码/中文/混合）上采集 `(h_L, logits_full)`，1–5 万 token；
- 头结构：`h_L → Linear(hidden, hidden) → GELU → lm_head(frozen)`，
  或低秩 `A(hidden×r) + B(r×hidden)` 残差（r=64–256）；
- 训练：PyTorch + 4060（8GB），KL 蒸馏到全模型分布；
- 导出 safetensors，Candle 加载；
- 目标：accepted ≥2.5，c ≤0.6。

## 3. P0-B：MTP head 接入 kvmem

kvmem 已有 `llama_memory_kvmem_mtp`（follower slot pool）。本仓库负责：

- 树提案（`propose_tree`）→ 输出 `tokens + parents + depth`；
- Tree mask（ancestor-closure）与 kvmem 的 MTP follower 对齐；
- 接受率标定与调度策略。

接口草案：

```c
int aoyuon_propose_tree(void *h, const float *last_logits, AoyuonTree *out);
int aoyuon_verify_tree(void *h, const AoyuonTree *tree, const uint32_t *main_top1,
                       AoyuonAccept *out);
```

验收：35B-A3B 上 MTP 提案 + 一次批量验证，端到端 ≥2×。

## 4. P0-C：上下文覆盖门控 + 自适应调度

规则（core 里实现，可测试）：

```
coverage = min(1, W / (prompt_len + generated_len))
if coverage < 0.95 → 强制 Fused（不提案）
else 按 entropy 选 Normal/Aggressive
连续 N 步接受率 < 阈值 → 降 depth 或熔断
```

代码：

- `coverage_gate(prompt_len, generated, window) -> bool`；
- `Scheduler::decide(entropy, coverage, acceptance_ema)`；
- 单测覆盖边界（W=prompt、W<prompt、生成溢出）。

收益：保证长上下文不再出现“越投机越慢”。

## 5. P1-D：KV 选择/压缩（备选）

如果必须保留同权重短窗，可试 SnapKV/H2O 式选点：

- 全上下文 prefill 时累计每个 token 的注意力质量；
- 保留 top-S 重要 token + 最近 T token（原始位置 RoPE）；
- 复用已实现的 `prime_select(prompt, indices)`。

Go 条件：W=96/128 时 accepted ≥2.0。即使达标，c≈1 仍无加速，
只能作为 A/B 的辅助，不作为主线。

## 6. P1-E：量化 Draft

- 同权重、同层数，权重 int8/int4，c 随带宽下降；
- 先做 KV q8（显存），再做权重 q8；
- 验收：接受率下降 <10%，c ≤0.5。

## 7. P0-F：测量与验收

- 4060 上测 1.5B：`draft_ms_per_token / main_ms_per_token = c`；
- kvmem 35B-A3B：tokens/s（decode），对比无投机基线；
- 记录：prompt 长度、W、depth、top_k、accepted、c、speedup；
- 验收线：端到端 ≥1.5×，且长上下文（>W）不劣化。

## 8. 里程碑

| 时间 | 交付 |
|---|---|
| D1–D2 | A1 层跳过实验 + c 指标；C 门控实现与单测 |
| D3–D5 | A2 适配头训练（若 A1 达标）；否则 B 接口对接 |
| 第 2 周 | B 的 kvmem 联调；35B 端到端第一版 |
| 第 3 周 | 调参与验收报告（≥1.5×） |

## 9. 风险与回退

- A1 接受率崩 → A2 蒸馏；仍不行 → 直接 B；
- 35B 8GB OOM → 用 kvmem 的 6GB/8GB preset，先测 tokens/s 趋势；
- 训练数据不足 → 先用代码/中文混合 1 万 token 做原型；
- 任何阶段不接受“负收益”配置：门控必须先生效。

## 10. 第一步（现在就能开始）

1. 实现 `forward_one_subset` + `--draft-stride`，跑 A1 矩阵；
2. 同时实现 `coverage_gate` 与自适应深度的单测；
3. 用 4060 测 c，决定是否进入 A2 或直接转 B。


---

## 进展记录（2026-12-08）

### A1 层子集（不训练）→ No-Go

Qwen2.5-1.5B，W=512 完整上下文，depth=3，30 步：

| Draft 层 | 平均接受 | 产出/步 | draft_ms | c_est |
|---|---|---|---|---|
| 28（基线） | **3.00** | **4.00** | 21810 | 0.33 |
| 20 | 0.23 | 1.23 | 17122 | 0.26 |
| 14 | 0.13 | 1.13 | 13048 | 0.20 |
| 10 | 0.10 | 1.10 | 10321 | 0.16 |
| stride 2（14 层） | 0.00 | 1.00 | 13232 | 0.20 |

结论：**不做训练的层子集不可用**，接受率从 3.0 跌到 ≤0.23。层子集代码保留
（`--draft-layers` / `--draft-stride`），但默认关闭；要进入 A2 蒸馏适配头。

### C 覆盖门控 → 有效

W=50、296 token prompt、`--coverage-gate`：30 步全部 `nodes=0`，每步只输出 1 token，
不再产生无效提案。保留为默认策略。

### 当前默认建议

- prompt ≤ W：W=512、k=2、depth=3（完整上下文，4 tokens/步）；
- prompt > W 或已生成长度超出窗口：覆盖门控强制 Fused；
- 层子集 / early-exit 等待 A2 适配头，不直接启用。
