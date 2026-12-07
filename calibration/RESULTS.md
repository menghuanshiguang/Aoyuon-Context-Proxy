# Qwen2.5-1.5B 标定结果（2026-12-08，GitHub Actions CPU）

> ⚠️ **数据作废（2026-12-08 00:40）**：发现 `logits_for` 的路径前向没有拼接环形窗口，
> 下表中的候选节点两侧都在“无上下文”状态下比较，接受率虚高。修复为 `OverlayKv`
> （ring + scratch）后必须重跑；本文件待新数据替换。

- 环境：ubuntu-latest（4 vCPU / 16 GB），f32，无 GPU
- 模型：Qwen2.5-1.5B-Instruct，prompt 296 tokens
- 配置：draft window 50，verifier main_window 1024，60 步 / 组
- run：47861193529（artifact `calibration-47861193529`）

| 配置 | 接受率* | 平均接受 | 产出/步 | CPU ms/步 | draft% | verify% | ingest% |
|---|---|---|---|---|---|---|---|
| k=2 d=2 | 0.222 | 1.33 | 2.33 | 2570 | 24.1 | 22.3 | 53.5 |
| k=2 d=3 | 0.211 | 2.95 | **3.95** | 7029 | 42.4 | 24.1 | 33.4 |
| k=4 d=2 | 0.092 | 1.83 | 2.83 | 3704 | 33.2 | 21.4 | 45.4 |

\* 接受率 = 接受节点 / 提出节点（树越大分母越大），步级看下面的分布更直观。

## 逐步分布（60 步）

| 配置 | accepted=0 | accepted=满深度 | 非 fused 平均产出 |
|---|---|---|---|
| k=2 d=2 | 20 | 40（d=2） | 2.43 |
| k=2 d=3 | 1 | 59（d=3） | 4.00 |
| k=4 d=2 | 5 | 55（d=2） | 2.96 |

## 结论

1. **深度比宽度更值**：k2d3 在 59/60 步吃满 3 个 Draft Token；k4d2 树有 20 个节点，
   只把零接受步从 20 降到 5，平均产出反而低于 k2d3。
2. **CPU 计时不能代表加速**：draft 的树展开是逐节点前向，k2d3 的 draft 时间占 42%；
   真实引擎需要 batched tree expansion / batched tree verification。
3. **口径说明**：按设计，Main / Draft 始终共享同一份权重；1.5B 只是第一阶段的验证模型，
   两个槽位都用它；35B-A3B 是最终模型，同样是两槽共享。因此这里的「同权重长窗口 verifier
   + 短窗口 draft」正是目标形态的缩小版，接受率口径有效。
4. **同权重下 draft 不会显著更便宜**：窗口变短主要省注意力，MLP 仍占大头。真实 wall-clock
   收益只能来自「主槽位一次前向批量验证多个候选」的摊销与双流重叠，必须在 35B-A3B +
   kvmem 上实测，不能用 1.5B 的外推。

## 下一步

- 实现并验证 batched tree expansion（按层一次前向）与 batched tree verification；
- 在 35B-A3B（两槽同权重）上测真实 tokens/s 与主验证摊销，而不是 CPU f32 的 ms/step；
- 评估双流重叠对延迟的实际贡献。
