# Qwen2.5-1.5B 标定结果（2026-12-08，GitHub Actions CPU）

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
3. **同权重 verifier 是上限口径**：这轮 draft 与 verifier 同一份 1.5B 权重，接受率是
   同模型自洽的结果；若最终是 1.5B Draft 对 35B-A3B Main，接受率会下降，需实测。
4. **同权重 Draft 不省权重带宽**：真正的 wall-clock 收益要求 Draft 更便宜
   （独立小模型 / MTP head），否则两次前向读同一份大权重，抵消投机收益。

## 下一步

- 实现 batched tree expansion（按层一次前向）与 batched tree verification；
- 在 kvmem 上跑「1.5B Draft vs 35B-A3B Main」的跨模型接受率；
- 用 GPU（memory-bound decode）测真实 tokens/s，而不是 CPU f32 的 ms/step。
