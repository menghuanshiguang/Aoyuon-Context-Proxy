# 夜间自动跑报告（2026-12-08）

## TL;DR

1. **发现并修复一个会让结果虚高的 bug**：`DraftModel::logits_for` 的路径前向只用了
   Scratch KV，没拼接环形窗口，候选节点两侧都在“无上下文”状态下比较。旧标定数据作废。
2. **修复后结论**：上下文装得下（W ≥ prompt）时方案成立，depth=3 稳定 **4.00 tokens/步**；
   短窗口（W < prompt）接受率崩，即使只缺 8 个 token 也只有 0.50 平均接受。
3. **短窗口救不回来**：`prime_full`（全上下文 prefill 后保留最后 W KV）和 head+tail
   选点都试过，接受率仍 ≤0.50——查询时看不到的上下文无法取回。
4. **工程产出**：整树一次前向（`forward_tree`）、`propose_tree` / `verify_tree`、
   CPU 标定 workflow、完整数据与复现脚本；CI 全绿。

## 最终数据（Qwen2.5-1.5B，Main/Draft 同权重）

### 完整上下文（可用）

| prompt | W | k | depth | 平均接受 | 产出/步 |
|---|---|---|---|---|---|
| 296 | 512 | 2 | 2 | 2.00 | 3.00 |
| 296 | 512 | 2 | 3 | **3.00** | **4.00** |
| 1729 | 2048 | 2 | 3 | **3.00** | **4.00** |

296/512 为 Actions 60 步（60/60 满深度）；1729/2048 为 PC 20 步（20/20 满深度）。

### 短窗口（不可用）

| prompt | W | 平均接受 | 产出/步 |
|---|---|---|---|
| 296 | 50 | 0.43–0.68 | 1.43–1.68 |
| 296 | 128 | 0.55 | 1.55 |
| 296 | 256 | 0.50–0.53 | 1.50–1.53 |
| 296 | 50（prime_full） | 0.30 | 1.30 |
| 296 | 192（prime_full） | 0.27 | 1.27 |
| 296 | 256（prime_full） | 0.50 | 1.50 |
| 296 | 32:256 head+tail | 0.50 | 1.50 |
| 381（代码） | 50 | 0.17 | 1.17 |

## 为什么

同权重短窗口 Draft 本质上是把同一个模型放到“缺失上下文”的分布外状态。投机解码要求
Draft 分布接近 Main；截断前缀会直接破坏这一点。`prime_full` 只修正了窗口内 KV 的表示，
但查询时仍然只能 attend 到 W 个位置，丢失的上下文无法取回。

## 建议

1. **短上下文（prompt ≤ W）**：用 W=512、k=2、depth=3，4.00 tokens/步；
2. **长上下文**：关闭短窗 Draft。两条可行路线：
   - Draft 共享 Main 的完整 KV（不增加显存，但 Draft 计算不比 Main 便宜，需在
     35B-A3B 上实测批量验证摊销）；
   - 接 kvmem 的 MTP head（真正更便宜），本仓库的树提案 / tree mask / 标定 / 调度复用；
3. **调度门控**：增加“上下文覆盖”判断，已生成长度 > W 时自动熔断分支预测。

## 工程改动

- `OverlayKv`：路径前向 = ring + scratch；
- `Qwen2Model::forward_tree`：整树一次前向（ancestor-closure mask + 每节点绝对位置 RoPE）；
- `DraftModel::propose_tree` / `verify_tree`：提案与验证各一次前向；
- `prime_full` / `prime_select` / `--draft-tokens`：短窗口实验工具；
- `.github/workflows/calibration.yml`：窗口/步数/配置可调，artifact 带 CSV/JSON；
- 数值对齐：Top-10 与 HF transformers 完全一致（10/10）。

## 链接

- 仓库：https://github.com/menghuanshiguang/Aoyuon-Shadow-Decoder
- 标定细节：[calibration/RESULTS.md](calibration/RESULTS.md)
- Actions artifacts：run 47869451600（W50）/ 47869477392（W128）/
  47869515013（W256）/ 47880838145（W512）
