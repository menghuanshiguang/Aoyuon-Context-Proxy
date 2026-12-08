# 抽取式压缩评测（Actions CPU，最终版）

数据集：合成中文长文 ~3.2k prompt tokens，10 题（6 正常 + 4 零重叠 needle）。
指标：答案子串命中、真实 tokenizer 的 prompt tokens、墙钟。

## 结果

| 模型 | 扩展 | full 正确 | extract 正确 | full tokens | extract tokens | 压缩率 | full 耗时 | extract 耗时 | 提速 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | off | 8/10 | 8/10 | 3253 | 1833 | -43.6% | 17.23s | 9.51s | -44.8% |
| Qwen2.5-0.5B | on | 8/10 | 8/10 | 3253 | 1683 | -48.3% | 17.21s | 8.50s | -50.6% |
| Qwen2.5-1.5B | off | 8/10 | 7/10 | 3253 | 1833 | -43.6% | 69.39s | 38.29s | -44.8% |
| Qwen2.5-1.5B | on | 8/10 | 8/10 | 3253 | 1683 | -48.3% | 61.29s | 31.09s | -49.3% |

## 结论

1. **默认关闭查询扩展**：`enable_expansion=False`。中文子串匹配容易把
   “不管/管理/多少钱”误扩成“负责/上限”，语义污染风险大于收益。
2. 开启扩展时加了闸门：仅短疑问句（≤30 字、含谁/什么/多少/怎么/叫啥）
   且不含排除词时才扩展。开启后 1.5B 修回了“谁在管那件事”的漏检，
   正确率 7/10 → 8/10，token 再降 5 个百分点。
3. **压缩率收敛在 44–48%，提速 45–50%**，两个模型一致。
4. 剩余失败是问题本身歧义（“那个数字是多少”），full 组也错，不是压缩引入。
5. 这些是合成数据 + 小模型；绝对正确率不代表 35B，只验证管线与口径。

## 口径说明

- `estimate_tokens`：中文按字数、英文按 4 字符≈1 token；
- 代码块按**还原后的原文**计入预算与 `essential_chars`；
- BM25 的 `n_eff` 排除代码块占位符，`abs_floor` 用同一 `n_eff`；
- `essential_over_budget` 会回退全量，并保留 `essential_chars/kept_chars` 诊断；
- 年份强保护收窄到 `(19|20)\d{2}`，避免 `1234-` 误判。

## 复现

```bash
gh workflow run compression-eval.yml \
  -f model=Qwen/Qwen2.5-1.5B-Instruct -f budget=0.5 -f expansion=true
```
