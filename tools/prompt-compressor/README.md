# 抽取式输入压缩（原型）

目标：在不改写原文的前提下缩短输入，降低 prefill；不确定时回退全量上下文。

## 能力

- 句子切分（中英混合）
- 保护规则：开头/结尾各 2 句、标题、表格、代码块、含数字的句子
- BM25 选句，预算可调（默认 50%）
- 低置信回退：最高 BM25 分低于阈值时返回原文

## 用法

```python
from aoyuon_compress import compress
r = compress("默认 draft 窗口多大？", long_context, budget_ratio=0.5)
print(r.text, r.ratio, r.fallback)
```

## 已测结果（Qwen4-35B-A3B，RTX 4060 8G，合成 5.7k token 文档）

| 指标 | 全量 | 抽取 35% |
|---|---|---|
| 答案正确 | 11/11 | 11/11 |
| prompt tokens | 6768 | 2483 (-63%) |
| 平均耗时 | 13.9s | 6.5s (-53%) |

零词面重叠 needle 测试：4 个里 3 个被正确选入；漏 1 个（代词式提问）。
结论：正常提问可靠；零重叠代词/同义提问需要查询改写或向量召回。

## 测试

```bash
python3 -m unittest -v test_aoyuon_compress.py
```

## 下一步

- `proxy.py`：OpenAI 兼容代理，压缩 messages 后转发，记录 token 节省与回退率
- 查询改写 / embedding 召回，补零重叠漏检
- 在真实请求上做 A/B：TTFT、prefill tokens、答案一致性

## OpenAI 兼容代理（kvmem / PolyStrata）

```bash
cp config.example.json config.json   # backend 默认 http://127.0.0.1:18200
python proxy.py --config config.json
# 客户端 base_url 改成 http://127.0.0.1:8090/v1
```

策略：

- 只处理 `/v1/chat/completions`；
- `system` 消息不动；最近 `protect_last_turns` 轮不动；
- 只有长度 ≥ `min_chars` 的旧消息才压缩；
- 压缩失败/低置信 → 原样转发；
- 指标写入 `proxy_metrics.jsonl`：原字符、压缩后字符、回退次数、压缩消息数。

测试：

```bash
python3 -m unittest -v test_aoyuon_compress.py test_proxy.py
```

## 已知边界

- **不支持嵌套代码围栏**：`_CODE_BLOCK_RE` 非贪婪，代码块里再写 ``` 会提前闭合；
- **纯符号句**（`---`、`***`）估算 token 为 0，预算控制会略微失真；
- `dropped` 是“切分后的句子数”，一个多行代码块算 1 句，与原文行数不对应；
- `essential_over_budget` 时返回全量上下文，并在 `essential_chars` / `kept_chars` 里记录保护层大小；
- `min_absolute_score=None` 时按 `0.01*log(n+1)` 自适应，避免短 query 被固定阈值误判。

## 查询扩展（轻量）

针对代词式/口语式提问（“谁在管那件事”“你们管它叫什么名字”），在 BM25 前做同义扩展：

- 管 → 负责
- 叫/名字 → 称呼/代号/名称
- 数字/多少 → 次数/数量/上限
- 打开/启用 → 启用/激活
- 最初/开头 → 起初/第一步

只增不减，不会丢掉原查询词；扩展表是启发式的，真实场景建议再加 embedding 召回。


## 评测默认值

- `enable_expansion=False`（安全默认）；
- 开启时仅短疑问句 + 排除词闸门；
- 1.5B 上开启后 7/10 → 8/10，token 再降约 5 个百分点（见 `docs/COMPRESSION_EVAL.md`）。


## 当前消息压缩（agent 大 prompt）

- `compress_last_user: true`：当前 user 消息 ≥ `current_min_chars` 时，
  保留头部 `current_head_chars`、尾部 `current_tail_chars`，只压缩中间上下文；
- 实测 8.9k 字符单消息：char -37.9%，prompt tokens 5318 → 3385（-36.3%），
  耗时 9.37s → 6.03s，答案不变；
- 尾部保留问题/指令，头部保留系统式说明，降低误删风险；
- 若 agent prompt 结构特殊，可先关掉此项对比。

- `current_min_confidence`（默认 0.3）：当前消息压缩的置信度阈值，低于则整条保留。


## 强制压缩（先求命中）

`force_compress: true`：BM25/去重都没命中时，对**最大的那条消息**保留头部
`force_head_chars` + 尾部 `force_tail_chars`，丢掉中间。

- 实测 40k 字符 system prompt：24,043 → 4,539 prompt tokens（-81%），答案仍为 42；
- 代价：中间的工具定义/上下文会被删，**可能破坏工具调用**；
- 只建议在“先验证能不能压下来”的阶段开启；质量验证后应改成只压 user 消息或保留更多头部。
