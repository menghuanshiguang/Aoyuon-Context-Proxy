# Aoyuon Context Proxy

OpenAI 兼容的**抽取式上下文压缩代理**。接在 kvmem / PolyStrata / llama.cpp 前面，
压缩长历史消息以降低 prefill，同时保持前缀稳定、可被 KV 缓存复用。

```
App -> Aoyuon Context Proxy :8090 -> kvmem / llama.cpp :8081
```

## 特性

- **抽取式**：只删原句，不改写，不生成摘要；
- **稳定模式**：每条消息独立压缩，同样输入永远同样输出，不破坏前缀缓存；
- **保护规则**：system（默认不压）、最近一轮、代码块、表格、标题、数字句、尾部关键内容；
- **低置信回退**：匹配不到就原样转发，不影响请求；
- **零依赖**：只用 Python 标准库。

## 快速开始

```bash
cp aoyuon_proxy/config.example.json config.json
# 编辑 backend 为你的服务地址
python -m aoyuon_proxy.proxy --config config.json
```

客户端把 base_url 指向 `http://127.0.0.1:8090/v1`，API key 沿用后端即可。

Windows 一键启动：

```bat
scripts\start-proxy.bat
```

## 配置

| 字段 | 默认 | 说明 |
|---|---|---|
| `backend` | `http://127.0.0.1:8081` | 上游 OpenAI 兼容服务 |
| `compression_mode` | `stable` | `stable` 为缓存友好模式；`legacy` 为旧的按 query 选句 |
| `stable_budget_ratio` | `0.7` | 目标保留比例 |
| `stable_tail_chars` | `1500` | 尾部强制保留字符数 |
| `compress_system` | `false` | 是否压缩 system；开启可能删掉工具 schema |
| `compress_last_user` | `false` | 是否压缩当前 user 消息 |
| `protect_last_turns` | `1` | 最近 N 轮不压 |
| `min_chars` | `1500` | 小于此长度的消息不处理 |
| `stable_min_confidence` | `0.2` | 低于此置信度则回退 |

## 实测

| 场景 | 直连 | 代理 | 变化 |
|---|---|---|---|
| 7,239 token 首轮 | 9.00s | 7.28s | **-19.1%** |
| 同一对话第二轮 | cached 7,248 | cached 5,515 | 缓存仍命中 |
| 真实流量（17 条） | — | 平均字符 -25.7% | 17/17 命中 |

详见 [docs/EVAL.md](docs/EVAL.md)。

## 测试

```bash
python -m unittest discover -s tests -v
```

## 注意

- 不会修改 `max_tokens`，输出长度仍由客户端决定；
- 压缩 tool 输出可能丢失细节，敏感任务建议 `compress_system: false` 并缩小预算；
- 与 kvmem 的前缀缓存共存时，必须使用 `compression_mode: stable`。
