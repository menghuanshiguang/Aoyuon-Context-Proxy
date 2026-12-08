# Aoyuon Context Proxy

OpenAI 兼容的**上下文压缩代理**。接在 kvmem / PolyStrata / llama.cpp 前面，降低长会话的 prefill，
同时保持前缀缓存可用。

```
App -> Aoyuon Context Proxy :8090 -> kvmem / llama.cpp :8081
```

## 两种模式

| 模式 | 做法 | 适用 |
|---|---|---|
| `anchored`（默认） | 把最旧的一段连续消息折成一条摘要消息，head system 与已折叠前缀字节不变 | 长会话、缓存敏感 |
| `stable` | 逐条消息独立压缩，保留头尾 | 单轮长上下文 |

两种模式都不会修改 `system`（`compress_system: false` 默认）。

## Anchored 模式

```
[system][m1][m2][m3][m4][m5][m6][m7]
                    ↑ 折叠边界
[system][summary(m1..m4)][m5][m6][m7]
```

四条不变量：

1. 开头的 system 消息字节不变；
2. 折叠边界单调前移，已折叠区间不再改写；
3. 同一段原文永远生成同一段摘要（账本存 SQLite）；
4. 仅在超过 `fold_trigger_tokens` 时折叠，每轮最多折一次。

原文保存在 `aoyuon_proxy.sqlite3`，可通过本地管理接口取回：

```bash
GET /aoyuon/status?session=<id>
GET /aoyuon/folds?session=<id>
GET /aoyuon/decompress?session=<id>&fold=<n>
GET /aoyuon/search?session=<id>&q=<text>
```

会话 ID 优先级：`X-Aoyuon-Session` 请求头 → `prompt_cache_key` → `user` 字段 →
system + 首条消息的 hash。

## 快速开始

```bash
cp aoyuon_proxy/config.example.json config.json
# 编辑 backend 为你的服务地址
python -m aoyuon_proxy.proxy --config config.json
```

Windows：

```bat
scripts\start-proxy.bat
```

## 配置

| 字段 | 默认 | 说明 |
|---|---|---|
| `compression_mode` | `anchored` | `anchored` 区间折叠；`stable` 逐条压缩 |
| `backend` | `http://127.0.0.1:8081` | 上游 OpenAI 兼容服务 |
| `fold_trigger_tokens` | `24000` | 超过才折叠 |
| `keep_recent_tokens` | `8000` | 最近窗口保留 token |
| `keep_recent_messages` | `4` | 最近窗口至少保留条数 |
| `fold_min_tokens` | `4000` | 单次折叠的最小块 |
| `fold_budget_ratio` | `0.5` | 摘要目标长度比例 |
| `store_path` | `aoyuon_proxy.sqlite3` | 折叠账本 |
| `stable_budget_ratio` | `0.7` | `stable` 模式保留比例 |
| `stable_tail_chars` | `1500` | `stable` 模式尾部保护 |
| `compress_system` | `false` | 是否压缩 system（不建议） |

## 实测

| 场景 | 直连 | 代理 | 变化 |
|---|---|---|---|
| 7,239 token 首轮 | 9.00s | 7.28s | **-19.1%** |
| 同一对话第二轮 | cached 7,248 | cached 5,515 | 缓存仍命中 |
| 真实流量（17 条） | — | 平均字符 -25.7% | 17/17 命中 |
| 0.5B anchored（10 题） | 9/10 | **10/10** | token -30.0%，耗时 -27.7% |

详见 [docs/EVAL.md](docs/EVAL.md)。

## 测试

```bash
python -m unittest discover -s tests -t . -v
```

## 注意

- 不修改 `max_tokens`，输出长度仍由客户端决定；
- 折叠摘要是有损的，原始消息只保存在本地账本；
- 与 kvmem 前缀缓存共存时不要让摘要内容每轮变化。
