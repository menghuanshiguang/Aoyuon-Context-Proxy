# 代理真机测试（kvmem / PolyStrata）

环境：RTX 4060 Laptop 8G，kvmem PolyStrata `kvmem-polystrata-qwen4`，
262144 ctx，MTP 开启，服务端口 8081，代理端口 8090。

## 请求

- 4 条消息：system + 旧 user（561 字符背景 + 目标事实）+ assistant + 最后 user 问题；
- 代理只压缩旧 user 消息，system 与最近一轮不动；
- `budget_ratio=0.5`、`min_chars=300`、`protect_last_turns=1`、扩展关闭。

## 结果

| 指标 | 直连 kvmem | 走代理 | 变化 |
|---|---|---|---|
| 答案 | `42` | `42` | 一致 |
| prompt tokens | 370 | **205** | **-44.6%** |
| 旧消息字符 | 561 | 275 | **-51.0%** |
| 墙钟 | 3.1s | 2.7s | -13% |
| fallback | — | 0 | 未触发 |
| 压缩消息数 | — | 1 / 4 | 符合预期 |

MTP 同时在生效：两次请求 draft 接受分别为 11/12、4/5。

## 说明

- 这次上下文较短（370 tokens），所以墙钟只降 13%；长上下文时 prefill 占比更高，
  收益会更接近 token 压缩率。
- 首轮测试发现：通过 devctl 发请求时，agent 会在 kvmem 重负载期间被杀；
  改为在 PC 本地用 `Start-Process` 独立启动代理和客户端后，测试正常完成。
- 测试结束后只关闭代理进程，kvmem 保持运行。

## 复现

```bat
cd /d D:\dsh\1\proxy
powershell -ExecutionPolicy Bypass -File start_detached.ps1
python proxy_client_once.py
```
