# Agent 大文件生成：社区通用做法

## 结论

主流 agent 不靠提示词约束，而是**工具层禁止整文件重写**。

| 项目 | 机制 | 说明 |
|---|---|---|
| Aider | `diff` / `udiff` | 官方：`whole` 整文件重写“slow and costly”，默认用 SEARCH/REPLACE 或 unified diff |
| OpenAI Codex | `apply_patch` 工具 | 模型只产出 patch，工具应用 |
| Cline | `diff` 参数 + 多个 `SEARCH/REPLACE` 块 | 一次调用可含多块，工具负责匹配 |
| OpenHands | 文件编辑器命令 | create 后用 str_replace / insert 增量修改 |
| Cursor | 专用 apply 模型 | 主模型给意图，小模型做编辑 |

参考：

- https://aider.chat/docs/more/edit-formats.html
- https://github.com/openai/codex/tree/main/codex-rs/apply-patch
- https://github.com/cline/cline

## 对本地 agent 的启示

1. `write` 只用于骨架（< 120 行）；
2. 大文件用 `append_file` 分块追加；
3. 修改用 `apply_patch`（SEARCH/REPLACE），禁止整文件覆盖；
4. 工具侧对单次内容设上限，超出直接拒绝，而不是依赖模型自觉。

## 本次尝试记录

- `AGENTS.md` / skill 级提示词：模型仍一次性写满 16,384 token，未生效；
- 结论：需要改工具形态（自定义 `apply_patch` / `append_file`），属于 agent 本体改造，
  与 kvmem/代理无关。
