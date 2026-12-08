"""小模型上的抽取式压缩评测（CPU / transformers）。

对比 full 与 compressed 两种上下文：答案正确率、prompt tokens、耗时。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from aoyuon_compress import compress

FILLER = ("在推理系统工程中，团队持续评估显存占用、预填充延迟与解码吞吐之间的平衡。"
          "缓存分层、块调度和前缀复用是常见的优化手段，但每一种都需要在真实硬件上验证。")

CASES = [
    ("默认的 draft 窗口大小是 512 个 token。", "默认 draft 窗口多大？", "512", False),
    ("MoE 缓存上限设置为 3584 MiB。", "MoE 缓存上限是多少？", "3584", False),
    ("缓存分层的块大小是 32 个 token。", "缓存块大小是多少？", "32", False),
    ("预填充吞吐目标是 277 token 每秒。", "预填充吞吐目标是多少？", "277", False),
    ("解码吞吐目标是 40 token 每秒。", "解码吞吐目标是多少？", "40", False),
    ("实验使用的采样温度是 0.7。", "采样温度是多少？", "0.7", False),
    ("这套系统在团队里的内部称呼是青鹭。", "你们管它叫什么名字？", "青鹭", True),
    ("失败后的重试次数被限制为七次。", "那个数字是多少？", "七", True),
    ("老陈负责该部分。", "谁在管那件事？", "陈", True),
    ("第一步激活的模块代号为青禾。", "最初打开的那玩意儿叫啥？", "青禾", True),
]


def build_doc(repeat: int = 60) -> str:
    parts = ["# 调优记录\n"]
    for i in range(repeat):
        parts.append(FILLER)
        if i < len(CASES):
            parts.append(CASES[i][0])
    parts.append("\n## 结束\n以上记录完成于测试环境。")
    return "".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--budget", type=float, default=0.5)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--out", default="out/compression_eval.json")
    ap.add_argument("--markdown", default="out/compression_eval.md")
    ap.add_argument("--expansion", action="store_true", help="enable heuristic query expansion")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()

    doc = build_doc()
    results = []
    for sent, q, expect, needle in CASES:
        ext = compress(q, doc, budget_ratio=args.budget, enable_expansion=args.expansion)
        for cond, ctx in (("full", doc), ("extract", ext.text)):
            prompt = f"{ctx}\n\n问题：{q}\n请只回答答案本身，不要解释。"
            msgs = [{"role": "user", "content": prompt}]
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = tok(text, return_tensors="pt", truncation=True, max_length=4096)
            n_tokens = inputs["input_ids"].shape[1]
            t0 = time.time()
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                     do_sample=False, temperature=None, top_p=None)
            ans = tok.decode(out[0][n_tokens:], skip_special_tokens=True).strip().replace("\n", " ")
            results.append({
                "q": q, "cond": cond, "needle": needle, "ok": expect in ans,
                "in_ctx": (sent in ext.kept) if cond == "extract" else True,
                "prompt_tokens": n_tokens, "wall_s": round(time.time() - t0, 2),
                "fallback": ext.fallback if cond == "extract" else False,
                "fallback_reason": ext.fallback_reason if cond == "extract" else "",
                "essential_ratio": round(ext.essential_ratio, 3) if cond == "extract" else 0.0,
                "ans": ans[:80],
            })

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = ["| 问题 | 类型 | full | extract | prompt tokens (full/ext) |", "|---|---|---|---|---|"]
    for i in range(0, len(results), 2):
        a, b = results[i], results[i + 1]
        lines.append(f"| {a['q']} | {'needle' if a['needle'] else 'normal'} | "
                     f"{'✅' if a['ok'] else '❌'} | {'✅' if b['ok'] else '❌'} | "
                     f"{a['prompt_tokens']}/{b['prompt_tokens']} |")
    for cond in ("full", "extract"):
        x = [r for r in results if r["cond"] == cond]
        lines.append(f"\n{cond}: ok {sum(r['ok'] for r in x)}/{len(x)}, "
                     f"avg tokens {sum(r['prompt_tokens'] for r in x) / len(x):.0f}, "
                     f"avg wall {sum(r['wall_s'] for r in x) / len(x):.2f}s, "
                     f"fallback {sum(1 for r in x if r['fallback'])}")
    md = "\n".join(lines)
    Path(args.markdown).write_text(md + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
