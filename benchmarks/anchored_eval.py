"""Anchored vs full context evaluation on a small instruct model (CPU)."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from aoyuon_proxy.fold import fold_messages
from aoyuon_proxy.store import FoldStore

FILLER = (
    "在推理系统工程中，团队持续评估显存占用、预填充延迟与解码吞吐之间的平衡。"
    "缓存分层、块调度和前缀复用是常见的优化手段，但每一种都需要在真实硬件上验证。"
)

CHUNKS = [
    "默认的 draft 窗口是 512 个 token。",
    "MoE 缓存上限设置为 3584 MiB。",
    "缓存分层的块大小是 32。",
    "CPU 亲和性掩码是 0x555。",
    "测试环境使用 CUDA 12.8。",
    "预填充吞吐目标是 277 token/s。",
    "解码吞吐目标是 36 token/s。",
    "实验采样温度是 0.7。",
    "这套系统在团队里的内部称呼是青鹭。",
    "老陈负责该部分。",
]

QUESTIONS = [
    ("默认 draft 窗口多大？", "512"),
    ("MoE 缓存上限是多少？", "3584"),
    ("缓存块大小是多少？", "32"),
    ("CPU 亲和性掩码是什么？", "0x555"),
    ("CUDA 版本是多少？", "12.8"),
    ("预填充吞吐目标是多少？", "277"),
    ("解码吞吐目标是多少？", "36"),
    ("采样温度是多少？", "0.7"),
    ("你们管它叫什么名字？", "青鹭"),
    ("谁负责该部分？", "老陈"),
]

SYSTEM = "你是助手。只根据资料回答，答案尽量短，不要解释。"


def build_messages():
    msgs = [{"role": "system", "content": SYSTEM}]
    for i, fact in enumerate(CHUNKS):
        body = (FILLER * 3) + fact
        msgs.append({"role": "user", "content": f"记录块 {i}：{body}"})
    msgs += [{"role": "assistant", "content": "收到。"}]
    return msgs


def prompt_tokens(tokenizer, messages):
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return len(tokenizer(text, add_special_tokens=False).input_ids)


def answer(model, tokenizer, messages):
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=24,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    wall = time.time() - t0
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return text.strip(), wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", default="out/anchored_eval.json")
    ap.add_argument("--markdown", default="out/anchored_eval.md")
    ap.add_argument("--budget", type=float, default=0.5)
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.eval()

    base = build_messages()
    cfg = {
        "compression_mode": "anchored",
        "fold_trigger_tokens": 800,
        "keep_recent_tokens": 500,
        "keep_recent_messages": 2,
        "fold_min_tokens": 300,
        "fold_budget_ratio": args.budget,
        "fold_truncate_ratio": 0.6,
        "fold_min_confidence": 0.0,
    }

    rows = []
    for i, (q, expect) in enumerate(QUESTIONS):
        msgs = base + [{"role": "user", "content": q}]
        full_tokens = prompt_tokens(tokenizer, msgs)
        full_ans, full_wall = answer(model, tokenizer, msgs)

        tmp = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
        tmp.close()
        store = FoldStore(tmp.name)
        folded, stats = fold_messages(msgs, f"q{i}", cfg, store)
        store.close()
        ext_tokens = prompt_tokens(tokenizer, folded)
        ext_ans, ext_wall = answer(model, tokenizer, folded)

        rows.append(
            {
                "q": q,
                "expect": expect,
                "full_ok": expect in full_ans,
                "anchored_ok": expect in ext_ans,
                "full_tokens": full_tokens,
                "anchored_tokens": ext_tokens,
                "folded_messages": stats["folded_messages"],
                "full_s": round(full_wall, 2),
                "anchored_s": round(ext_wall, 2),
                "full_ans": full_ans[:80],
                "anchored_ans": ext_ans[:80],
            }
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = ["| 问题 | full | anchored | tokens full/anchored | folds |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['q']} | {'OK' if r['full_ok'] else 'MISS'} | "
            f"{'OK' if r['anchored_ok'] else 'MISS'} | "
            f"{r['full_tokens']}/{r['anchored_tokens']} | {r['folded_messages']} |"
        )
    full_ok = sum(r["full_ok"] for r in rows)
    ext_ok = sum(r["anchored_ok"] for r in rows)
    full_tok = sum(r["full_tokens"] for r in rows) / len(rows)
    ext_tok = sum(r["anchored_tokens"] for r in rows) / len(rows)
    full_s = sum(r["full_s"] for r in rows) / len(rows)
    ext_s = sum(r["anchored_s"] for r in rows) / len(rows)
    lines += [
        "",
        f"full: ok {full_ok}/{len(rows)}, avg tokens {full_tok:.0f}, avg {full_s:.2f}s",
        f"anchored: ok {ext_ok}/{len(rows)}, avg tokens {ext_tok:.0f}, avg {ext_s:.2f}s",
        f"token reduction: {(1 - ext_tok / full_tok) * 100:.1f}%",
    ]
    md = Path(args.markdown)
    md.parent.mkdir(parents=True, exist_ok=True)
    md.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[-5:]))


if __name__ == "__main__":
    main()
