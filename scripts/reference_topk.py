#!/usr/bin/env python3
"""HF transformers 参考前向：取 logits[0, -1] 的 Top-10，并可选导出全量 logits。

用法:
  python scripts/reference_topk.py --model-dir models/Qwen2.5-1.5B-Instruct \
      --tokens tokens_calib.json --out ref_calib.json --dump-logits ref_calib.f32
"""
import argparse
import json
import os

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model(model_dir, dtype):
    kw = {}
    # transformers 5.x 用 dtype=，4.x 用 torch_dtype=
    try:
        return AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype, **kw)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=dtype, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump-logits")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--prompt-file", help="可选：同时核对 tokenizers 与 AutoTokenizer 编码是否一致")
    args = ap.parse_args()

    ids = json.load(open(args.tokens, encoding="utf-8"))["tokens"]
    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]

    tok_check = None
    if args.prompt_file:
        text = open(args.prompt_file, encoding="utf-8").read()
        at = AutoTokenizer.from_pretrained(args.model_dir)
        at_ids = at(text, add_special_tokens=True)["input_ids"]
        tok_check = {
            "auto_tokenizer_len": len(at_ids),
            "tokenizers_len": len(ids),
            "same": list(at_ids) == list(ids),
            "first_diff": next(
                (i for i, (a, b) in enumerate(zip(at_ids, ids)) if a != b), None
            ),
        }

    model = load_model(args.model_dir, dtype)
    model.eval()

    inp = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        out = model(inp)
    logits = out.logits[0, -1].float()

    top = torch.topk(logits, 10)
    payload = {
        "model_dir": args.model_dir,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "dtype": args.dtype,
        "n_tokens": len(ids),
        "vocab": int(logits.shape[0]),
        "top10": [
            {"id": int(i), "logit": float(v)}
            for v, i in zip(top.values, top.indices)
        ],
        "tokenizer_check": tok_check,
    }
    json.dump(payload, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    if args.dump_logits:
        logits.numpy().astype("<f4").tofile(args.dump_logits)
        payload["dump_logits"] = args.dump_logits

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
