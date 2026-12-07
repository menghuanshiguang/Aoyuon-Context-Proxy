#!/usr/bin/env python3
"""把固定 prompt 编码成 tokens.json（只用 tokenizers 包，不依赖 torch）。

用法:
  python scripts/tokenize_prompt.py --model-dir models/Qwen2.5-1.5B-Instruct \
      --prompt-file prompts/calib_prompt.txt --out tokens_calib.json
"""
import argparse
import json
import os
import sys

from tokenizers import Tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--prompt-file")
    ap.add_argument("--text")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if not args.prompt_file and args.text is None:
        sys.exit("need --prompt-file or --text")

    if args.prompt_file:
        text = open(args.prompt_file, encoding="utf-8").read()
    else:
        text = args.text

    tok = Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))
    enc = tok.encode(text)
    ids = list(enc.ids)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"tokens": ids}, f)

    # 与 transformers 的 AutoTokenizer 是否一致的提示（不强制，参考脚本会再核对）。
    print(json.dumps({
        "out": args.out,
        "n_tokens": len(ids),
        "chars": len(text),
        "first8": ids[:8],
        "last8": ids[-8:],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
