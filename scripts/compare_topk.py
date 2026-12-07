#!/usr/bin/env python3
"""比对 Candle 侧 inspect.json 与 transformers 侧 ref.json 的 Top-K，可选逐元素比对全量 logits。

用法:
  python scripts/compare_topk.py --candle out/inspect_calib.json --ref out/ref_calib.json \
      --candle-logits out/inspect_calib.f32 --ref-logits out/ref_calib.f32
"""
import argparse
import json
import struct
import sys


def read_f32(path):
    with open(path, "rb") as f:
        raw = f.read()
    n = len(raw) // 4
    return struct.unpack(f"<{n}f", raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candle", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--candle-logits")
    ap.add_argument("--ref-logits")
    ap.add_argument("--min-overlap", type=int, default=8)
    args = ap.parse_args()

    c = json.load(open(args.candle, encoding="utf-8"))
    r = json.load(open(args.ref, encoding="utf-8"))
    ctop = [t["id"] for t in c["top10"]]
    rtop = [t["id"] for t in r["top10"]]

    overlap = len(set(ctop) & set(rtop))
    verdict = {
        "candle_dtype": c.get("dtype"),
        "candle_device": c.get("device"),
        "ref_dtype": r.get("dtype"),
        "transformers": r.get("transformers"),
        "n_tokens": c.get("n_tokens"),
        "top1_candle": ctop[0],
        "top1_ref": rtop[0],
        "top1_match": ctop[0] == rtop[0],
        "top10_overlap": overlap,
        "top10_pass": overlap >= args.min_overlap,
        "candle_top10": [(t["id"], round(t["logit"], 4)) for t in c["top10"]],
        "ref_top10": [(t["id"], round(t["logit"], 4)) for t in r["top10"]],
    }

    if args.candle_logits and args.ref_logits:
        a = read_f32(args.candle_logits)
        b = read_f32(args.ref_logits)
        if len(a) != len(b):
            verdict["logits_len_mismatch"] = [len(a), len(b)]
        else:
            diffs = [abs(x - y) for x, y in zip(a, b)]
            mx = max(diffs)
            mean = sum(diffs) / len(diffs)
            idx = diffs.index(mx)
            verdict["logits"] = {
                "n": len(a),
                "max_abs_diff": mx,
                "mean_abs_diff": mean,
                "argmax_candle": max(range(len(a)), key=lambda i: a[i]),
                "argmax_ref": max(range(len(b)), key=lambda i: b[i]),
                "worst_index": idx,
                "a_b": [a[idx], b[idx]],
            }

    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    ok = verdict["top1_match"] and verdict["top10_pass"]
    if not ok:
        print("\nFAIL: 数值校验未通过（Top-1 不一致或 Top-10 交集 < 阈值），不要继续标定", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
