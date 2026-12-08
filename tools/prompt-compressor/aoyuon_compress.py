"""抽取式输入压缩：保护关键内容 + BM25 选句 + 低置信回退。

设计目标：原文不改写、只删冗余；任何不确定的情况回退全量上下文。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Iterable

_CJK = r"\u4e00-\u9fff"
_TOKEN_RE = re.compile(rf"[{_CJK}]|[a-zA-Z0-9_.]+")
_SENT_RE = re.compile(r"(?<=[。！？!?；;])|\n+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_RE.split(text)]
    return [p for p in parts if p]


@dataclass
class CompressResult:
    text: str
    kept: list[str] = field(default_factory=list)
    dropped: int = 0
    original_chars: int = 0
    compressed_chars: int = 0
    confidence: float = 0.0
    fallback: bool = False

    @property
    def ratio(self) -> float:
        return self.compressed_chars / max(self.original_chars, 1)


def _code_block_mask(sentences: list[str]) -> list[bool]:
    mask, inside = [], False
    for s in sentences:
        if s.strip().startswith("```"):
            inside = not inside
            mask.append(True)
        else:
            mask.append(inside)
    return mask


def _is_structural(s: str) -> bool:
    t = s.strip()
    return t.startswith("#") or t.startswith("|") or t.startswith("```")


def _has_digit(s: str) -> bool:
    return any(ch.isdigit() for ch in s)


def _bm25_scores(sentences: list[str], query: str) -> list[float]:
    docs = [tokenize(s) for s in sentences]
    n = len(docs)
    if n == 0:
        return []
    avgdl = sum(len(d) for d in docs) / n
    df: dict[str, int] = {}
    for d in docs:
        for w in set(d):
            df[w] = df.get(w, 0) + 1
    idf = {w: math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) for w in df}
    q = set(tokenize(query))
    scores = []
    for d in docs:
        tf: dict[str, int] = {}
        for w in d:
            tf[w] = tf.get(w, 0) + 1
        dl = len(d)
        s = 0.0
        for w, c in tf.items():
            if w in q and w in idf:
                s += idf[w] * c * 2.5 / (c + 1.5 * (0.25 + 0.75 * dl / max(avgdl, 1e-9)))
        scores.append(s)
    return scores


def compress(
    query: str,
    context: str,
    budget_ratio: float = 0.5,
    protect_head: int = 2,
    protect_tail: int = 2,
    protect_numeric: bool = True,
    min_confidence: float = 0.05,
) -> CompressResult:
    """压缩上下文；不确定时返回原文（fallback=True）。"""
    original_chars = len(context)
    sentences = split_sentences(context)
    n = len(sentences)
    if n == 0:
        return CompressResult(context, [], 0, original_chars, original_chars, 0.0, True)

    scores = _bm25_scores(sentences, query)
    max_score = max(scores) if scores else 0.0
    if max_score < min_confidence:
        return CompressResult(context, sentences, 0, original_chars, original_chars, max_score, True)

    code_mask = _code_block_mask(sentences)
    essential = set(range(min(protect_head, n))) | set(range(max(0, n - protect_tail), n))
    numeric = set()
    for i, s in enumerate(sentences):
        if code_mask[i] or _is_structural(s):
            essential.add(i)
        elif protect_numeric and _has_digit(s):
            numeric.add(i)

    budget = max(int(original_chars * budget_ratio), 1)
    keep = set(essential)
    used = sum(len(sentences[i]) for i in keep)
    order = sorted(range(n), key=lambda i: scores[i], reverse=True)
    # 数字句优先于普通句，但同样受预算约束
    for i in order:
        if i in numeric and i not in keep and used + len(sentences[i]) <= budget:
            keep.add(i)
            used += len(sentences[i])
    for i in order:
        if i in keep:
            continue
        if used + len(sentences[i]) > budget:
            continue
        keep.add(i)
        used += len(sentences[i])

    kept = [sentences[i] for i in sorted(keep)]
    out = "\n".join(kept)
    return CompressResult(
        text=out,
        kept=kept,
        dropped=n - len(kept),
        original_chars=original_chars,
        compressed_chars=len(out),
        confidence=max_score,
        fallback=False,
    )
