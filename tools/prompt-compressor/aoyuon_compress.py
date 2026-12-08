"""抽取式输入压缩：保护关键内容 + BM25 选句 + 低置信/超预算回退。

原则：原文不改写、只删；任何不确定情况回退全量上下文。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

_CJK = r"\u4e00-\u9fff"
_CJK_RE = re.compile(rf"[{_CJK}]+")
_LATIN_RE = re.compile(r"[a-zA-Z0-9_.]+")
_TOKEN_RE = re.compile(rf"[{_CJK}]+|[a-zA-Z0-9_.]+")
# 中英标点都切；英文句末后需有空白，避免切开 3.14 / v1.2
_SENT_RE = re.compile(r"(?<=[。！？!?；;])|(?<=[.!?])\s+|\n+")

_INSTRUCTION_PREFIXES = (
    "请", "必须", "不要", "禁止", "输出", "格式", "返回", "要求", "注意", "只回答",
)
_STRONG_NUM_RE = re.compile(
    r"\d+(\.\d+)?\s*%|\d{4}[-/年]|v\d+(\.\d+)*|"
    r"\d+(\.\d+)?\s*(MiB|GiB|MB|GB|KB|token|t/s|ms|s|次|个|层|块|条)",
    re.IGNORECASE,
)
_CODE_FENCE = "```"


def tokenize(text: str) -> list[str]:
    """中文单字 + bigram，英文/数字按词；避免单字假阳性。"""
    out: list[str] = []
    for m in _TOKEN_RE.finditer(text.lower()):
        seg = m.group()
        if _CJK_RE.fullmatch(seg):
            out.extend(seg)
            out.extend(seg[i:i + 2] for i in range(len(seg) - 1))
        else:
            out.append(seg)
    return out


def estimate_tokens(text: str) -> int:
    """粗略 token 估算：中文 1 字≈1 token，英文按 4 字符≈1 token。"""
    cjk = len(_CJK_RE.findall(text))
    latin_chars = sum(len(m.group()) for m in _LATIN_RE.finditer(text))
    return cjk + max(0, math.ceil(latin_chars / 4))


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
    original_tokens: int = 0
    compressed_tokens: int = 0
    confidence: float = 0.0
    fallback: bool = False
    fallback_reason: str = ""
    protected_chars: int = 0

    @property
    def ratio(self) -> float:
        return self.compressed_tokens / max(self.original_tokens, 1)


def _code_mask(sentences: list[str]) -> tuple[list[bool], bool]:
    """标记代码块内句子；支持多行 ``` 围栏，返回是否未闭合。"""
    mask: list[bool] = []
    inside = False
    for s in sentences:
        t = s.strip()
        if inside:
            mask.append(True)
            if _CODE_FENCE in t:
                inside = False
        elif t.startswith(_CODE_FENCE):
            mask.append(True)
            rest = t[len(_CODE_FENCE):]
            if _CODE_FENCE not in rest:
                inside = True
        else:
            mask.append(False)
    return mask, inside


def _is_structural(s: str) -> bool:
    t = s.strip()
    return t.startswith("#") or t.startswith("|") or t.startswith(_CODE_FENCE)


def _is_instruction(s: str) -> bool:
    t = s.strip()
    return t.startswith(_INSTRUCTION_PREFIXES) or "JSON" in t or "json" in t


def _strong_numeric(s: str) -> bool:
    return bool(_STRONG_NUM_RE.search(s))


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


def _fallback(context: str, reason: str, score: float = 0.0) -> CompressResult:
    chars = len(context or "")
    tokens = estimate_tokens(context or "")
    return CompressResult(
        text=context or "",
        kept=[],
        dropped=0,
        original_chars=chars,
        compressed_chars=chars,
        original_tokens=tokens,
        compressed_tokens=tokens,
        confidence=score,
        fallback=True,
        fallback_reason=reason,
    )


def compress(
    query: str,
    context: str | None,
    budget_ratio: float = 0.5,
    protect_head: int = 2,
    protect_tail: int = 2,
    min_confidence: float = 0.5,
) -> CompressResult:
    """压缩上下文；不确定时返回原文（fallback=True）。"""
    if not context or not context.strip():
        return _fallback(context or "", "empty_context")
    if not query or not query.strip():
        return _fallback(context, "empty_query")

    sentences = split_sentences(context)
    n = len(sentences)
    if n == 0:
        return _fallback(context, "no_sentences")

    scores = _bm25_scores(sentences, query)
    max_score = max(scores) if scores else 0.0
    mean_score = sum(scores) / len(scores) if scores else 0.0
    confidence = max_score / (max_score + mean_score + 1e-9)
    if confidence < min_confidence:
        return _fallback(context, "low_confidence", confidence)

    code_mask, unclosed = _code_mask(sentences)
    if unclosed:
        return _fallback(context, "unclosed_code_block", confidence)

    essential: set[int] = set(range(min(protect_head, n))) | set(range(max(0, n - protect_tail), n))
    for i, s in enumerate(sentences):
        if code_mask[i] or _is_structural(s) or _is_instruction(s):
            essential.add(i)

    original_tokens = estimate_tokens(context)
    budget = max(int(original_tokens * budget_ratio), 1)
    keep = set(essential)
    used = sum(estimate_tokens(sentences[i]) for i in keep)
    protected_chars = sum(len(sentences[i]) for i in keep)
    if used > budget:
        return _fallback(context, "essential_over_budget", confidence)

    order = sorted(range(n), key=lambda i: scores[i], reverse=True)
    # 强数字（金额/日期/版本/数量约束）优先，但仍受预算约束
    for i in order:
        if i in keep:
            continue
        if _strong_numeric(sentences[i]) and used + estimate_tokens(sentences[i]) <= budget:
            keep.add(i)
            used += estimate_tokens(sentences[i])
            protected_chars += len(sentences[i])
    # 其余按分数；相邻句有小幅加成，缓解跳句造成的连贯性下降
    def adj_score(i: int) -> float:
        prev = scores[i - 1] if i > 0 else 0.0
        nxt = scores[i + 1] if i + 1 < n else 0.0
        return scores[i] + 0.15 * max(prev, nxt)

    for i in sorted(range(n), key=adj_score, reverse=True):
        if i in keep:
            continue
        cost = estimate_tokens(sentences[i])
        if used + cost > budget:
            continue
        keep.add(i)
        used += cost

    kept = [sentences[i] for i in sorted(keep)]
    out = "\n".join(kept)
    return CompressResult(
        text=out,
        kept=kept,
        dropped=n - len(kept),
        original_chars=len(context),
        compressed_chars=len(out),
        original_tokens=original_tokens,
        compressed_tokens=estimate_tokens(out),
        confidence=confidence,
        fallback=False,
        fallback_reason="",
        protected_chars=protected_chars,
    )
