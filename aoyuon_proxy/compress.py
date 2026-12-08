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
    "请用", "请以", "请按", "请输出", "请返回",
    "必须", "不要", "禁止", "输出", "格式", "返回", "要求", "注意", "只回答",
)
_JSON_INSTRUCTION_RE = re.compile(
    r"(输出|格式|返回|请|必须|不要).{0,12}(?<![a-zA-Z])json(?![a-zA-Z])", re.IGNORECASE
)
_STRONG_NUM_RE = re.compile(
    r"\d+(\.\d+)?\s*%"
    r"|(?:19|20)\d{2}[-/年]"
    r"|v\d+(\.\d+)*"
    r"|\d+(\.\d+)?\s*(?:MiB|GiB|MB|GB|KB|token|t/s|ms|s)\b"
    r"|\d+(\.\d+)?\s*(?:次|个|层|块|条|元|美元|人民币)",
    re.IGNORECASE,
)
_SYNONYMS = {
    "管": ("负责",),
    "负责": ("管",),
    "叫": ("称呼", "代号", "名称"),
    "名字": ("称呼", "代号", "名称"),
    "数字": ("次数", "数量", "上限"),
    "多少": ("次数", "数量", "上限"),
    "打开": ("启用", "激活"),
    "启用": ("打开", "激活"),
    "最初": ("起初", "第一步"),
    "开头": ("起初", "第一步"),
}

_CODE_FENCE = "```"
_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_CODE_TOKEN_RE = re.compile(r"^\x00CODE(\d+)\x00$")


def _restore(s: str, blocks: list[str]) -> str:
    m = _CODE_TOKEN_RE.match(s.strip())
    return blocks[int(m.group(1))] if m else s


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
    cjk = sum(len(m) for m in _CJK_RE.findall(text))
    latin_chars = sum(len(m.group()) for m in _LATIN_RE.finditer(text))
    return cjk + max(0, math.ceil(latin_chars / 4))


_QUESTION_RE = re.compile(r"谁|什么|哪|多少|怎么|为什么|吗|呢|叫啥")
_EXPAND_EXCLUDE_RE = re.compile(
    r"不管|尽管|管理|管道|保管|多少钱|多少人|多少种|打不开|数字签名|数字化"
)


def should_expand(query: str) -> bool:
    """只在短疑问句上扩展，避开 不管/管理/多少钱 这类子串误触发。"""
    q = query.strip()
    return len(q) <= 30 and bool(_QUESTION_RE.search(q)) and not _EXPAND_EXCLUDE_RE.search(q)


def expand_query(query: str) -> str:
    """轻量同义扩展：把代词式/口语式提问补成可检索的词。"""
    if not should_expand(query):
        return query
    extra: list[str] = []
    seen: set[str] = set()
    for key, vals in _SYNONYMS.items():
        if key in query:
            for v in vals:
                if v not in query and v not in seen:
                    seen.add(v)
                    extra.append(v)
    return query + (" " + " ".join(extra) if extra else "")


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
    essential_chars: int = 0
    kept_chars: int = 0

    @property
    def ratio(self) -> float:
        return self.compressed_tokens / max(self.original_tokens, 1)

    @property
    def essential_ratio(self) -> float:
        return self.essential_chars / max(self.original_chars, 1)


def _mask_code_blocks(text: str) -> tuple[str, list[str], bool]:
    """把围栏代码块替换成占位符，返回 (masked, blocks, unclosed)。"""
    blocks: list[str] = []

    def repl(m: re.Match) -> str:
        blocks.append(m.group(0))
        return f"\n\x00CODE{len(blocks) - 1}\x00\n"

    masked = _CODE_BLOCK_RE.sub(repl, text)
    unclosed = masked.count(_CODE_FENCE) % 2 == 1
    return masked, blocks, unclosed


def _is_structural(s: str) -> bool:
    t = s.strip()
    return t.startswith("#") or t.startswith("|")


def _is_instruction(s: str) -> bool:
    t = s.strip()
    if t.startswith(_INSTRUCTION_PREFIXES):
        return True
    return len(t) <= 50 and bool(_JSON_INSTRUCTION_RE.search(t))


def _strong_numeric(s: str) -> bool:
    return bool(_STRONG_NUM_RE.search(s))


def _bm25_scores(sentences: list[str], query: str) -> tuple[list[float], int]:
    """返回 (每句分数, 有效文档数)。代码块占位符不计入 n/avgdl。"""
    docs = [tokenize(s) if not _CODE_TOKEN_RE.match(s.strip()) else [] for s in sentences]
    valid = [d for d in docs if d]
    n_eff = len(valid) or 1
    if not valid:
        return [0.0 for _ in docs], 0
    avgdl = sum(len(d) for d in valid) / n_eff
    df: dict[str, int] = {}
    for d in valid:
        for w in set(d):
            df[w] = df.get(w, 0) + 1
    idf = {w: math.log(1 + (n_eff - df[w] + 0.5) / (df[w] + 0.5)) for w in df}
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
    return scores, len(valid)


def _fallback(
    context: str,
    reason: str,
    score: float = 0.0,
    essential_chars: int = 0,
    kept_chars: int = 0,
) -> CompressResult:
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
        essential_chars=essential_chars,
        kept_chars=kept_chars,
    )


def compress(
    query: str,
    context: str | None,
    budget_ratio: float = 0.5,
    protect_head: int = 2,
    protect_tail: int = 2,
    min_confidence: float = 0.5,
    min_absolute_score: float | None = None,
    enable_expansion: bool = False,
) -> CompressResult:
    """压缩上下文；不确定时返回原文（fallback=True）。"""
    if not context or not context.strip():
        return _fallback(context or "", "empty_context")
    if not query or not query.strip():
        return _fallback(context, "empty_query")

    masked, blocks, unclosed = _mask_code_blocks(context)
    if unclosed:
        return _fallback(context, "unclosed_code_block")

    sentences = split_sentences(masked)
    n = len(sentences)
    if n == 0:
        return _fallback(context, "no_sentences")

    q = expand_query(query) if enable_expansion else query
    scores, n_eff = _bm25_scores(sentences, q)
    max_score = max(scores) if scores else 0.0
    mean_score = sum(scores) / len(scores) if scores else 0.0
    confidence = max_score / (max_score + mean_score + 1e-9)
    abs_floor = 0.01 * math.log(n_eff + 1) if min_absolute_score is None else min_absolute_score
    if max_score < abs_floor or confidence < min_confidence:
        return _fallback(context, "low_confidence", confidence)

    essential: set[int] = set(range(min(protect_head, n))) | set(range(max(0, n - protect_tail), n))
    for i, s in enumerate(sentences):
        if _CODE_TOKEN_RE.match(s.strip()):
            essential.add(i)
        elif _is_structural(s) or _is_instruction(s):
            essential.add(i)

    original_tokens = estimate_tokens(context)
    budget = max(int(original_tokens * budget_ratio), 1)
    keep = set(essential)
    used = sum(estimate_tokens(_restore(sentences[i], blocks)) for i in keep)
    essential_chars = sum(len(_restore(sentences[i], blocks)) for i in keep)
    if used > budget:
        return _fallback(
            context, "essential_over_budget", confidence,
            essential_chars=essential_chars, kept_chars=essential_chars,
        )

    order = sorted(range(n), key=lambda i: scores[i], reverse=True)
    for i in order:
        if i in keep:
            continue
        cost = estimate_tokens(_restore(sentences[i], blocks))
        if _strong_numeric(_restore(sentences[i], blocks)) and used + cost <= budget:
            keep.add(i)
            used += cost

    def adj_score(i: int) -> float:
        prev = scores[i - 1] if i > 0 else 0.0
        nxt = scores[i + 1] if i + 1 < n else 0.0
        return scores[i] + 0.15 * max(prev, nxt)

    for i in sorted(range(n), key=adj_score, reverse=True):
        if i in keep:
            continue
        cost = estimate_tokens(_restore(sentences[i], blocks))
        if used + cost > budget:
            continue
        keep.add(i)
        used += cost

    kept = []
    for i in sorted(keep):
        m = _CODE_TOKEN_RE.match(sentences[i].strip())
        kept.append(blocks[int(m.group(1))] if m else sentences[i])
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
        essential_chars=essential_chars,
        kept_chars=len(out),
    )


def stable_truncate(text: str, keep_ratio: float = 0.7, tail_ratio: float = 0.1) -> str:
    """Deterministic head+tail truncation used when extraction cannot reduce a block."""
    head = max(1, int(len(text) * keep_ratio))
    tail = max(1, int(len(text) * tail_ratio))
    if head + tail >= len(text):
        return text
    return text[:head] + "\n" + text[-tail:]
