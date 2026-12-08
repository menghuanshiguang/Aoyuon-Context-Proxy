"""Anchored range folding.

Invariants:
1. Leading system messages are never modified.
2. A fold only covers a contiguous range after all previous folds; older bytes stay stable.
3. The same original range always renders the same summary bytes (stored in the ledger).
4. Folding only happens when the prompt exceeds a high-water mark.
"""

from __future__ import annotations

import hashlib
import json
import re

from .compress import compress, estimate_tokens, split_sentences, stable_truncate
from .store import FoldStore


def content_text(msg: dict) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False)


def msg_hash(msg: dict) -> str:
    raw = json.dumps(msg, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def estimate_msg_tokens(msg: dict) -> int:
    return max(1, estimate_tokens(content_text(msg)))


def summary_message(fold: dict) -> dict:
    count = fold["count"]
    fold_id = fold["fold_id"]
    return {
        "role": "user",
        "content": (
            f"[Compressed conversation section: {count} messages, fold #{fold_id}]\n"
            f"{fold['summary']}"
        ),
    }


def resolve_session_id(payload: dict, headers, cfg: dict) -> str:
    header = cfg.get("session_header", "X-Aoyuon-Session")
    sid = headers.get(header) if headers else None
    if sid:
        return str(sid)
    for key in ("prompt_cache_key", "user"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value
    if cfg.get("session_fallback", "single") == "single":
        return "default"
    seed = []
    for msg in payload.get("messages", []):
        if msg.get("role") == "system":
            seed.append(content_text(msg))
        elif seed:
            seed.append(content_text(msg))
            break
    if not seed:
        return "default"
    return hashlib.sha256("\n".join(seed).encode("utf-8")).hexdigest()[:16]


def _apply_folds(messages: list[dict], folds: list[dict]) -> tuple[list[dict], int, bool]:
    """Replace already-folded ranges with their stored summaries."""
    if not folds:
        return list(messages), 0, False
    out: list[dict] = []
    cursor = 0
    for fold in folds:
        count = int(fold["count"])
        found = None
        for idx in range(cursor, len(messages)):
            if msg_hash(messages[idx]) == fold["start_hash"]:
                found = idx
                break
        if found is None:
            return list(messages), 0, True
        end = found + count
        if end > len(messages) or msg_hash(messages[end - 1]) != fold["end_hash"]:
            return list(messages), 0, True
        out.extend(messages[cursor:found])
        out.append(summary_message(fold))
        cursor = end
    out.extend(messages[cursor:])
    return out, len(folds), False


def _tail_start(messages: list[dict], start: int, cfg: dict) -> int:
    keep_tokens = int(cfg.get("keep_recent_tokens", 8000))
    keep_msgs = int(cfg.get("keep_recent_messages", 4))
    tokens = 0
    count = 0
    tail = start
    for i in range(len(messages) - 1, start - 1, -1):
        tokens += estimate_msg_tokens(messages[i])
        count += 1
        tail = i
        if tokens >= keep_tokens and count >= keep_msgs:
            break
    return tail


def _keep_fact_sentences(summary: str, text: str, limit_chars: int = 2000) -> str:
    """Append numeric/hex fact sentences that extraction may have dropped."""
    extra: list[str] = []
    used = 0
    for sentence in split_sentences(text):
        s = sentence.strip()
        if not s or s in summary:
            continue
        if not re.search(r"\d|0x[0-9a-fA-F]+", s):
            continue
        if len(s) > 300:
            continue
        if used + len(s) > limit_chars:
            break
        extra.append(s)
        used += len(s)
    if not extra:
        return summary
    return summary + "\n[保留的关键事实]\n" + "\n".join(extra)


def _text_block(messages: list[dict]) -> str:
    parts = []
    for msg in messages:
        role = msg.get("role", "user")
        parts.append(f"[{role}] {content_text(msg)}")
    return "\n".join(parts)


def fold_messages(
    messages: list[dict],
    session_id: str,
    cfg: dict,
    store: FoldStore,
    budget_ratio: float | None = None,
) -> tuple[list[dict], dict]:
    folds = store.list_folds(session_id)
    working, applied, reset = _apply_folds(messages, folds)
    if reset:
        store.clear(session_id)
        working = list(messages)
        applied = 0
        folds = []

    system_len = 0
    while system_len < len(working) and working[system_len].get("role") == "system":
        system_len += 1

    total_before = sum(estimate_msg_tokens(m) for m in working)
    stats = {
        "mode": "anchored",
        "session_id": session_id,
        "folds_applied": applied,
        "reset": int(reset),
        "folded_messages": 0,
        "compressed_messages": 0,
        "summary_chars": 0,
        "total_tokens_before": total_before,
        "total_tokens_after": total_before,
        "orig_chars": sum(len(content_text(m)) for m in working),
    }

    trigger = int(cfg.get("fold_trigger_tokens", 24000))
    if total_before < trigger:
        return working, stats

    start = system_len + applied
    tail = _tail_start(working, start, cfg)
    if tail <= start:
        return working, stats

    block = working[start:tail]
    while block and not isinstance(block[-1].get("content"), str):
        block = block[:-1]
        tail -= 1
    if not block:
        return working, stats

    block_tokens = sum(estimate_msg_tokens(m) for m in block)
    if block_tokens < int(cfg.get("fold_min_tokens", 4000)):
        return working, stats

    text = _text_block(block)
    query = (text[:300] + " " + text[-300:]).strip()
    budget = float(
        cfg.get("fold_budget_ratio", 0.5) if budget_ratio is None else budget_ratio
    )
    result = compress(
        query,
        text,
        budget_ratio=budget,
        min_confidence=float(cfg.get("fold_min_confidence", 0.1)),
    )
    if result.fallback or len(result.text) >= len(text) * 0.95:
        summary = stable_truncate(text, float(cfg.get("fold_truncate_ratio", 0.6)))
    else:
        summary = result.text
    summary = summary.strip()
    if cfg.get("fold_keep_facts", True):
        summary = _keep_fact_sentences(summary, text, int(cfg.get("fold_max_fact_chars", 2000)))
    if not summary:
        return working, stats

    first, last = block[0], block[-1]
    fold_id = store.add_fold(
        session_id,
        msg_hash(first),
        msg_hash(last),
        len(block),
        summary,
        block,
    )
    fold = {
        "fold_id": fold_id,
        "count": len(block),
        "summary": summary,
        "start_hash": msg_hash(first),
        "end_hash": msg_hash(last),
    }
    new_messages = working[:start] + [summary_message(fold)] + working[tail:]
    total_after = sum(estimate_msg_tokens(m) for m in new_messages)

    stats.update(
        {
            "folded_messages": len(block),
            "compressed_messages": 1,
            "fold_id": fold_id,
            "summary_chars": len(summary),
            "orig_chars": sum(len(content_text(m)) for m in messages),
            "comp_chars": sum(len(content_text(m)) for m in new_messages),
            "total_tokens_before": total_before,
            "total_tokens_after": total_after,
        }
    )
    return new_messages, stats
