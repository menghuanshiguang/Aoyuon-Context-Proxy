"""OpenAI 兼容的抽取式压缩代理（stdlib，无第三方依赖）。

App -> proxy:8090 -> kvmem/PolyStrata:18200
只处理 /v1/chat/completions：压缩长上下文，system 与最近 protect_last_turns 轮不动。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    from .compress import compress
except ImportError:  # 允许直接运行本文件
    from compress import compress

DEFAULTS = {
    "listen_host": "127.0.0.1",
    "listen_port": 8090,
    "backend": "http://127.0.0.1:18200",
    "budget_ratio": 0.5,
    "min_chars": 1500,
    "protect_last_turns": 2,
    "enable_expansion": False,
    "compress_last_user": False,
    "current_min_chars": 4000,
    "current_head_chars": 800,
    "current_tail_chars": 1200,
    "current_min_confidence": 0.3,
    "dedup_fallback": True,
    "force_compress": False,
    "force_min_chars": 8000,
    "force_head_chars": 4000,
    "force_tail_chars": 1000,
    "compression_mode": "stable",
    "stable_budget_ratio": 0.7,
    "stable_min_confidence": 0.2,
    "stable_truncate_ratio": 0.7,
    "stable_tail_chars": 1500,
    "compress_system": False,
    "metrics": "proxy_metrics.jsonl",
}


def load_config(path: str | None) -> dict:
    cfg = dict(DEFAULTS)
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            cfg.update(json.load(f))
    return cfg


def _content(msg: dict) -> str:
    c = msg.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return ""


def _set_content(msg: dict, text: str) -> None:
    msg["content"] = text


def _query_from(text: str, limit: int = 300) -> str:
    t = text.strip()
    return t[-limit:] if len(t) > limit else t


def dedup_lines(text: str) -> str:
    """去掉完全重复的非空行（保留首次出现），不改变其余内容。"""
    seen: set[str] = set()
    out: list[str] = []
    for line in text.splitlines():
        key = line.strip()
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        out.append(line)
    return "\n".join(out)


def stable_truncate(text: str, keep_ratio: float = 0.7, tail_ratio: float = 0.1) -> str:
    """确定性截断：保留头部 keep_ratio + 尾部 tail_ratio，丢弃中间。"""
    if len(text) < 100:
        return text
    head = max(1, int(len(text) * keep_ratio))
    tail = max(1, int(len(text) * tail_ratio))
    if head + tail >= len(text):
        return text
    return text[:head] + "\n" + text[-tail:]


def _stable_compress(messages: list[dict], cfg: dict, budget: float | None,
                     expansion: bool | None, stats: dict) -> list[dict]:
    """逐条消息独立压缩：查询只来自该消息自身，保证同样输入同样输出。"""
    budget = float(cfg.get("stable_budget_ratio", budget or cfg["budget_ratio"]))
    min_conf = float(cfg.get("stable_min_confidence", 0.2))
    ratio = float(cfg.get("stable_truncate_ratio", 0.7))
    tail_protect = int(cfg.get("stable_tail_chars", 1500))
    out = []
    for m in messages:
        text = _content(m)
        stats["orig_chars"] += len(text)
        if m.get("role") == "system" and not cfg.get("compress_system", False):
            out.append(m)
            stats["comp_chars"] += len(text)
            continue
        if len(text) < int(cfg["min_chars"]):
            out.append(m)
            stats["comp_chars"] += len(text)
            continue
        q = (text[:300] + " " + text[-300:]).strip()
        r = compress(q, text, budget_ratio=budget,
                     enable_expansion=bool(expansion) if expansion is not None else False,
                     min_confidence=min_conf)
        new = r.text
        if r.fallback or len(new) >= len(text) * 0.95:
            new = stable_truncate(text, ratio)
        if tail_protect > 0:
            tail = text[-tail_protect:]
            if tail and tail not in new:
                new = new + "\n" + tail
        if len(new) >= len(text) * 0.95:
            out.append(m)
            stats["comp_chars"] += len(text)
            stats["fallback"] += 1
            stats["fallback_reason"] = r.fallback_reason or "no_reduction"
        else:
            m2 = dict(m)
            _set_content(m2, new)
            out.append(m2)
            stats["comp_chars"] += len(new)
            stats["compressed_messages"] += 1
    return out


def compress_messages(
    messages: list[dict],
    cfg: dict,
    budget_ratio: float | None = None,
    enable_expansion: bool | None = None,
) -> tuple[list[dict], dict]:
    """返回 (新消息, 统计)。异常时返回原消息，fallback=True。"""
    stats = {
        "orig_chars": 0, "comp_chars": 0, "fallback": 0,
        "compressed_messages": 0, "total_messages": len(messages),
        "fallback_reason": "", "last_user_compressed": 0, "last_confidence": 0.0, "dedup_applied": 0,
        "last_user_status": "", "shape": "", "forced_applied": 0,
    }
    try:
        if cfg.get("compression_mode") == "stable":
            out = _stable_compress(messages, cfg, budget_ratio, enable_expansion, stats)
            stats["last_user_status"] = "stable"
            return out, stats
        last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
        if last_user < 0:
            return messages, stats
        stats["shape"] = ",".join(
            f"{m.get('role')}:{len(_content(m))}" for m in messages
        )
        query = _query_from(_content(messages[last_user]))
        parts = []
        if 0 <= last_user - 1 < len(messages) and messages[last_user - 1].get("role") == "assistant":
            parts.append(_content(messages[last_user - 1])[-300:])
        sys_msg = next((m for m in messages if m.get("role") == "system"), None)
        if sys_msg:
            parts.append(_content(sys_msg)[-300:])
        parts.append(query)
        context_query = " ".join(parts)[-1200:]
        budget = float(cfg["budget_ratio"] if budget_ratio is None else budget_ratio)
        expansion = bool(cfg.get("enable_expansion", False) if enable_expansion is None else enable_expansion)
        if not query:
            return messages, stats

        keep_from = max(0, last_user - int(cfg["protect_last_turns"]) * 2 + 1)
        out = []
        for i, m in enumerate(messages):
            text = _content(m)
            stats["orig_chars"] += len(text)
            role = m.get("role")
            if role == "system" or i >= keep_from or len(text) < int(cfg["min_chars"]):
                out.append(m)
                stats["comp_chars"] += len(text)
                continue
            r = compress(
                context_query, text,
                budget_ratio=budget,
                enable_expansion=expansion,
            )
            stats["comp_chars"] += len(r.text)
            if r.fallback:
                dedup = dedup_lines(text) if cfg.get("dedup_fallback", True) else text
                if len(dedup) < len(text) * 0.85:
                    m2 = dict(m)
                    _set_content(m2, dedup)
                    out.append(m2)
                    stats["comp_chars"] += len(dedup) - len(text)
                    stats["compressed_messages"] += 1
                    stats["dedup_applied"] += 1
                else:
                    stats["fallback"] += 1
                    stats["fallback_reason"] = r.fallback_reason
                    out.append(m)
            else:
                m2 = dict(m)
                _set_content(m2, r.text)
                out.append(m2)
                stats["compressed_messages"] += 1

        # 当前 user 消息：头/尾保护，中段抽取压缩（应对 agent 一次性大 prompt）
        if cfg.get("compress_last_user", False) and 0 <= last_user < len(out):
            text = _content(out[last_user])
            if len(text) < int(cfg.get("current_min_chars", 4000)):
                stats["last_user_status"] = "skipped_short"
            head_n = int(cfg.get("current_head_chars", 800))
            tail_n = int(cfg.get("current_tail_chars", 1200))
            if len(text) >= int(cfg.get("current_min_chars", 4000)) and len(text) > head_n + tail_n + 200:
                head, mid, tail = text[:head_n], text[head_n:-tail_n], text[-tail_n:]
                q = (context_query + " " + head[-400:] + " " + tail[-400:])[-1600:]
                r = compress(
                    q, mid,
                    budget_ratio=budget,
                    enable_expansion=expansion,
                    min_confidence=float(cfg.get("current_min_confidence", 0.3)),
                )
                stats["last_confidence"] = round(r.confidence, 3)
                compressed_mid = r.text
                if not r.fallback and len(r.text) >= len(mid) * 0.95:
                    compressed_mid = mid
                if r.fallback and cfg.get("dedup_fallback", True):
                    compressed_mid = dedup_lines(mid)
                stats["last_user_status"] = (
                    "low_confidence" if r.fallback else "no_reduction"
                )
                if len(compressed_mid) < len(mid) * 0.95:
                    new_text = head + "\n" + compressed_mid + "\n" + tail
                    m2 = dict(out[last_user])
                    _set_content(m2, new_text)
                    out[last_user] = m2
                    stats["comp_chars"] += len(new_text) - len(text)
                    stats["compressed_messages"] += 1
                    stats["last_user_compressed"] = 1
                    stats["last_user_status"] = "dedup" if r.fallback else "compressed"
                    if r.fallback:
                        stats["dedup_applied"] = 1

        # 强制压缩：BM25/去重都没命中时，保留最大消息的头尾、丢掉中间
        if cfg.get("force_compress", False):
            sizes = [len(_content(m)) for m in out]
            idx = max(range(len(out)), key=lambda i: sizes[i]) if sizes else -1
            if idx >= 0 and sizes[idx] >= int(cfg.get("force_min_chars", 8000)):
                text = _content(out[idx])
                head_n = int(cfg.get("force_head_chars", 4000))
                tail_n = int(cfg.get("force_tail_chars", 1000))
                if len(text) > head_n + tail_n + 500:
                    new_text = text[:head_n] + "\n" + text[-tail_n:]
                    if len(new_text) < len(text) * 0.9:
                        m2 = dict(out[idx])
                        _set_content(m2, new_text)
                        out[idx] = m2
                        stats["comp_chars"] += len(new_text) - len(text)
                        stats["compressed_messages"] += 1
                        stats["forced_applied"] = 1
                        if idx == last_user:
                            stats["last_user_compressed"] = 1
                            stats["last_user_status"] = "forced"
        return out, stats
    except Exception as e:  # noqa: BLE001 - 代理不能因压缩失败而中断请求
        stats["fallback"] += 1
        stats["comp_chars"] = stats["orig_chars"]
        stats["fallback_reason"] = f"exception: {type(e).__name__}: {e}"
        return messages, stats


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    cfg: dict = DEFAULTS

    def log_message(self, fmt, *args):  # 静默
        pass

    def _forward(self, method: str, body: bytes | None):
        url = self.cfg["backend"].rstrip("/") + self.path
        req = urllib.request.Request(url, data=body, method=method)
        for k, v in self.headers.items():
            if k.lower() in ("host", "content-length", "connection"):
                continue
            req.add_header(k, v)
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                ctype = resp.headers.get("Content-Type", "")
                streaming = ctype.startswith("text/event-stream")
                if streaming:
                    self.send_response(resp.status)
                    for k, v in resp.headers.items():
                        if k.lower() in ("transfer-encoding", "connection", "content-length"):
                            continue
                        self.send_header(k, v)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    while True:
                        chunk = resp.read(1024)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                else:
                    data = resp.read()
                    self.send_response(resp.status)
                    for k, v in resp.headers.items():
                        if k.lower() in ("transfer-encoding", "connection", "content-length"):
                            continue
                        self.send_header(k, v)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
        except urllib.error.HTTPError as e:
            data = e.read()
            self.send_response(e.code)
            self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception as e:
            data = json.dumps({"error": {"message": f"proxy backend error: {e}"}}).encode()
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    def do_GET(self):
        self._forward("GET", None)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length) if length else b""
        if self.path.split("?")[0].rstrip("/") != "/v1/chat/completions":
            self._forward("POST", body)
            return
        try:
            payload = json.loads(body.decode("utf-8"))
            msgs = payload.get("messages", [])
            budget = self.headers.get("X-Aoyuon-Budget")
            expansion = self.headers.get("X-Aoyuon-Expansion")
            new_msgs, stats = compress_messages(
                msgs,
                self.cfg,
                budget_ratio=float(budget) if budget else None,
                enable_expansion=(expansion.lower() == "true") if expansion else None,
            )
            if stats["compressed_messages"]:
                payload["messages"] = new_msgs
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._log(stats)
        except Exception:
            pass
        self._forward("POST", body)

    def _log(self, stats: dict):
        try:
            rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **stats}
            with open(self.cfg["metrics"], "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--listen-host")
    ap.add_argument("--listen-port", type=int)
    ap.add_argument("--backend")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.listen_host: cfg["listen_host"] = args.listen_host
    if args.listen_port: cfg["listen_port"] = args.listen_port
    if args.backend: cfg["backend"] = args.backend
    Handler.cfg = cfg
    srv = ThreadingHTTPServer((cfg["listen_host"], cfg["listen_port"]), Handler)
    print(f"proxy {cfg['listen_host']}:{cfg['listen_port']} -> {cfg['backend']}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
