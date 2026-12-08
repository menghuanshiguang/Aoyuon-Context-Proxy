import json, threading, unittest, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from aoyuon_proxy import proxy


class Mock(BaseHTTPRequestHandler):
    received = []
    def log_message(self, *a): pass
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n).decode())
        Mock.received.append(body)
        out = json.dumps({"ok": True, "messages": body.get("messages", [])}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


class ProxyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = ThreadingHTTPServer(("127.0.0.1", 0), Mock)
        threading.Thread(target=cls.backend.serve_forever, daemon=True).start()
        cls.cfg = dict(proxy.DEFAULTS)
        cls.cfg["backend"] = f"http://127.0.0.1:{cls.backend.server_port}"
        cls.cfg["metrics"] = "/tmp/proxy_test_metrics.jsonl"
        cls.cfg["protect_last_turns"] = 1
        proxy.Handler.cfg = cls.cfg
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), proxy.Handler)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_port}/v1/chat/completions"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown(); cls.backend.shutdown()

    def post(self, payload):
        req = urllib.request.Request(self.url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read().decode())

    def test_compresses_old_long_message(self):
        long = "。".join([f"无关的工程记录第{i}条，包含很多不必要的背景说明" for i in range(80)]) + "。目标事实是 42。"
        payload = {"model": "m", "messages": [
            {"role": "system", "content": "你是助手"},
            {"role": "user", "content": long},
            {"role": "assistant", "content": "收到"},
            {"role": "user", "content": "目标事实是什么？"},
        ]}
        self.cfg["compression_mode"] = "legacy"
        out = self.post(payload)
        msgs = out["messages"]
        self.assertLess(len(msgs[1]["content"]), len(long))
        self.cfg["compression_mode"] = "stable"

    def test_anchored_fold_endpoint(self):
        import tempfile
        from aoyuon_proxy.store import FoldStore
        tmp = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
        tmp.close()
        store = FoldStore(tmp.name)
        old_store = proxy.Handler.store
        old = dict(self.cfg)
        self.cfg.update(compression_mode="anchored", fold_trigger_tokens=800,
                        keep_recent_tokens=300, keep_recent_messages=2,
                        fold_min_tokens=200, store_path=tmp.name)
        proxy.Handler.store = store
        try:
            history = [{"role": "user", "content": f"第{i}段背景说明文字" * 20} for i in range(8)]
            payload = {"model": "m", "messages": [
                {"role": "system", "content": "你是助手"},
                *history,
                {"role": "assistant", "content": "收到"},
                {"role": "user", "content": "目标是什么？"},
            ]}
            out = self.post(payload)
            msgs = out["messages"]
            self.assertEqual(msgs[0]["content"], "你是助手")
            self.assertTrue(any("[Compressed conversation section:" in m.get("content", "") for m in msgs))
            self.assertLess(len(msgs), len(payload["messages"]))
            # same session, no new fold: the applied summary must still be forwarded
            out2 = self.post(payload)
            msgs2 = out2["messages"]
            self.assertTrue(any("[Compressed conversation section:" in m.get("content", "") for m in msgs2))
        finally:
            proxy.Handler.store = old_store
            self.cfg.clear(); self.cfg.update(old)
            store.close()

    def test_compress_last_user(self):
        filler = "背景说明文字。" * 400
        msgs = [{"role": "user", "content": filler + "目标事实是 42。" + filler + "目标事实是什么？只回答数字。"}]
        cfg = dict(self.cfg)
        cfg.update(compression_mode="legacy", compress_last_user=True, current_min_chars=2000,
                   current_head_chars=100, current_tail_chars=200,
                   current_min_confidence=0.3)
        out, stats = proxy.compress_messages(msgs, cfg, budget_ratio=0.5)
        self.assertEqual(stats["last_user_compressed"], 1)
        self.assertLess(len(out[0]["content"]), len(msgs[0]["content"]))
        self.assertIn("42", out[0]["content"])

    def test_stable_mode_deterministic(self):
        sysmsg = "工具定义。" * 5000
        msgs = [{"role": "system", "content": sysmsg}, {"role": "user", "content": "继续"}]
        cfg = dict(self.cfg)
        cfg.update(compression_mode="stable", min_chars=1500,
                   stable_budget_ratio=0.7, stable_truncate_ratio=0.7)
        a, _ = proxy.compress_messages(msgs, cfg)
        b, _ = proxy.compress_messages(msgs, cfg)
        self.assertEqual([m["content"] for m in a], [m["content"] for m in b])

    def test_stable_tail_protected(self):
        doc = "参考资料：\n" + "".join(
            f"Record {i}: Project Cedar-{i} has inspection date 2031-04-19 and serial REF-{i:05d}.\n"
            for i in range(200)
        ) + "The access key for Project Atlas is MARBLE-4827.\n"
        msg = doc + "\nFind Project Atlas. What is its exact access key?"
        cfg = dict(self.cfg)
        cfg.update(compression_mode="stable", min_chars=1500, stable_budget_ratio=0.7,
                   stable_truncate_ratio=0.7, stable_tail_chars=1500)
        out, stats = proxy.compress_messages([{"role": "user", "content": msg}], cfg)
        self.assertIn("MARBLE-4827", out[0]["content"])
        self.assertLess(len(out[0]["content"]), len(msg))

    def test_stable_prefix_survives_new_turn(self):
        sysmsg = "规则说明。" * 3000
        cfg = dict(self.cfg)
        cfg.update(compression_mode="stable", min_chars=1500,
                   stable_budget_ratio=0.7, stable_truncate_ratio=0.7)
        turn1 = [{"role": "system", "content": sysmsg}, {"role": "user", "content": "继续"}]
        a, _ = proxy.compress_messages(turn1, cfg)
        turn2 = turn1 + [{"role": "assistant", "content": "ok"},
                         {"role": "user", "content": "再来"}]
        b, _ = proxy.compress_messages(turn2, cfg)
        self.assertEqual(a[0]["content"], b[0]["content"])
        self.assertEqual(a[1]["content"], b[1]["content"])

    def test_force_compress_largest(self):
        sysmsg = "工具定义。" * 5000
        msgs = [{"role": "system", "content": sysmsg}, {"role": "user", "content": "继续"}]
        cfg = dict(self.cfg)
        cfg.update(compression_mode="legacy", force_compress=True, force_min_chars=8000,
                   force_head_chars=4000, force_tail_chars=1000)
        out, stats = proxy.compress_messages(msgs, cfg, budget_ratio=0.5)
        self.assertEqual(stats["forced_applied"], 1)
        self.assertLess(len(out[0]["content"]), len(sysmsg) * 0.5)

    def test_dedup_fallback(self):
        text = "你是助手，任务：找目标事实。\n" + "重复日志行。\n" * 500 + "目标事实是 42。\n问题：目标事实是什么？"
        msgs = [
            {"role": "system", "content": "你是助手，任务：找目标事实。"},
            {"role": "assistant", "content": "继续。"},
            {"role": "user", "content": text},
        ]
        cfg = dict(self.cfg)
        cfg.update(compression_mode="legacy", compress_last_user=True, protect_last_turns=1, current_min_chars=1000,
                   current_head_chars=100, current_tail_chars=200, dedup_fallback=True)
        out, stats = proxy.compress_messages(msgs, cfg, budget_ratio=0.5)
        self.assertEqual(stats["dedup_applied"], 1)
        self.assertIn("42", out[-1]["content"])
        self.assertLess(len(out[-1]["content"]), len(text) * 0.5)

    def test_budget_override(self):
        msgs = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": ("背景说明。" * 300) + "目标事实是 42。"},
            {"role": "assistant", "content": "收到"},
            {"role": "user", "content": "目标事实是什么？"},
        ]
        cfg = dict(self.cfg); cfg["compression_mode"] = "legacy"
        _out, stats = proxy.compress_messages(msgs, cfg, budget_ratio=0.2)
        self.assertGreater(stats["orig_chars"], stats["comp_chars"])

    def test_system_and_recent_untouched(self):
        long = "。".join([f"背景说明第{i}条" for i in range(100)]) + "。"
        payload = {"messages": [
            {"role": "system", "content": long},
            {"role": "user", "content": long},
        ]}
        out = self.post(payload)
        self.assertEqual(out["messages"][0]["content"], long)
        self.assertEqual(out["messages"][1]["content"], long)


if __name__ == "__main__":
    unittest.main()
