import tempfile
import unittest

from aoyuon_proxy.fold import fold_messages, msg_hash, resolve_session_id
from aoyuon_proxy.store import FoldStore


def make_cfg(path):
    return {
        "compression_mode": "anchored",
        "fold_trigger_tokens": 1000,
        "keep_recent_tokens": 500,
        "keep_recent_messages": 2,
        "fold_min_tokens": 200,
        "fold_budget_ratio": 0.5,
        "fold_truncate_ratio": 0.6,
        "fold_min_confidence": 0.0,
        "store_path": path,
        "session_header": "X-Aoyuon-Session",
    }


class FoldTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".sqlite3", delete=False)
        self.tmp.close()
        self.store = FoldStore(self.tmp.name)
        self.cfg = make_cfg(self.tmp.name)
        self.system = {"role": "system", "content": "你是助手，必须遵守规则。"}
        self.history = [
            {"role": "user", "content": f"第{i}段背景：" + "无关说明文字" * 40}
            for i in range(10)
        ]
        self.tail = [
            {"role": "user", "content": "目标事实是 MARBLE-4827。"},
            {"role": "assistant", "content": "收到。"},
            {"role": "user", "content": "目标事实是什么？只回答代号。"},
        ]

    def tearDown(self):
        self.store.close()

    def test_folds_old_range_and_keeps_system(self):
        messages = [self.system] + self.history + self.tail
        out, stats = fold_messages(messages, "s1", self.cfg, self.store)
        self.assertGreater(stats["folded_messages"], 0)
        self.assertEqual(out[0], self.system)
        self.assertIn("[Compressed conversation section:", out[1]["content"])
        self.assertTrue(any("MARBLE-4827" in m.get("content", "") for m in out))
        self.assertLess(len(out), len(messages))

    def test_summary_is_stable_across_turns(self):
        messages = [self.system] + self.history + self.tail
        first, _ = fold_messages(messages, "s1", self.cfg, self.store)
        second, stats = fold_messages(messages, "s1", self.cfg, self.store)
        self.assertEqual(first[1]["content"], second[1]["content"])
        self.assertEqual(stats["reset"], 0)
        self.assertGreaterEqual(stats["folds_applied"], 1)

    def test_original_is_restorable(self):
        messages = [self.system] + self.history + self.tail
        _, stats = fold_messages(messages, "s1", self.cfg, self.store)
        fold = self.store.get_fold("s1", stats["fold_id"])
        self.assertIsNotNone(fold)
        self.assertEqual(len(fold["original"]), stats["folded_messages"])
        self.assertEqual(msg_hash(fold["original"][0]), fold["start_hash"])

    def test_no_fold_below_trigger(self):
        messages = [self.system, self.tail[-1]]
        out, stats = fold_messages(messages, "s2", self.cfg, self.store)
        self.assertEqual(stats["folded_messages"], 0)
        self.assertEqual(out, messages)

    def test_session_id_from_header(self):
        payload = {"messages": [self.system, {"role": "user", "content": "hi"}]}
        self.assertEqual(resolve_session_id(payload, {"X-Aoyuon-Session": "abc"}, self.cfg), "abc")
        self.assertTrue(resolve_session_id(payload, {}, self.cfg))

    def test_second_fold_keeps_first_summary(self):
        messages = [self.system] + self.history + self.tail
        first, _ = fold_messages(messages, "s4", self.cfg, self.store)
        first_summary = first[1]["content"]
        extra = [{"role": "user", "content": f"新增记录{i}：" + "更多背景" * 60} for i in range(12)]
        second, stats = fold_messages(messages + extra, "s4", self.cfg, self.store)
        self.assertGreaterEqual(stats["folds_applied"], 1)
        self.assertEqual(second[1]["content"], first_summary)
        self.assertGreaterEqual(len(self.store.list_folds("s4")), 2)

    def test_changed_history_resets_ledger(self):
        messages = [self.system] + self.history + self.tail
        fold_messages(messages, "s3", self.cfg, self.store)
        changed = [self.system] + [dict(m) for m in self.history]
        changed[1]["content"] = "被改写的旧消息"
        out, stats = fold_messages(changed + self.tail, "s3", self.cfg, self.store)
        self.assertEqual(stats["reset"], 1)
        self.assertEqual(out[0], self.system)


if __name__ == "__main__":
    unittest.main()
