import unittest
from aoyuon_compress import compress, split_sentences


class CompressTest(unittest.TestCase):
    def test_protects_head_tail_and_code(self):
        ctx = "开头一。开头二。正文甲。正文乙。```code block```。结尾一。结尾二。"
        r = compress("正文甲", ctx, budget_ratio=0.1)
        self.assertIn("开头一", r.text)
        self.assertIn("结尾二", r.text)
        self.assertIn("code block", r.text)

    def test_budget_reduces(self):
        ctx = "。".join([f"这是普通内容{filler}，包含一些用于测试的额外说明文字" for filler in list("甲乙丙丁戊己庚辛壬癸") * 5]) + "。"
        r = compress("普通内容丁", ctx, budget_ratio=0.3)
        self.assertLess(r.ratio, 0.6)
        self.assertGreater(r.original_chars, r.compressed_chars)

    def test_low_confidence_falls_back(self):
        ctx = "完全无关的内容一。完全无关的内容二。"
        r = compress("量子色动力学", ctx, min_confidence=1.0)
        self.assertTrue(r.fallback)
        self.assertEqual(r.text, ctx)

    def test_query_hit_is_kept(self):
        ctx = ("无关内容甲乙丙丁戊。 " * 10) + "目标事实是 42。 " + ("无关内容己庚辛壬癸。 " * 10)
        r = compress("目标事实是多少", ctx, budget_ratio=0.5)
        self.assertIn("42", r.text)

    def test_split_sentences(self):
        self.assertEqual(len(split_sentences("甲。乙！丙？")), 3)


if __name__ == "__main__":
    unittest.main()
