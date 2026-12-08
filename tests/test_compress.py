import unittest

from aoyuon_proxy.compress import (
    _bm25_scores, _is_instruction, _strong_numeric, compress, estimate_tokens, expand_query,
    split_sentences, tokenize,
)


class SplitTest(unittest.TestCase):
    def test_english_sentences(self):
        self.assertEqual(len(split_sentences("Hello world. This is a test. Done!")), 3)

    def test_mixed_sentences(self):
        self.assertEqual(len(split_sentences("请用 JSON 输出。Return a list.")), 2)

    def test_decimal_not_split(self):
        self.assertEqual(len(split_sentences("pi is 3.14 and e is 2.71")), 1)

    def test_chinese_sentences(self):
        self.assertEqual(len(split_sentences("甲。乙！丙？")), 3)


class QueryExpandTest(unittest.TestCase):
    def test_expands_pronoun_question(self):
        self.assertIn("负责", expand_query("谁在管那件事"))

    def test_expands_without_duplicates(self):
        q = expand_query("你们管它叫什么名字")
        self.assertEqual(q.count("称呼"), 1)

    def test_no_expansion_for_plain_query(self):
        self.assertEqual(expand_query("默认 draft 窗口多大"), "默认 draft 窗口多大")

    def test_no_expansion_for_ambiguous_substrings(self):
        for q in ("不管怎样", "管理模块", "多少钱", "任何人都可以"):
            self.assertEqual(expand_query(q), q)


class TokenTest(unittest.TestCase):
    def test_chinese_bigram(self):
        toks = tokenize("天气")
        self.assertIn("天", toks)
        self.assertIn("天气", toks)

    def test_english_word(self):
        self.assertIn("hello", tokenize("Hello"))

    def test_needle_retrieval_with_expansion(self):
        cases = [
            ("这套系统在团队里的内部称呼是青鹭。", "你们管它叫什么名字？"),
            ("失败后的重试次数被限制为七次。", "那个数字是多少？"),
            ("老陈负责该部分。", "谁在管那件事？"),
            ("第一步激活的模块代号为青禾。", "最初打开的那玩意儿叫啥？"),
        ]
        filler = "在推理系统工程中，团队持续评估显存占用和延迟之间的平衡。"
        doc = "# 记录\n" + "".join(filler + (sent if i < len(cases) else "") for i, (sent, _) in enumerate(cases + [("", "")] * 57))
        for sent, q in cases:
            r = compress(q, doc, budget_ratio=0.5, enable_expansion=True)
            self.assertIn(sent, r.kept, msg=q)

    def test_estimate_tokens_chinese_chars(self):
        self.assertEqual(estimate_tokens("中文四个字"), 5)

    def test_estimate_tokens_english(self):
        self.assertEqual(estimate_tokens("hello world"), 3)


class FallbackTest(unittest.TestCase):
    def test_empty_context(self):
        r = compress("q", "")
        self.assertTrue(r.fallback)
        self.assertEqual(r.fallback_reason, "empty_context")

    def test_none_context(self):
        r = compress("q", None)
        self.assertTrue(r.fallback)
        self.assertEqual(r.fallback_reason, "empty_context")

    def test_empty_query(self):
        r = compress("", "一些内容。")
        self.assertTrue(r.fallback)
        self.assertEqual(r.fallback_reason, "empty_query")

    def test_low_confidence(self):
        r = compress("量子色动力学", "完全无关的内容一。完全无关的内容二。", min_confidence=0.9)
        self.assertTrue(r.fallback)
        self.assertEqual(r.fallback_reason, "low_confidence")
        self.assertEqual(r.kept, [])

    def test_absolute_score_floor(self):
        r = compress("目标", "目标事实是 42。其他内容。", min_absolute_score=1e9)
        self.assertTrue(r.fallback)
        self.assertEqual(r.fallback_reason, "low_confidence")

    def test_essential_over_budget(self):
        ctx = "开头一。开头二。```code block```。结尾一。结尾二。"
        r = compress("开头", ctx, budget_ratio=0.01)
        self.assertTrue(r.fallback)
        self.assertEqual(r.fallback_reason, "essential_over_budget")
        self.assertGreater(r.essential_chars, 0)
        self.assertEqual(r.kept_chars, r.essential_chars)

    def test_code_block_cost_uses_original_text(self):
        block = "```python\n" + "x = 1\n" * 400 + "```"
        ctx = "开头说明。" + block + "。结尾说明。"
        r = compress("开头说明", ctx, budget_ratio=0.3)
        self.assertTrue(r.fallback)
        self.assertEqual(r.fallback_reason, "essential_over_budget")
        self.assertGreater(r.essential_chars, 1000)

    def test_unclosed_code_block(self):
        ctx = "开头。```code without end"
        r = compress("开头", ctx)
        self.assertTrue(r.fallback)
        self.assertEqual(r.fallback_reason, "unclosed_code_block")

    def test_fallback_fields(self):
        r = compress("q", "无关。")
        self.assertTrue(r.fallback)
        self.assertEqual(r.kept, [])
        self.assertEqual(r.dropped, 0)
        self.assertEqual(r.text, "无关。")


class CompressTest(unittest.TestCase):
    def test_query_hit_kept(self):
        ctx = ("无关内容甲乙丙丁戊。 " * 10) + "目标事实是 42。 " + ("无关内容己庚辛壬癸。 " * 10)
        r = compress("目标事实是多少", ctx, budget_ratio=0.5)
        self.assertFalse(r.fallback)
        self.assertIn("42", r.text)
        self.assertLess(r.ratio, 1.0)

    def test_instruction_protected(self):
        ctx = "请用 JSON 输出结果。" + "。".join([f"这里是无数的背景说明文字第{i}段" for i in range(12)]) + "。最后一段。"
        r = compress("背景", ctx, budget_ratio=0.5)
        self.assertFalse(r.fallback)
        self.assertIn("JSON", r.text)

    def test_strong_numeric_protected(self):
        ctx = "。".join([f"无关说明第{i}段" for i in range(5)]) + "。金额上限是 12345 元。" + "。".join([f"收尾说明第{i}段" for i in range(5)]) + "。"
        r = compress("上限", ctx, budget_ratio=0.8)
        self.assertFalse(r.fallback)
        self.assertIn("12345", r.text)

    def test_budget_reduces(self):
        ctx = "。".join([f"这是普通内容{filler}，包含一些用于测试的额外说明文字"
                        for filler in list("甲乙丙丁戊己庚辛壬癸") * 5]) + "。"
        r = compress("普通内容丁", ctx, budget_ratio=0.3)
        self.assertFalse(r.fallback)
        self.assertLess(r.compressed_tokens, r.original_tokens)
        self.assertLess(r.ratio, 0.7)

    def test_essential_and_kept_chars(self):
        ctx = "。".join([f"普通内容{f}" for f in "甲乙丙丁戊己庚辛壬癸"]) + "。"
        r = compress("普通内容甲", ctx, budget_ratio=0.5)
        self.assertGreater(r.essential_chars, 0)
        self.assertEqual(r.kept_chars, len(r.text))
        self.assertLessEqual(r.essential_chars, r.original_chars)

    def test_instruction_false_positive(self):
        self.assertFalse(_is_instruction("请问今天天气如何？"))
        self.assertFalse(_is_instruction("这个 json 文件坏了"))
        self.assertTrue(_is_instruction("请用 JSON 输出"))
        self.assertTrue(_is_instruction("必须返回 JSON"))

    def test_json_instruction_without_space(self):
        self.assertTrue(_is_instruction("输出json格式"))
        self.assertTrue(_is_instruction("请返回json"))

    def test_strong_numeric_boundary(self):
        self.assertTrue(_strong_numeric("耗时 5s"))
        self.assertFalse(_strong_numeric("版本 5something"))
        self.assertTrue(_strong_numeric("金额 100 元"))

    def test_chinese_currency_units(self):
        self.assertTrue(_strong_numeric("5元人民币"))
        self.assertTrue(_strong_numeric("100美元左右"))
        self.assertTrue(_strong_numeric("上限 3 个"))

    def test_year_regex_narrowed(self):
        self.assertTrue(_strong_numeric("2023年"))
        self.assertFalse(_strong_numeric("1234-"))
        self.assertFalse(_strong_numeric("9999/"))

    def test_code_placeholder_not_in_avgdl(self):
        plain, n1 = _bm25_scores(["a b c", "x y z", "a b c"], "a")
        with_code, n2 = _bm25_scores(["a b c", "\x00CODE0\x00", "a b c", "x y z"], "a")
        self.assertEqual(n1, n2)
        self.assertAlmostEqual(plain[0], with_code[0], places=6)

    def test_code_block_preserved(self):
        block = "```python\ndef f(a, b):\n    if a != b:\n        return a. b\n```"
        ctx = "。".join([f"前置说明第{i}段" for i in range(6)]) + "。" + block + "。" + "。".join([f"后置说明第{i}段" for i in range(6)]) + "。"
        r = compress("说明", ctx, budget_ratio=0.8)
        self.assertFalse(r.fallback)
        self.assertIn(block, r.text)


if __name__ == "__main__":
    unittest.main()
