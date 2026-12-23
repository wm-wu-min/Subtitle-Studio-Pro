import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pysubs2

from core.segmentation import _width, split_segments
from core.subtitle_generator import SubtitleGenerator
from core.translation_blocks import blocks, request_block, translation_issues
from core.translator import (
    SubtitleTranslator,
    _apply_correction,
    configured_percentage,
    context_percentage,
    context_size,
    context_span,
)


def timed(text, start, end, *words):
    return {
        "text": text,
        "start": start,
        "end": end,
        "words": [{"word": word, "start": a, "end": b} for word, a, b in words],
    }


class SegmentationTests(unittest.TestCase):
    def test_lyric_phrase_start_after_short_pause(self):
        first = timed(
            "夜空に光る星を追う 町の明かりを抜けて",
            86,
            91,
            ("夜空に光る", 86.84, 87.8),
            ("星を追う", 87.8, 89.08),
            (" 町の明かりを", 89.30, 90.4),
            ("抜けて", 90.4, 91),
        )
        second = timed(
            "もう一度風を感じて 歩き出した二人",
            91,
            96,
            ("もう一度風を感じて", 91, 93.42),
            (" 歩き出した二人", 93.64, 95.42),
        )
        lines = split_segments([first, second])
        self.assertEqual(
            [(s["start"], s["end"]) for s in lines],
            [(86.84, 89.08), (89.30, 91), (91, 93.42), (93.64, 95.42)],
        )
        self.assertEqual(
            [s["text"] for s in lines],
            ["夜空に光る星を追う", "町の明かりを抜けて", "もう一度風を感じて", "歩き出した二人"],
        )

    def test_pause_and_short_tail_stay_separate(self):
        lines = split_segments(
            [timed("earlier", 1, 2), timed("wait here", 2, 8, ("wait", 2.3, 4), ("here", 6.8, 7.5))]
        )
        self.assertEqual([s["text"] for s in lines], ["earlier", "wait", "here"])
        self.assertEqual((lines[1]["end"], lines[2]["start"]), (4, 6.8))

    def test_no_punctuation_and_missing_or_incomplete_timestamps(self):
        for text in ("无标点的长句也应该正常分开" * 7, "this is a long line " * 6, "a" * 109):
            with self.subTest(text=text[:12]):
                lines = split_segments([timed(text, 3, 18, (text[:4], 4, 4.1))])
                self.assertGreater(len(lines), 1)
                self.assertEqual("".join(s["text"].replace(" ", "") for s in lines), text.replace(" ", ""))
                self.assertEqual((lines[0]["start"], lines[-1]["end"]), (3, 18))
                for s in lines:
                    self.assertLessEqual(_width(s["text"]), 40)
                    self.assertTrue(0 < s["end"] - s["start"] <= 6.001)

    def test_word_times_win_over_character_proportions(self):
        words = [("one", 1.2, 1.4), (" two", 1.4, 5.1), (" three", 5.1, 8.9), (" four", 8.9, 10)]
        lines = split_segments([timed("one two three four", 1, 11, *words)])
        self.assertEqual(
            [(x["text"], x["start"], x["end"]) for x in lines],
            [("one two", 1.2, 5.1), ("three four", 5.1, 10)],
        )

    def test_zero_duration_word_clusters(self):
        words = [(" oh", 0, 0)] * 35 + [(" oh", 0, 9)]
        lines = split_segments([timed("oh " * 36, 0, 9, *words)])
        self.assertEqual(" ".join(s["text"] for s in lines), " ".join(["oh"] * 36))
        self.assertTrue(all(s["start"] < s["end"] and _width(s["text"]) <= 40 for s in lines))

    def test_subword_and_sustained_note_are_kept_intact(self):
        lines = split_segments([timed("stargazer", 0, 7, ("star", 0, 4), ("gaz", 4, 6), ("er", 6, 7))])
        self.assertEqual(lines, [{"text": "stargazer", "start": 0, "end": 7}])

    def test_overlap_and_invalid_intervals(self):
        lines = split_segments([timed("甲", -1, 3), timed("乙", 2.5, 4.5), timed("空", 5, 5)])
        self.assertEqual(len(lines), 2)
        self.assertEqual((lines[0]["start"], lines[0]["end"], lines[1]["start"]), (0, 2.5, 2.5))


class FakeModel:
    def __init__(self):
        self.messages = []

    def n_ctx(self):
        return 2048

    def tokenize(self, data):
        return list(data)

    def create_chat_completion(self, messages, **kwargs):
        self.messages.append(messages)
        if "response_format" in kwargs:
            request = json.loads(messages[1]["content"])
            values = request["原文"]
            if "校对" in messages[0]["content"]:
                values = {k: "Get Hub→GitHub" if "Get Hub" in v else "=" for k, v in values.items()}
            else:
                values = {k: "测试译文 " + v for k, v in reversed(values.items())}
            reply = json.dumps(values)
        else:
            reply = "测试译文"
        return {"choices": [{"message": {"content": reply}}]}


class TranslationTests(unittest.TestCase):
    def setUp(self):
        self.translator = SubtitleTranslator()
        self.segments = [timed(f"line{i}", i, i + 1) for i in range(6)]
        self.model = FakeModel()
        mock = patch("core.translator._LLM_MODEL", self.model)
        mock.start()
        self.addCleanup(mock.stop)

    def test_reference_window_edges_and_current_line(self):
        results = self.translator.translate(self.segments, context_window=2, review=False)
        prompts = [json.loads(m[1]["content"]) for m in self.model.messages]
        self.assertEqual(len(prompts), 2)
        self.assertEqual(prompts[0]["原文"], {"1": "line0", "2": "line1", "3": "line2"})
        self.assertEqual(prompts[1]["原文"], {"1": "line3", "2": "line4", "3": "line5"})
        self.assertEqual(
            [s["translated_text"] for s in results], ["测试译文 line" + str(i) for i in range(6)]
        )
        self.assertEqual([s["start"] for s in results], list(range(6)))
        request_block(self.model, self.segments, 2, 3, 2, "", "translate")
        middle = json.loads(self.model.messages[-1][1]["content"])
        self.assertEqual(middle["前文"], ["line0", "line1"])
        self.assertEqual(middle["后文"], ["line3", "line4"])
        self.assertEqual([x["original_text"] for x in results], [x["text"] for x in self.segments])

    def test_disabled_context_and_legacy_flag(self):
        self.translator.translate(self.segments, context_window=0, correct_source=True, review=False)
        self.assertEqual(len(self.model.messages), 6)
        self.assertEqual(json.loads(self.model.messages[2][1]["content"]), {"原文": {"1": "line2"}})
        self.translator.translate(self.segments, enable_context=True)
        self.assertIn("line3", self.model.messages[6][1]["content"])
        self.assertNotIn("line4", self.model.messages[6][1]["content"])
        self.assertEqual([context_size(v) for v in [-1, 5, 20, None]], [0, 5, 10, 3])

    def test_percentage_migration_and_rounding(self):
        self.assertEqual(configured_percentage({}), 30)
        self.assertEqual(configured_percentage({"context_window": 10}), 100)
        self.assertEqual(configured_percentage({"context_window": 7, "enable_context": False}), 0)
        self.assertEqual(configured_percentage({"context_percent": 41, "context_window": 1}), 41)
        self.assertEqual([context_percentage(v) for v in (0, 1.6, 102, -5, None)], [0, 2, 100, 0, 30])
        self.assertEqual([context_span(40, v) for v in (0, 1, 30, 31, 100)], [1, 2, 12, 13, 40])

    def test_global_context_across_blocks_and_stages(self):
        rows = [timed(f"line{i}", i, i + 1) for i in range(32)]
        self.model.n_ctx = lambda: 8192
        result = self.translator.translate(rows, context_percent=100, correct_source=True, review=True)
        self.assertEqual(len(result), len(rows))
        self.assertEqual(len(self.model.messages), 15)
        for messages in self.model.messages:
            body = json.loads(messages[1]["content"])
            visible = body.get("前文", []) + list(body["原文"].values()) + body.get("后文", [])
            self.assertEqual(visible, [s["text"] for s in rows])

    def test_percentage_counts_current_rows_and_fills_edges(self):
        rows = [timed(f"line{i}", i, i + 1) for i in range(40)]
        self.translator.translate(rows, context_percent=30, review=False)
        prompts = [json.loads(m[1]["content"]) for m in self.model.messages]
        for body in prompts:
            visible = body.get("前文", []) + list(body["原文"].values()) + body.get("后文", [])
            self.assertEqual(len(visible), 12)
        self.assertEqual(prompts[0]["后文"][-1], "line11")
        self.assertEqual(prompts[-1]["前文"][0], "line28")
        self.model.messages.clear()
        self.translator.translate(
            self.segments, context_percent=0, context_window=10, correct_source=True, review=False
        )
        self.assertEqual(len(self.model.messages), 6)
        self.assertTrue(all(list(json.loads(m[1]["content"])) == ["原文"] for m in self.model.messages))

    def test_long_global_context_fits_without_losing_current_line(self):
        rows = [timed("long ref " + str(i), i, i + 1) for i in range(5000)]
        self.model.n_ctx = lambda: 580
        with patch.object(self.model, "tokenize", wraps=self.model.tokenize) as calls:
            request_block(self.model, rows, 2500, 2501, 0, "", "translate", span=5000)
        body = json.loads(self.model.messages[-1][1]["content"])
        self.assertEqual(body["原文"]["1"], "long ref 2500")
        self.assertEqual(body["前文"][-1], "long ref 2499")
        self.assertEqual(body["后文"][0], "long ref 2501")
        self.assertLessEqual(calls.call_count, 12)
        self.assertLessEqual(
            len(("translate\n" + self.model.messages[-1][1]["content"]).encode()) + 228, 580
        )

    def test_correction_is_optional_and_shared(self):
        src = [timed("Use GitHub.", 0, 2), timed("Open Get Hub.", 2.1, 4)]
        plain = self.translator.prepare_segments(src, 1)
        lines = self.translator.prepare_segments(src, 1, correct_source=True)
        self.assertEqual(plain[1]["text"], "Open Get Hub.")
        self.assertEqual(lines[1], {"text": "Open GitHub.", "start": 2.1, "end": 4})
        for lang in ["中文", "日文"]:
            results = self.translator.translate_prepared(lines, lang, "诗意歌词", context_window=1)
            self.assertEqual(results[1]["original_text"], "Open GitHub.")
            self.assertEqual(results[1]["start"], 2.1)
        self.assertEqual(len(self.model.messages), 5)  # 一次校对，每种语言各一次翻译和复核
        self.assertEqual(src[1]["text"], "Open Get Hub.")

    def test_token_budget_drops_farthest_references_first(self):
        from core.translator import _complete

        self.model.n_ctx = lambda: 332
        _complete(self.segments, 2, 3, "", "translate")
        message = self.model.messages[0][1]["content"]
        self.assertIn("line1", message)
        self.assertIn("line3", message)
        self.assertNotIn("line0", message)
        self.assertTrue(message.endswith("line2"))

    def test_no_unverified_substitution(self):
        for suggestion in ["整句改写", "Pie→Py", "Pie→Tea", "2→3", "Pie→Python\n解释", "ie→Python"]:
            self.assertEqual(_apply_correction("Pie 2", suggestion, "Python 3"), "Pie 2")

    def test_similar_sounding_word_without_glossary(self):
        self.assertEqual(_apply_correction("橋を使う", "橋→箸", "", True), "箸を使う")
        self.assertEqual(_apply_correction("駅に行かない", "行かない→行く", "行く", True), "駅に行かない")
        self.assertEqual(_apply_correction("大事な話", "大事→だいじ", "", True), "大事な話")
        self.assertEqual(_apply_correction("コーヒー", "コーヒー→こひ", "", True), "コーヒー")
        self.assertEqual(_apply_correction("きらねえ", "きらねえ→いらねえ", "", True), "いらねえ")

    def test_count_is_kept_even_when_model_copies_context(self):
        counts = timed("1,2,3,4", 0, 1)
        self.assertEqual(self.translator.translate([counts])[0]["translated_text"], counts["text"])
        self.assertEqual(self.model.messages, [])
        results = self.translator.translate([counts, timed("next", 1, 2)], context_window=3)
        self.assertEqual(results[0]["translated_text"], counts["text"])
        second = json.loads(self.model.messages[-1][1]["content"])
        self.assertEqual(second["初译"]["1"], counts["text"])

    def test_unresolved_error_retries_isolated_line(self):
        def answer(value):
            return {"choices": [{"message": {"content": value}}]}

        with patch.object(
            self.model,
            "create_chat_completion",
            side_effect=[
                answer('{"1":"没有の","2":"走吧"}'),
                answer('{"1":"没有の","2":"走吧"}'),
                answer("什么也没有"),
            ],
        ) as calls:
            result = self.translator.translate(
                [timed("何もない", 0, 1), timed("行こう", 1, 2)], context_window=5
            )
        self.assertEqual(result[0]["translated_text"], "什么也没有")
        self.assertNotIn("行こう", calls.call_args.kwargs["messages"][1]["content"])
        self.assertTrue(translation_issues("短句", "抄写了上文" * 15, "中文"))

    def test_invalid_response_retries_without_shifting_timestamps(self):
        with patch.object(
            self.model,
            "create_chat_completion",
            side_effect=[
                {"choices": [{"message": {"content": '{"1":"截断"}'}, "finish_reason": "length"}]},
                {"choices": [{"message": {"content": "完成"}}]},
            ],
        ):
            result = self.translator.translate([timed("test", 2, 3)], review=False)
        self.assertEqual(
            result[0], {"start": 2, "end": 3, "original_text": "test", "translated_text": "完成"}
        )

    def test_blocks_respect_gaps_and_original_phrase(self):
        for line in self.segments[2:4]:
            line["group"] = 1
        self.assertEqual(list(blocks(self.segments, 2)), [(0, 2), (2, 5), (5, 6)])
        self.segments[4]["start"] = 10
        self.assertEqual(list(blocks(self.segments, 10)), [(0, 4), (4, 6)])

    def test_reject_bad_ids_and_retry_without_dropping_lines(self):
        real = self.model.create_chat_completion
        calls = []

        def fake(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                return {"choices": [{"message": {"content": '{"1":"a","1":"b","3":"c"}'}}]}
            return real(**kwargs)

        with patch.object(self.model, "create_chat_completion", side_effect=fake):
            out = self.translator.translate(self.segments[:3], context_window=4, review=False)
        self.assertEqual([x["translated_text"] for x in out], ["测试译文 line" + str(i) for i in range(3)])
        self.assertEqual(len(calls), 3)

    def test_reviewer_repair_and_marker_filter(self):
        with patch.object(
            self.model,
            "create_chat_completion",
            side_effect=[
                {"choices": [{"message": {"content": '{"1":"错误の","2":"正确"}'}}]},
                {"choices": [{"message": {"content": '{"1":"修复","2":"= 正确"}'}}]},
            ],
        ) as calls:
            out = self.translator.translate(self.segments[:2], context_window=2)
        self.assertEqual([x["translated_text"] for x in out], ["修复", "正确"])
        second = json.loads(calls.call_args.kwargs["messages"][1]["content"])
        self.assertEqual(second["需重点检查"]["1"], ["残留日文假名"])
        self.assertTrue(translation_issues("それしかいらない", "我什么都不要了", "中文"))
        self.assertFalse(translation_issues("しかし彼はいない", "可是他不在", "中文"))
        self.assertFalse(translation_issues("しかたがない", "没办法", "中文"))
        self.assertTrue(translation_issues("一度", "一次一次一次", "中文"))
        self.assertFalse(translation_issues("走れ走れ走れ", "快跑快跑快跑", "中文"))

    def test_basic_translation_bypasses_local_llm(self):
        with patch("core.translator._BASIC_MODEL", return_value=[{"translation_text": "你好"}]):
            result = self.translator.translate(
                [timed("hello", 0, 1)], style="基础机翻", context_window=3, correct_source=True
            )
        self.assertEqual(result[0]["translated_text"], "你好")
        self.assertFalse(self.model.messages)

    def test_translated_glossary_meaning_is_not_source_evidence(self):
        with patch.object(
            self.model,
            "create_chat_completion",
            return_value={"choices": [{"message": {"content": '{"1":"明日→昨天"}'}}]},
        ):
            lines = self.translator.prepare_segments([timed("明日だ", 0, 1)], 2, True, "昨日=昨天")
        self.assertEqual(lines[0]["text"], "明日だ")


class ExportTests(unittest.TestCase):
    def test_lrc_rollover_and_bilingual_newlines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "test.lrc")
            SubtitleGenerator().generate_lrc(
                [{"start": 59.999, "main_text": "两行\n译文", "sub_text": "source"}], path
            )
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines, ["[01:00.00]两行 译文", "[01:00.00]source"])

    def test_all_video_formats_use_the_same_timeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            gen = SubtitleGenerator()
            segments = [{"start": 89.3, "end": 94.8, "main_text": "N", "sub_text": "歌"}]
            for fmt in ("ass", "srt", "vtt"):
                path = str(Path(tmp, "test." + fmt))
                args = (20, 16, "#FFFFFF", "#000000", "默认风格") if fmt == "ass" else ()
                getattr(gen, "generate_" + fmt)(segments, path, *args)
                line = pysubs2.load(path)[0]
                self.assertEqual((line.start, line.end), (89300, 94800))
                self.assertEqual(line.plaintext, "N\n歌")


if __name__ == "__main__":
    unittest.main()
