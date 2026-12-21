import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pysubs2

from core.segmentation import split_segments, _width
from core.subtitle_generator import SubtitleGenerator
from core.translator import SubtitleTranslator, _apply_correction, context_size


def timed(text, start, end, *words):
    return {"text": text, "start": start, "end": end,
            "words": [{"word": word, "start": a, "end": b} for word, a, b in words]}


class SegmentationTests(unittest.TestCase):
    def test_lyric_phrase_start_after_short_pause(self):
        first = timed("夜空に光る星を追う 町の明かりを抜けて", 86, 91,
                      ("夜空に光る", 86.84, 87.8), ("星を追う", 87.8, 89.08),
                      (" 町の明かりを", 89.30, 90.4), ("抜けて", 90.4, 91))
        second = timed("もう一度風を感じて 歩き出した二人", 91, 96,
                       ("もう一度風を感じて", 91, 93.42), (" 歩き出した二人", 93.64, 95.42))
        lines = split_segments([first, second])
        self.assertEqual([(s["start"], s["end"]) for s in lines],
                         [(86.84, 89.08), (89.30, 91), (91, 93.42), (93.64, 95.42)])
        self.assertEqual([s["text"] for s in lines], ["夜空に光る星を追う", "町の明かりを抜けて", "もう一度風を感じて", "歩き出した二人"])

    def test_pause_and_short_tail_stay_separate(self):
        lines = split_segments([timed("earlier", 1, 2),
                                timed("wait here", 2, 8, ("wait", 2.3, 4), ("here", 6.8, 7.5))])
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
        self.assertEqual([(x["text"], x["start"], x["end"]) for x in lines],
                         [("one two", 1.2, 5.1), ("three four", 5.1, 10)])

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
        reply = "Get Hub→GitHub" if "校对" in messages[0]["content"] else "测试译文"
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
        results = self.translator.translate(self.segments, context_window=2)
        prompts = [m[1]["content"] for m in self.model.messages]
        self.assertEqual(prompts[0], "【后文】\nline1\nline2\n\n【当前句】\nline0")
        self.assertEqual(prompts[2], "【前文】\nline0\nline1\n\n【后文】\nline3\nline4\n\n【当前句】\nline2")
        self.assertEqual(prompts[-1], "【前文】\nline3\nline4\n\n【当前句】\nline5")
        self.assertEqual([x["original_text"] for x in results], [x["text"] for x in self.segments])

    def test_disabled_context_and_legacy_flag(self):
        self.translator.translate(self.segments, context_window=0, correct_source=True)
        self.assertEqual(len(self.model.messages), 6)
        self.assertEqual(self.model.messages[2][1]["content"], "【当前句】\nline2")
        self.translator.translate(self.segments, enable_context=True)
        self.assertIn("line3", self.model.messages[6][1]["content"])
        self.assertNotIn("line4", self.model.messages[6][1]["content"])
        self.assertEqual([context_size(v) for v in [-1, 5, 20, None]], [0, 5, 10, 3])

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
        self.assertEqual(len(self.model.messages), 6)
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

    def test_basic_translation_bypasses_local_llm(self):
        with patch("core.translator._BASIC_MODEL", return_value=[{"translation_text": "你好"}]):
            result = self.translator.translate([timed("hello", 0, 1)], style="基础机翻", context_window=3, correct_source=True)
        self.assertEqual(result[0]["translated_text"], "你好")
        self.assertFalse(self.model.messages)


class ExportTests(unittest.TestCase):
    def test_lrc_rollover_and_bilingual_newlines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "test.lrc")
            SubtitleGenerator().generate_lrc([{"start": 59.999, "main_text": "两行\n译文", "sub_text": "source"}], path)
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
