import unittest
from importlib import import_module
from unittest.mock import Mock, patch

from core.progress import SubtitleProgress
from core.speech_recognizer import _whisper_progress
from core.translation_blocks import process_blocks
from core.translator import SubtitleTranslator


class ProgressTests(unittest.TestCase):
    def test_one_fifth_advances_one_fifth_of_translation(self):
        updates = []
        p = SubtitleProgress(["中文", "英文"], True, True, True, lambda f, name: updates.append((f, name)))
        p.update("中文翻译", 0, 5)
        p.update("中文翻译", 1, 5)
        p.update("中文翻译", 0, 5)
        p.update("中文翻译", 5, 5)
        p.update("中文复核", 0, 5)
        p.update("英文翻译", 1, 5)
        p.update("导出", 1, 1)
        values = [value for value, _ in updates]
        self.assertEqual(values, sorted(values))
        self.assertAlmostEqual(values[1] - values[0], (values[3] - values[0]) / 5)
        self.assertEqual(updates[1][1], "中文翻译 1/5")
        self.assertAlmostEqual(values[3], values[4])
        self.assertLess(values[-1], 1)

    def test_inactive_phases_do_not_reserve_progress(self):
        p = SubtitleProgress([], False, False, False, Mock())
        self.assertEqual(list(p.ranges), ["音频", "听写", "切分", "导出"])
        p = SubtitleProgress(["中文"], False, False, False, Mock())
        self.assertEqual(list(p.ranges), ["音频", "听写", "切分", "中文翻译", "导出"])
        self.assertAlmostEqual(sum(width for _, width in p.ranges.values()), 1)

    def test_progress_arrives_during_json_stream(self):
        observed = []
        model = Mock()
        model.n_ctx.return_value = 2048
        model.tokenize.return_value = []
        rows = [dict(text="phrase", start=i, end=i + 1) for i in range(5)]

        def stream():
            for i in range(5):
                self.assertEqual(observed[-1], (i, 5))
                delta = ("{" if not i else ",") + f'"{i + 1}":"听到，声音{i}"'
                yield {"choices": [{"delta": {"content": delta}}]}
            yield {"choices": [{"delta": {"content": "}"}, "finish_reason": "stop"}]}

        model.create_chat_completion.return_value = stream()
        phrases = process_blocks(
            model,
            rows,
            0,
            "",
            "translate",
            span=5,
            on_progress=lambda n, total: observed.append((n, total)),
        )
        self.assertTrue(model.create_chat_completion.call_args.kwargs["stream"])
        self.assertEqual(len(phrases), 5)
        self.assertEqual(observed, [(i, 5) for i in range(6)])

    def test_frame_feedback_restored_on_stop(self):
        module = import_module("whisper.transcribe")
        original = module.tqdm
        values = []
        with self.assertRaises(InterruptedError):
            with _whisper_progress(values.append):
                with module.tqdm.tqdm(total=500, unit="frames", disable=True) as bar:
                    bar.update(100)
                    bar.update(150)
                    raise InterruptedError
        self.assertIs(module.tqdm, original)
        self.assertEqual(values, [0.2, 0.5])

    def test_basic_translation_reports_completed_batches(self):
        model = Mock(side_effect=lambda batch, **kw: [{"translation_text": s} for s in batch])
        rows = [dict(text="hello", start=i, end=i + 1) for i in range(5)]
        updates = []
        with patch("core.translator._BASIC_MODEL", model):
            SubtitleTranslator().translate_prepared(
                rows, "中文", "基础机翻", on_progress=lambda *a: updates.append(a)
            )
        self.assertEqual(updates, [("翻译", i, 5) for i in range(1, 6)])
