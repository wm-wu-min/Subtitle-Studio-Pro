"""人声分离与局部复听的离线回归测试，不加载模型权重。"""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from core import vocals
from core.speech_recognizer import SpeechRecognizer, recover_vocals, vocal_gaps


class VocalTests(unittest.TestCase):
    def test_corrupt_cache_is_not_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp, "demucs")
            repo.mkdir()
            (repo / vocals.WEIGHTS).write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "校验失败"):
                vocals._model_dir(tmp)

    @patch("core.vocals._model_dir")
    @patch("core.vocals.subprocess")
    @patch("core.vocals._separate")
    @patch("core.vocals.torch.cuda")
    def test_gpu_oom_retries_on_cpu(self, cuda, separate, commands, _repo):
        cuda.OutOfMemoryError = torch.OutOfMemoryError
        cuda.is_available.return_value = True
        cuda.mem_get_info.return_value = (4 * 1024**3, 8 * 1024**3)
        commands.check_output.return_value = np.ones((100, 2), dtype="<f4").tobytes()
        separate.side_effect = [
            torch.OutOfMemoryError(),
            {"vocals": torch.linspace(0, 1, 100).repeat(2, 1)},
        ]
        previous = torch.get_num_threads()
        vocals.extract_vocals("song", "voice.wav", "models")
        self.assertEqual([c.args[2] for c in separate.call_args_list], ["cuda", "cpu"])
        self.assertEqual(separate.call_args.args[0].shape, (2, 100))
        self.assertEqual(torch.get_num_threads(), previous)
        self.assertIn("16000", commands.run.call_args.args[0])
        self.assertEqual(len(commands.run.call_args.kwargs["input"]), 400)

    def test_silence_and_recognized_intervals_are_not_retried(self):
        audio = np.zeros(16000 * 11, dtype=np.float32)
        self.assertEqual(list(vocal_gaps(audio, [])), [])
        audio[32000:64000] = 0.1
        self.assertEqual(list(vocal_gaps(audio, [{"start": 2, "end": 4, "text": "hello"}])), [])

    def test_retry_restores_absolute_times_and_rejects_low_confidence(self):
        audio = np.zeros(16000 * 12, dtype=np.float32)
        audio[16000 * 5 : 16000 * 7] = 0.1
        before = {"start": 0, "end": 2, "text": "before"}
        after = {"start": 10, "end": 12, "text": "after"}
        bad = {"start": 4, "end": 8, "text": "noise", "avg_logprob": -1.9, "words": [{"probability": 0.03}]}
        result = {"language": "ja", "segments": [before, bad, after]}
        model = Mock()
        model.transcribe.return_value = {
            "segments": [
                {
                    "start": 0.2,
                    "end": 2.2,
                    "text": "声",
                    "words": [{"word": "声", "start": 0.4, "end": 2.1}],
                },
                {"start": 2.2, "end": 2.4, "text": "noise", "avg_logprob": -1.3},
            ]
        }
        lines = recover_vocals(
            model, audio, result, {"initial_prompt": "prompt", "carry_initial_prompt": True}
        )
        self.assertEqual([line["text"] for line in lines], ["before", "声", "after"])
        self.assertEqual((lines[1]["start"], lines[1]["end"]), (5.0, 7.0))
        self.assertEqual(lines[1]["words"], [{"word": "声", "start": 5.2, "end": 6.9}])
        self.assertEqual(model.transcribe.call_args.kwargs, {"language": "ja", "temperature": 0})

    @patch("core.speech_recognizer.whisper.load_audio", return_value=np.zeros(16000))
    def test_transcription_receives_only_source_terms(self, _load_audio):
        recognizer = SpeechRecognizer.__new__(SpeechRecognizer)
        recognizer.device = "cpu"
        recognizer.model = Mock()
        recognizer.model.transcribe.return_value = {"language": "ja", "segments": []}
        recognizer.transcribe("test.wav", initial_prompt="音楽=音乐、曲＝歌曲,大阪", vocals=True)
        self.assertEqual(recognizer.model.transcribe.call_args.kwargs["initial_prompt"], "音楽、曲,大阪")
        self.assertTrue(recognizer.model.transcribe.call_args.kwargs["carry_initial_prompt"])
        recognizer.transcribe("talk.wav")
        self.assertNotIn("carry_initial_prompt", recognizer.model.transcribe.call_args.kwargs)
        self.assertEqual(recognizer.model.transcribe.call_args.args[0], "talk.wav")
