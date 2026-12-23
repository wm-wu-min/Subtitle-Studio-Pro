import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from core.audio_extractor import use_lrc_vocals
from core.audio_tracks import FOUR_STEMS, SOURCE_TRACKS, TWO_STEMS, export_tracks


class TrackTests(unittest.TestCase):
    @patch("core.audio_extractor.subprocess.check_output", return_value=b"")
    def test_only_audio_to_lrc_automatically_separates(self, probe):
        for ext in ("srt", "vtt", "ass", "lrc"):
            for video in ("movie.MP4", "movie.mkv", "movie.mov", "movie.avi", "movie.webm"):
                self.assertFalse(use_lrc_vocals(video, ext, True))
        for ext in ("ass", "vtt", "srt"):
            self.assertFalse(use_lrc_vocals("song.mp3", ext, True))
        self.assertFalse(use_lrc_vocals("song.wav", "lrc", False))
        probe.assert_not_called()
        self.assertTrue(use_lrc_vocals("song.M4A", ".LRC", True))
        self.assertIn("V", probe.call_args.args[0])
        probe.return_value = b"0\n"
        self.assertFalse(use_lrc_vocals("movie.m4a", "lrc", True))
        probe.side_effect = OSError
        self.assertFalse(use_lrc_vocals("bad.mp3", "lrc", True))

    def test_stereo_track_sets_and_existing_folder_are_preserved(self):
        stems = {
            k: torch.full((2, 8), v)
            for k, v in (("vocals", 0.2), ("drums", 0.1), ("bass", 0.3), ("other", 0.1))
        }
        saved = {}

        def write(command, input, check):
            path = Path(command[-1])
            path.write_bytes(input)
            saved[path.name] = torch.frombuffer(bytearray(input), dtype=torch.float32)
            self.assertIn("pcm_s24le", command)
            self.assertIn("44100", command)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("core.vocals._separate_tracks", return_value=stems) as sep,
            patch("core.vocals.subprocess.run", side_effect=write),
        ):
            first = export_tracks("sample.flac", tmp, tmp, TWO_STEMS, cpu_only=True)
            self.assertTrue(sep.call_args.args[-1])
            self.assertEqual(set(saved), {"人声.wav", "伴奏.wav"})
            torch.testing.assert_close(saved["伴奏.wav"], torch.full((16,), 0.5))
            second = export_tracks("sample.flac", tmp, tmp, FOUR_STEMS)
            self.assertNotEqual(first, second)
            self.assertTrue((first / "伴奏.wav").exists())
            self.assertEqual(
                {p.name for p in second.iterdir()}, {"人声.wav", "鼓.wav", "贝斯.wav", "其他.wav"}
            )

    def test_stream_extraction_uses_every_audio_index_and_no_ai(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "core.audio_tracks.subprocess.check_output",
                return_value=b'{"streams":[{"index":1},{"index":4}]}',
            ),
            patch("core.audio_tracks.run_ffmpeg") as ff,
            patch("core.vocals._separate_tracks") as ai,
        ):
            export_tracks("movie.mkv", tmp, tmp, SOURCE_TRACKS)
            cmd = ff.call_args.args[0]
            self.assertEqual([cmd[i + 1] for i, arg in enumerate(cmd) if arg == "-map"], ["0:1", "0:4"])
            ai.assert_not_called()

    def test_cancelled_export_does_not_publish_partial_tracks(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("core.vocals.export_stems", side_effect=InterruptedError),
        ):
            with self.assertRaises(InterruptedError):
                export_tracks("sample.wav", tmp, tmp, TWO_STEMS)
            self.assertFalse(list(Path(tmp).iterdir()))
