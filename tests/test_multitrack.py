import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from core import compute, translator, vocals
from core.audio_tracks import (
    CUSTOM_STEMS,
    FAST,
    FOUR_STEMS,
    HIGH,
    SIX_STEMS,
    STANDARD,
    TEN_LABELS,
    TEN_STEMS,
    export_tracks,
    resolve_selection,
)
from core.stem_models import FINE_TUNED, KARAOKE, SIX, ensure_weight
from core.stem_refinement import split_voices


class MultitrackTests(unittest.TestCase):
    def test_custom_selection_is_validated_before_work_starts(self):
        with tempfile.TemporaryDirectory() as tmp, patch("core.vocals._separate_tracks") as separate:
            for selection in ([], None, ["bass", "unknown"]):
                with self.assertRaises(ValueError):
                    export_tracks("song.flac", tmp, tmp, CUSTOM_STEMS, selected=selection)
            with self.assertRaises(ValueError):
                export_tracks("song.flac", tmp, tmp, TEN_STEMS, quality="invalid")
            separate.assert_not_called()
            self.assertEqual(list(Path(tmp).iterdir()), [])
        self.assertEqual(resolve_selection(CUSTOM_STEMS, ["kick", "lead", "kick"]), ("lead", "kick"))

    def test_presets_and_custom_run_only_requested_stages(self):
        stems = {k: torch.zeros(2, 40) for k in resolve_selection(SIX_STEMS)}

        def refine(keys):
            def split(track, models, overlap, progress, *, device):
                self.assertEqual(overlap, 0.5)
                self.assertEqual(device, "cpu")
                progress(0.5)
                progress(1)
                return {k: torch.zeros_like(track) for k in keys}

            return split

        for mode, selection, voices, drums in [
            (SIX_STEMS, None, False, False),
            (TEN_STEMS, None, True, True),
            (CUSTOM_STEMS, ["guitar", "piano"], False, False),
            (CUSTOM_STEMS, ["backing"], True, False),
            (CUSTOM_STEMS, ["toms", "bass"], False, True),
            (CUSTOM_STEMS, ["lead", "snare"], True, True),
        ]:
            values = []
            with (
                self.subTest(selection=selection, mode=mode),
                tempfile.TemporaryDirectory() as tmp,
                patch("core.vocals._separate_tracks", return_value=stems.copy()) as sep,
                patch("core.vocals.split_voices", side_effect=refine(["lead", "backing"])) as voice,
                patch(
                    "core.vocals.split_drums", side_effect=refine(["kick", "snare", "cymbals", "toms"])
                ) as drum,
                patch("core.vocals._write_tracks") as write,
            ):
                export_tracks(
                    "song.flac",
                    tmp,
                    tmp,
                    mode,
                    quality=HIGH,
                    selected=selection,
                    cpu_only=True,
                    progress=values.append,
                )
                self.assertTrue(sep.call_args.kwargs["six"])
                self.assertEqual(voice.call_count, int(voices))
                self.assertEqual(drum.call_count, int(drums))
                self.assertEqual(tuple(write.call_args.args[0]), resolve_selection(mode, selection))
                self.assertEqual(values, sorted(values))
                self.assertEqual((values[0], values[-1]), (0, 1))
        self.assertEqual(len(set(TEN_LABELS.values())), 10)

    def test_high_quality_loads_fine_tuned_models_in_sequence(self):
        def output(*args, **kwargs):
            return {key: torch.full((2, 40), i + 1.0) for i, key in enumerate(FINE_TUNED)}

        pcm = torch.ones(40, 2).numpy().tobytes()
        with (
            patch("core.vocals.subprocess.check_output", return_value=pcm),
            patch("core.vocals._model_dir"),
            patch("core.vocals._separate", side_effect=output) as run,
        ):
            values = []
            result = vocals._separate_tracks("audio", "models", values.append, True, quality=HIGH)
            self.assertEqual([c.kwargs["name"] for c in run.call_args_list], list(FINE_TUNED.values()))
            self.assertEqual(set(result), set(resolve_selection(FOUR_STEMS)))
            self.assertEqual(values, sorted(values))
            self.assertEqual(values[-1], 1)

    def test_only_failed_refinement_retries_and_progress_does_not_reverse(self):
        stems = {key: torch.zeros(2, 40) for key in resolve_selection(SIX_STEMS)}
        values, devices = [], []

        def voice(track, models, overlap, progress, *, device):
            devices.append(("vocals", device))
            progress(0.7)
            if device == "cuda":
                raise compute.CudaProviderError("CUDA out of memory")
            return {"lead": track}

        def drum(track, models, overlap, progress, *, device):
            devices.append(("drums", device))
            return {"kick": track}

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("core.vocals._separate_tracks", return_value=stems) as base,
            patch("core.compute.torch.cuda.is_available", return_value=True),
            patch("core.compute.torch.cuda.empty_cache"),
            patch("core.compute.free_vram", return_value=4 * 1024**3),
            patch("core.vocals.split_voices", side_effect=voice),
            patch("core.vocals.split_drums", side_effect=drum),
            patch("core.vocals._write_tracks"),
        ):
            export_tracks("song", tmp, tmp, CUSTOM_STEMS, selected=["lead", "kick"], progress=values.append)
        base.assert_called_once()
        self.assertEqual(devices, [("vocals", "cuda"), ("vocals", "cpu"), ("drums", "cuda")])
        self.assertEqual(values, sorted(values))
        self.assertEqual(values[-1], 1)

    @patch("core.vocals._model_dir")
    @patch("core.vocals._separate")
    @patch("core.compute.torch.cuda")
    def test_quality_and_device_limits(self, cuda, run, repo):
        cuda.is_available.return_value = True
        cuda.mem_get_info.return_value = (2 * 1024**3, 8 * 1024**3)
        for quality, overlap, shifts in [(FAST, 0.10, 0), (STANDARD, 0.25, 0), (HIGH, 0.50, 2)]:
            vocals._run_model(None, "models", SIX, False, quality, lambda f: None, None)
            self.assertEqual(run.call_args.args[2], "cpu")
            self.assertEqual(run.call_args.kwargs["shifts"], shifts)
            self.assertEqual(run.call_args.kwargs["overlap"], overlap)
        cuda.reset_mock()
        vocals._run_model(None, "models", SIX, True, HIGH, lambda f: None, None)
        cuda.is_available.assert_not_called()
        cuda.mem_get_info.assert_not_called()

    def test_refinement_cancelled_no_outputs_or_thread_changes(self):
        previous = torch.get_num_threads()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("core.vocals._separate_tracks", return_value={"drums": torch.zeros(2, 10)}),
            patch("core.vocals.split_drums", side_effect=InterruptedError),
        ):
            with self.assertRaises(InterruptedError):
                export_tracks("audio", tmp, tmp, CUSTOM_STEMS, cpu_only=True, selected=["kick"])
            self.assertEqual(list(Path(tmp).iterdir()), [])
        self.assertEqual(previous, torch.get_num_threads())

    @unittest.skipUnless(os.name == "nt", "Windows 显存查询")
    def test_windows_uses_lower_driver_reading_for_same_gpu(self):
        with (
            patch("core.compute.torch.cuda") as cuda,
            patch("core.compute.Path.is_file", return_value=True),
            patch("core.compute.subprocess.check_output", return_value=b"2100\n") as smi,
        ):
            cuda.mem_get_info.return_value = (6 * 1024**3, 8 * 1024**3)
            uuid = "00000000-0000-0000-0000-000000000001"
            cuda.get_device_properties.return_value.uuid = uuid
            self.assertEqual(compute.free_vram(), 2100 * 1024**2)
            self.assertIn("--id=GPU-" + uuid, smi.call_args.args[0])
            smi.side_effect = OSError()
            self.assertEqual(compute.free_vram(), 6 * 1024**3)

    def test_voice_overlap_add_keeps_channels_timing_and_level(self):
        # 用恒等预测检查补边、交叠和最后一个不足整块的片段。
        signal = torch.linspace(-0.4, 0.4, 300123).repeat(2, 1)
        signal[1] *= -0.5
        with (
            patch("core.stem_refinement.ensure_weight"),
            patch("onnxruntime.InferenceSession") as session,
            patch("core.stem_refinement._kara_chunk", side_effect=lambda _, x, w: x) as predict,
        ):
            parts = split_voices(signal, ".", 0.5, lambda f: None)
        self.assertGreater(predict.call_count, 1)
        self.assertEqual(session.call_args.kwargs["providers"], ["CPUExecutionProvider"])
        torch.testing.assert_close(parts["backing"], signal * 1.065)
        torch.testing.assert_close(parts["lead"] + parts["backing"], signal)

    def test_bad_specialist_weights_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp, "demucs")
            folder.mkdir()
            (folder / KARAOKE).write_bytes(b"partial")
            with self.assertRaisesRegex(ValueError, "校验失败"):
                ensure_weight(tmp, KARAOKE)

    def test_cached_translation_models_released_on_mode_change(self):
        model = Mock()
        with (
            patch.object(translator, "_BASIC_MODEL", Mock()),
            patch.object(translator, "_LLM_MODEL", model),
            patch("core.translator.atexit.unregister") as unregister,
        ):
            translator.release_translation_models()
            translator.release_translation_models()
            model.close.assert_called_once()
            unregister.assert_called_once_with(model.close)
            self.assertIsNone(translator._BASIC_MODEL)
            self.assertIsNone(translator._LLM_MODEL)


if __name__ == "__main__":
    unittest.main()
