"""Whisper 听写、时间戳和人声空档复听。"""

import logging
import re
from contextlib import contextmanager
from importlib import import_module
from threading import get_ident
from types import SimpleNamespace

import numpy as np
import torch
import whisper

from .translation_blocks import source_terms

logger = logging.getLogger(__name__)


@contextmanager
def _whisper_progress(progress):
    """从 Whisper 自带的帧计数读取进度，保留其原有的连续解码和词时间戳。"""
    if progress is None:
        yield
        return
    module = import_module("whisper.transcribe")
    original = getattr(module, "tqdm", None)
    if not hasattr(original, "tqdm"):
        yield
        return
    worker = get_ident()

    @contextmanager
    def frames(total):
        done = 0

        def update(n):
            nonlocal done
            done += n
            progress(min(1.0, max(0, done) / max(1, total)))

        yield SimpleNamespace(update=update)

    def meter(*args, **kwargs):
        if get_ident() == worker and kwargs.get("unit") == "frames":
            return frames(kwargs["total"])
        return original.tqdm(*args, **kwargs)

    # 仅临时替换 transcribe 模块的局部引用，不修改 tqdm 包或控制台输出。
    module.tqdm = SimpleNamespace(tqdm=meter)
    try:
        yield
    finally:
        module.tqdm = original


def vocal_gaps(audio, segments, rate=16000):
    """只在长空档内寻找活跃的人声区间，静音不送去补识别。"""
    frame = rate // 10
    n = len(audio) // frame
    if not n:
        return
    rms = np.sqrt((audio[: n * frame].reshape(n, frame) ** 2).mean(axis=1))
    voiced = rms > max(0.008, float(np.percentile(rms, 90)) * 0.09)
    end = 0
    for s in [*segments, {"start": len(audio) / rate, "end": len(audio) / rate, "text": "end"}]:
        if not re.search(r"\w", s["text"]):
            continue
        start = round(s["start"] * rate)
        if start - end >= 5 * rate:
            active = np.flatnonzero(voiced[end // frame : start // frame]) + end // frame
            for group in np.split(active, np.flatnonzero(np.diff(active) > 22) + 1):
                if len(group) >= 10:
                    left = max(end, (int(group[0]) - 2) * frame)
                    right = min(start, (int(group[-1]) + 3) * frame)
                    # 复听长区间时选弱音处切窗，避免错听的一段影响整个空档。
                    while right - left > 24 * rate:
                        search = left // frame + 150
                        cut = (search + int(np.argmin(rms[search : search + 70]))) * frame
                        yield left, cut
                        left = cut
                    if right > left:
                        yield left, right
        end = max(end, round(s["end"] * rate))


def recover_vocals(model, audio, result, options, progress=None):
    """补识别只写入未覆盖区间，局部词时间还原成整首歌的绝对时间。"""
    rate = whisper.audio.SAMPLE_RATE
    # 整段的识别分数很低且每个词置信度都接近零时，把它视为空档重听。
    segments = [
        seg
        for seg in result["segments"]
        if not (
            seg.get("avg_logprob", 0) < -1.5
            and seg.get("words")
            and max(word.get("probability", 1) for word in seg["words"]) < 0.08
        )
    ]
    extra = []
    gaps = list(vocal_gaps(audio, segments, rate))
    for i, (a, b) in enumerate(gaps):
        logger.info("复听人声空档 %.2f–%.2f 秒", a / rate, b / rate)
        retry = options.copy()
        if b - a < 3 * rate:
            retry.pop("initial_prompt", None)
            retry.pop("carry_initial_prompt", None)
        patch = model.transcribe(audio[a:b], **retry, language=result["language"], temperature=0)
        if progress:
            progress((i + 1) / len(gaps))
        for line in patch["segments"]:
            if (
                not line["text"].strip()
                or line.get("avg_logprob", 0) < -1.0
                or line.get("compression_ratio", 0) > 2.4
            ):
                continue

            def offset(item):
                return {
                    **item,
                    "start": round(item["start"] + a / rate, 3),
                    "end": round(min(b / rate, item["end"] + a / rate), 3),
                }

            fixed = offset(line)
            fixed["words"] = [offset(w) for w in line.get("words", []) if w["start"] < (b - a) / rate]
            if fixed["end"] > fixed["start"]:
                extra.append(fixed)
    return sorted(segments + extra, key=lambda line: line["start"])


class SpeechRecognizer:
    """基于 OpenAI Whisper 的高精度语音识别引擎"""

    def __init__(self, model_size="small", models_dir="models/whisper"):
        self.model_size = model_size
        self.models_dir = models_dir
        required_gb = {"tiny": 1, "base": 1, "small": 2, "medium": 4}.get(model_size, 6)
        use_gpu = torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= required_gb * 1024**3
        self.device = "cuda" if use_gpu else "cpu"
        logger.info("加载 Whisper %s · %s", self.model_size, self.device)
        self.model = whisper.load_model(self.model_size, device=self.device, download_root=self.models_dir)

    def transcribe(self, audio_path, task="transcribe", initial_prompt="", vocals=False, progress=None):
        """
        对音频文件进行转录，支持外部词汇表注入
        task: 'transcribe' (保持原语言) 或 'translate' (直接翻译为英语)
        initial_prompt: 注入专有名词/易错词，引导 Whisper 纠正同音词错误
        """
        use_fp16 = self.device == "cuda"

        transcribe_kwargs = {
            "fp16": use_fp16,
            "task": task,
            "word_timestamps": True,
            "condition_on_previous_text": False,
        }

        if initial_prompt and initial_prompt.strip():
            # 词表允许写“原词=解释”。听写只接收左边的原词，译注只送到翻译阶段。
            prompt = source_terms(initial_prompt)
            transcribe_kwargs["initial_prompt"] = prompt
            if vocals:
                transcribe_kwargs["carry_initial_prompt"] = True

        threads = torch.get_num_threads()
        try:
            if self.device == "cpu":
                torch.set_num_threads(min(threads, 8))
            audio = whisper.load_audio(audio_path) if vocals else audio_path
            share = 0.9 if vocals else 1.0
            report = (lambda x: progress(share * x)) if progress else None
            with _whisper_progress(report):
                result = self.model.transcribe(audio, **transcribe_kwargs)
            if vocals:
                if progress:
                    progress(share)
                result["segments"] = recover_vocals(
                    self.model,
                    audio,
                    result,
                    transcribe_kwargs,
                    progress=(lambda x: progress(share + (1 - share) * x)) if progress else None,
                )
            if progress:
                progress(1.0)
        finally:
            if self.device == "cpu":
                torch.set_num_threads(threads)

        segments = result["segments"]
        logger.info("识别完成，共 %d 个片段", len(segments))
        return segments
