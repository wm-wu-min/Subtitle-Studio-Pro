"""任务执行层。与窗口和 Tk 变量解耦，每次只让一个模型执行推理。"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from queue import SimpleQueue
from tempfile import TemporaryDirectory
from threading import Event

from .audio_extractor import AudioExtractor, use_lrc_vocals
from .audio_tracks import SOURCE_TRACKS, export_tracks
from .config import MODELS, WORKSPACE, Preferences
from .jobs import ORIGINAL, SEPARATE, SINGLE, STYLES, Job, SubtitleOptions
from .progress import SubtitleProgress
from .translator import SubtitleTranslator, release_translation_models

Report = Callable[[float, str], None]
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Update:
    index: int
    fraction: float
    label: str
    result: Path | None = None
    failed: bool = False


def process_batch(
    jobs: dict[int, Job],
    output: Path,
    prefs: Preferences,
    stop: Event,
    messages: SimpleQueue[Update | None],
) -> None:
    """串行队列。None 表示工作线程完成清理，可以安全地开始下一批任务。"""
    try:
        for index, job in jobs.items():
            if stop.is_set():
                break

            def report(value: float, label: str, current=index):
                if stop.is_set():
                    raise InterruptedError
                messages.put(Update(current, min(value, 0.999), label))

            try:
                report(0, "准备处理")
                job.options.validate()
                output.mkdir(parents=True, exist_ok=True)
                if job.options.mode == SEPARATE:
                    result = _separate(job, output, report)
                else:
                    result = _subtitles(job, output, prefs, report)
            except InterruptedError:
                break
            except Exception as exc:
                logger.exception("处理失败 %s", job.path.name)
                message = str(exc) if isinstance(exc, (ValueError, OSError)) else "处理失败，请查看运行日志"
                messages.put(Update(index, 0, message, failed=True))
            else:
                logger.info("任务完成 %s", result.name)
                messages.put(Update(index, 1, "已完成", result=result))
    finally:
        messages.put(None)


def _separate(job: Job, output: Path, report: Report) -> Path:
    tracks = job.options.tracks
    source = tracks.mode == SOURCE_TRACKS
    if not source and not tracks.cpu_only:
        release_translation_models()
    stage = "提取内置音轨" if source else "准备分轨"

    def show_stage(name: str) -> None:
        nonlocal stage
        stage = name

    return export_tracks(
        job.path,
        output,
        MODELS,
        tracks.mode,
        cpu_only=tracks.cpu_only,
        quality=tracks.quality,
        selected=tracks.selected,
        on_stage=show_stage,
        progress=lambda f: report(f, stage),
    )


def _transcribe(path: Path, prefs: Preferences, vocals: bool, basic: bool, progress: SubtitleProgress):
    from .speech_recognizer import SpeechRecognizer

    def audio_progress(fraction):
        label = "分离人声" if vocals else "提取音频"
        progress.update("音频", fraction, 1, f"{label} {fraction:.0%}")

    def asr_progress(fraction):
        progress.update("听写", fraction, 1, f"Whisper 听写 {fraction:.0%}")

    with TemporaryDirectory(dir=WORKSPACE, prefix="asr-") as tmp:
        audio = str(Path(tmp) / "speech.wav")
        audio_progress(0)
        if vocals:
            from .vocals import extract_vocals

            extract_vocals(str(path), audio, MODELS, audio_progress)
        else:
            AudioExtractor().extract(str(path), audio, progress=audio_progress)

        progress.update("听写", 0, 1, "加载 Whisper 模型")
        folder = MODELS / "whisper"
        folder.mkdir(parents=True, exist_ok=True)
        recognizer = SpeechRecognizer(model_size=prefs.whisper_model.split()[0], models_dir=str(folder))
        try:
            asr_progress(0)
            return recognizer.transcribe(
                audio,
                task="translate" if basic else "transcribe",
                initial_prompt=prefs.whisper_prompt,
                vocals=vocals,
                progress=asr_progress,
            )
        finally:
            # Whisper 和本地翻译模型使用不同的显存分配器。
            uses_cuda = recognizer.device == "cuda"
            del recognizer
            if uses_cuda:
                import torch

                torch.cuda.empty_cache()


def _subtitles(job: Job, output: Path, prefs: Preferences, report: Report) -> Path:
    options = job.options.subtitles
    vocals = use_lrc_vocals(str(job.path), options.extension, prefs.separate_vocals)
    basic = options.style == STYLES[0]
    percent = 0 if basic else prefs.context_percent
    correct = bool(percent and prefs.correct_source)
    review = not basic and prefs.review_translation
    progress = SubtitleProgress(options.languages, vocals, correct, review, report)

    segments = _transcribe(job.path, prefs, vocals, basic, progress)
    progress.update("切分", 0, 1, "按词时间戳切分字幕")
    translator = SubtitleTranslator()
    lines = translator.prepare_segments(
        segments,
        context_percent=percent,
        correct_source=correct,
        glossary=prefs.whisper_prompt,
        on_progress=lambda n, total: progress.update("校对听写", n, total),
    )
    if not lines:
        raise ValueError("未识别到有效字幕，请检查音轨或更换听写模型")

    columns = {ORIGINAL: [line["text"] for line in lines], SINGLE: [""] * len(lines)}
    for language in options.languages:
        progress.update(language + "翻译", 0, len(lines), f"准备{language}翻译")
        translated = translator.translate_prepared(
            lines,
            target_lang=language,
            style=options.style,
            custom_prompt=prefs.custom_prompt,
            context_percent=percent,
            glossary=prefs.whisper_prompt,
            review=review,
            on_progress=lambda stage, n, total, lang=language: progress.update(lang + stage, n, total),
        )
        columns[language] = [row["translated_text"] for row in translated]

    progress.update("导出", 0, 1, f"写入 {options.extension.upper()} 文件")
    rendered = [
        {"start": item["start"], "end": item["end"], "main_text": main, "sub_text": sub}
        for item, main, sub in zip(lines, columns[options.main], columns[options.sub], strict=True)
    ]
    destination = output / f"{job.path.stem}.{options.extension}"
    _write_subtitles(destination, options, rendered)
    return destination


def _write_subtitles(path: Path, options: SubtitleOptions, lines: list[dict]) -> None:
    from .subtitle_generator import SubtitleGenerator

    generator = SubtitleGenerator()
    writers = {"srt": generator.generate_srt, "vtt": generator.generate_vtt, "lrc": generator.generate_lrc}
    with TemporaryDirectory(dir=path.parent, prefix=".subtitle-") as tmp:
        draft = Path(tmp) / path.name
        if options.extension == "ass":
            generator.generate_ass(
                lines,
                str(draft),
                options.main_size,
                options.sub_size,
                options.primary,
                options.outline,
                options.layout,
            )
        else:
            writers[options.extension](lines, str(draft))
        draft.replace(path)
