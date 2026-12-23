"""独立分轨任务。直接提取内置音轨时只需 FFmpeg。"""

import json
import subprocess
import tempfile
from pathlib import Path

from .audio_extractor import run_ffmpeg

TWO_STEMS = "人声 + 伴奏（2 轨）"
FOUR_STEMS = "人声 + 鼓 + 贝斯 + 其他（4 轨）"
SIX_STEMS = "单独提取吉他和钢琴（6 轨）"
TEN_STEMS = "细分人声和鼓组（10 轨）"
CUSTOM_STEMS = "自定义分轨（选 1 至 10 轨）"
SOURCE_TRACKS = "提取文件自带的所有音轨"
TRACK_MODES = (TWO_STEMS, FOUR_STEMS, SIX_STEMS, TEN_STEMS, CUSTOM_STEMS, SOURCE_TRACKS)

FAST, STANDARD, HIGH = "快速", "标准", "高质量"
QUALITIES = (FAST, STANDARD, HIGH)
TEN_LABELS = {
    "lead": "主唱",
    "backing": "和声",
    "guitar": "吉他",
    "piano": "钢琴",
    "bass": "贝斯",
    "kick": "底鼓",
    "snare": "军鼓",
    "toms": "通鼓",
    "cymbals": "镲片",
    "other": "其他",
}
LABELS = {"vocals": "人声", "accompaniment": "伴奏", "drums": "鼓", **TEN_LABELS}
PRESETS = {
    TWO_STEMS: ("vocals", "accompaniment"),
    FOUR_STEMS: ("vocals", "drums", "bass", "other"),
    SIX_STEMS: ("vocals", "drums", "guitar", "piano", "bass", "other"),
    TEN_STEMS: tuple(TEN_LABELS),
}


def resolve_selection(mode, selected=None):
    if mode == CUSTOM_STEMS:
        requested = set(selected or ())
        if not requested:
            raise ValueError("自定义分轨请至少勾选一轨")
        if requested.difference(TEN_LABELS):
            raise ValueError("包含不支持的自定义音轨")
        return tuple(key for key in TEN_LABELS if key in requested)
    if mode not in PRESETS:
        raise ValueError("未知分轨方式")
    return PRESETS[mode]


def _extract_streams(media_path, directory, progress):
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=index:format=duration",
                "-of",
                "json",
                str(media_path),
            ]
        )
    )
    streams = info.get("streams", [])
    if not streams:
        raise ValueError("文件没有可导出的音轨")
    duration = info.get("format", {}).get("duration")
    seconds = float(duration) if duration and duration != "N/A" else 0
    command = ["ffmpeg", "-nostdin", "-v", "error", "-n", "-i", str(media_path)]
    for i, stream in enumerate(streams, 1):
        command.extend(
            [
                "-map",
                f"0:{stream['index']}",
                "-c:a",
                "pcm_s24le",
                "-rf64",
                "auto",
                str(directory / f"音轨 {i:02d}.wav"),
            ]
        )
    run_ffmpeg(command, seconds, progress)


def export_tracks(
    media_path,
    output_dir,
    models_dir,
    mode,
    cpu_only=False,
    progress=None,
    *,
    selected=None,
    quality=STANDARD,
    on_stage=None,
):
    """成功后才将完整的结果目录显示为成品，同名目录保留并自动加序号。"""
    if mode != SOURCE_TRACKS:
        selected = resolve_selection(mode, selected)
        if quality not in QUALITIES:
            raise ValueError("未知分离质量")
    if progress:
        progress(0)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output, prefix=".separating-") as tmp:
        folder = Path(tmp) / "tracks"
        folder.mkdir()
        if mode == SOURCE_TRACKS:
            _extract_streams(media_path, folder, progress)
        else:
            from .vocals import export_stems

            export_stems(
                media_path,
                folder,
                models_dir,
                mode=mode,
                selected=selected,
                cpu_only=cpu_only,
                progress=progress,
                quality=quality,
                on_stage=on_stage,
            )
        if progress:
            progress(1)
        name = Path(media_path).stem + ".音轨"
        dest = output / name
        number = 1
        while dest.exists():
            number += 1
            dest = output / f"{name} ({number})"
        return folder.rename(dest)
