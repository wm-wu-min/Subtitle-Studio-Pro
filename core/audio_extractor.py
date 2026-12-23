"""从媒体文件提取语音，并限制自动人声分离的使用场景。"""

import logging
import math
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

AUDIO_EXTENSIONS = (".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".aif", ".aiff")
MEDIA_EXTENSIONS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v") + AUDIO_EXTENSIONS


def use_lrc_vocals(media_path, extension, enabled):
    """自动分离只用于音频文件生成 LRC。大写 V 排除专辑封面。"""
    if (
        not enabled
        or extension.lower().lstrip(".") != "lrc"
        or Path(media_path).suffix.lower() not in AUDIO_EXTENSIONS
    ):
        return False
    try:
        video = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "V",
                "-show_entries",
                "stream=index",
                "-of",
                "csv=p=0",
                str(media_path),
            ]
        )
    except (OSError, subprocess.CalledProcessError):
        logger.warning("无法确认文件为纯音频，跳过 Demucs")
        return False
    return not video.strip()


def run_ffmpeg(command, seconds, progress):
    """读取实际输出时间。进度回调请求停止时同步结束子进程。"""
    if not progress:
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return
    command = [command[0], "-progress", "pipe:1", "-stats_period", "0.15", "-nostats", *command[1:]]
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace"
    ) as process:
        try:
            for line in process.stdout:
                if line.startswith("out_time_us="):
                    value = line.partition("=")[2].strip()
                    if seconds > 0 and value.isdigit():
                        progress(min(0.99, int(value) / 1e6 / seconds))
                    else:
                        progress(0)
        except BaseException:
            process.kill()
            raise
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
    progress(1)


def media_duration(path) -> float:
    try:
        seconds = float(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                stderr=subprocess.DEVNULL,
                timeout=12,
            )
        )
        return seconds if math.isfinite(seconds) and seconds > 0 else 0.0
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0


class AudioExtractor:
    """提取 Whisper 使用的 16 kHz 单声道 WAV。"""

    def extract(self, video_path, output_audio_path, progress=None):
        command = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(output_audio_path),
        ]
        seconds = media_duration(video_path) if progress else 0
        try:
            run_ffmpeg(command, seconds, progress)
        except FileNotFoundError as exc:
            raise OSError("未找到 FFmpeg，请检查环境变量") from exc
        return output_audio_path
