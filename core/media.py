"""获取队列预览。缩略图通过管道返回，退出时无需清理共享工作目录。"""

import subprocess
from dataclasses import dataclass
from pathlib import Path

from .audio_extractor import AUDIO_EXTENSIONS, media_duration


@dataclass(frozen=True, slots=True)
class MediaInfo:
    description: str
    cover: bytes | None


def inspect_media(path: Path) -> MediaInfo:
    kind = "音频" if path.suffix.lower() in AUDIO_EXTENSIONS else "视频"
    details = [kind, path.suffix[1:].upper()]
    try:
        size = path.stat().st_size
    except OSError:
        return MediaInfo("文件不可用", None)
    duration = media_duration(path)
    if duration > 0:
        mins, secs = divmod(int(duration), 60)
        details.append(f"{mins:02d}:{secs:02d}")
    details.append(f"{size / 1024**2:.1f} MB")
    seek = [] if kind == "音频" else ["-ss", "1"]
    try:
        cover = subprocess.check_output(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                *seek,
                "-i",
                str(path),
                "-map",
                "0:v:0",
                "-frames:v",
                "1",
                "-vf",
                "scale=240:160:force_original_aspect_ratio=increase,crop=240:160",
                "-c:v",
                "mjpeg",
                "-f",
                "image2pipe",
                "pipe:1",
            ],
            stderr=subprocess.DEVNULL,
            timeout=12,
        )
    except (OSError, subprocess.SubprocessError):
        cover = None
    return MediaInfo("   ·   ".join(details), cover)
