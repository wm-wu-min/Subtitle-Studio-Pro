"""与界面无关的任务快照，工作线程只接收普通 Python 数据。"""

from dataclasses import dataclass, field
from pathlib import Path

from .audio_tracks import (
    CUSTOM_STEMS,
    PRESETS,
    SOURCE_TRACKS,
    STANDARD,
    TEN_LABELS,
    TWO_STEMS,
    resolve_selection,
)

SUBTITLES = "字幕翻译"
SEPARATE = "分离音轨"
ORIGINAL = "源语言"
SINGLE = "无(单语)"
LANGUAGES = (
    ORIGINAL,
    "中文",
    "英文",
    "日文",
    "韩文",
    "法文",
    "德文",
    "西班牙文",
    "葡萄牙文",
    "俄文",
    "意大利文",
    "阿拉伯文",
    "泰文",
    "越南文",
    "印地文",
    "印尼文",
)
FORMATS = ("ASS (高级排版)", "SRT (通用文本)", "VTT (Web通用)", "LRC (音乐歌词)")
STYLES = ("基础机翻 (快)", "自然口语 (推荐)", "诗意歌词 (感性)", "理工科专业 (严谨)", "自定义 (高级)")
LAYOUTS = ("默认风格", "Netflix 质感", "Bilibili 双语", "高亮大字")


@dataclass(frozen=True, slots=True)
class SubtitleOptions:
    format: str = FORMATS[0]
    style: str = STYLES[1]
    main: str = "中文"
    sub: str = "英文"
    layout: str = LAYOUTS[0]
    main_size: str = "22"
    sub_size: str = "14"
    primary: str = "#FFFFFF"
    outline: str = "#000000"

    @property
    def extension(self) -> str:
        return self.format.split()[0].lower()

    @property
    def languages(self) -> list[str]:
        targets = (lang for lang in (self.main, self.sub) if lang not in (ORIGINAL, SINGLE))
        return list(dict.fromkeys(targets))

    def validate(self) -> None:
        if self.extension == "ass":
            for size in (self.main_size, self.sub_size):
                if not size.isdecimal() or int(size) <= 0:
                    raise ValueError("ASS 字号请输入正整数")


@dataclass(frozen=True, slots=True)
class TrackOptions:
    mode: str = TWO_STEMS
    quality: str = STANDARD
    cpu_only: bool = False
    selected: tuple[str, ...] = tuple(TEN_LABELS)

    @property
    def summary(self) -> str:
        if self.mode == SOURCE_TRACKS:
            return "内置音轨"
        total = len(self.selected) if self.mode == CUSTOM_STEMS else len(PRESETS[self.mode])
        return f"{total} 轨 · {self.quality}"


@dataclass(frozen=True, slots=True)
class TaskOptions:
    mode: str = SUBTITLES
    subtitles: SubtitleOptions = field(default_factory=SubtitleOptions)
    tracks: TrackOptions = field(default_factory=TrackOptions)

    @property
    def summary(self) -> str:
        if self.mode == SEPARATE:
            return self.tracks.summary
        return f"字幕 · {self.subtitles.extension.upper()}"

    def validate(self) -> None:
        if self.mode == SUBTITLES:
            self.subtitles.validate()
        elif self.tracks.mode != SOURCE_TRACKS:
            resolve_selection(self.tracks.mode, self.tracks.selected)


@dataclass(frozen=True, slots=True)
class Job:
    path: Path
    options: TaskOptions
