"""应用路径、偏好设置与旧版上下文参数的兼容处理。"""

import json
import os
import sys
import tempfile
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

ROOT = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
WORKSPACE = ROOT / "workspace"
INPUT = ROOT / "input"
OUTPUT = ROOT / "output"
SETTINGS = ROOT / "config.json"
WHISPER_MODELS = ("base (极速)", "small (均衡)", "medium (精准)", "large-v3 (极致)")

DEFAULT_CONTEXT = 3
MAX_CONTEXT = 10
DEFAULT_PERCENT = 30


def prepare_environment() -> None:
    for directory in (INPUT, OUTPUT, MODELS / "huggingface", WORKSPACE):
        directory.mkdir(exist_ok=True, parents=True)
    os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + str(ROOT)
    os.environ.setdefault("HF_HOME", str(MODELS / "huggingface"))
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def context_size(value) -> int:
    try:
        return min(MAX_CONTEXT, max(0, int(value)))
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_CONTEXT


def context_percentage(value) -> int:
    try:
        return min(100, max(0, round(float(value))))
    except (TypeError, ValueError, OverflowError):
        return DEFAULT_PERCENT


def configured_percentage(config: dict) -> int:
    if "context_percent" in config:
        return context_percentage(config["context_percent"])
    if not config.get("enable_context", True):
        return 0
    return context_size(config.get("context_window", DEFAULT_CONTEXT)) * 100 // MAX_CONTEXT


@dataclass(frozen=True, slots=True)
class Preferences:
    llm_path: str = ""
    whisper_model: str = WHISPER_MODELS[1]
    whisper_prompt: str = ""
    custom_prompt: str = (
        "你是一个严谨且精通多国文化的字幕组翻译专家。请将以下文本翻译为目标语言，"
        "必须要求信达雅、符合语境。请只输出最终的翻译结果，绝对不要输出拼音、解释或任何多余的标点。"
    )
    context_percent: int = DEFAULT_PERCENT
    correct_source: bool = False
    separate_vocals: bool = True
    review_translation: bool = True
    _extra: dict = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def load(cls, path: Path = SETTINGS) -> "Preferences":
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return cls()
        if not isinstance(data, dict):
            return cls()
        data["context_percent"] = configured_percentage(data)
        data.pop("context_window", None)
        data.pop("enable_context", None)
        defaults = cls()
        known = {}
        for item in fields(cls):
            key = item.name
            if key.startswith("_"):
                continue
            default = getattr(defaults, key)
            value = data.pop(key, default)
            known[key] = value if isinstance(value, type(default)) else default
        return cls(**known, _extra=data)

    def save(self, path: Path = SETTINGS) -> None:
        # 保留旧版附加字段。写完整后再替换，避免中途退出留下半份配置。
        values = asdict(self)
        extra = values.pop("_extra")
        payload = {**extra, **values, "enable_context": self.context_percent > 0}
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            draft = Path(tmp) / path.name
            draft.write_text(json.dumps(payload, ensure_ascii=False, indent=4), encoding="utf-8")
            draft.replace(path)
