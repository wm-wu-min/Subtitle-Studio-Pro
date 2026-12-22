import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog, colorchooser
import os
import subprocess
import threading
import tempfile
import json
import shutil
from PIL import Image
import sys
import datetime

from core.audio_extractor import AUDIO_EXTENSIONS, MEDIA_EXTENSIONS, AudioExtractor, use_lrc_vocals
from core.audio_tracks import (
    TRACK_MODES, SOURCE_TRACKS, TWO_STEMS, SIX_STEMS, TEN_STEMS, CUSTOM_STEMS,
    TEN_LABELS, QUALITIES, STANDARD, HIGH, export_tracks,
)
from core.progress import SubtitleProgress
from core.translator import (
    DEFAULT_PERCENT, SubtitleTranslator, configured_percentage, context_percentage, release_translation_models,
)

# ==========================================
# 🌟 原生拖拽支持库检测
# ==========================================
try:
    from tkinterdnd2 import TkinterDnD, DND_FILES

    HAS_DND = True
except ImportError:
    HAS_DND = False
    print("[警告] 未安装 tkinterdnd2，文件拖拽功能已禁用。请运行 pip install tkinterdnd2")

# ==========================================
# 🌟 工程化路径解析与日志拦截
# ==========================================
if getattr(sys, 'frozen', False):
    APPLICATION_PATH = os.path.dirname(sys.executable)
else:
    APPLICATION_PATH = os.path.dirname(os.path.abspath(__file__))

LOG_FILE = os.path.join(APPLICATION_PATH, "error_log.txt")


class StreamToLogger:
    def __init__(self, filename):
        self.filename = filename
        with open(self.filename, 'a', encoding='utf-8') as f:
            f.write(f"\n\n{'=' * 40}\n[程序启动] {datetime.datetime.now()}\n{'=' * 40}\n")

    def write(self, buf):
        try:
            with open(self.filename, 'a', encoding='utf-8') as f:
                f.write(buf)
        except Exception:
            pass

    def flush(self):
        pass


if getattr(sys, 'frozen', False):
    sys.stdout = StreamToLogger(LOG_FILE)
    sys.stderr = sys.stdout

os.environ["PATH"] += os.pathsep + APPLICATION_PATH

INPUT_DIR = os.path.join(APPLICATION_PATH, "input")
OUTPUT_DIR = os.path.join(APPLICATION_PATH, "output")
MODELS_DIR = os.path.join(APPLICATION_PATH, "models")
SETTINGS_FILE = os.path.join(APPLICATION_PATH, "config.json")
WORKSPACE_DIR = os.path.join(APPLICATION_PATH, "workspace")
THUMB_DIR = os.path.join(WORKSPACE_DIR, "thumbnails")

for d in [INPUT_DIR, OUTPUT_DIR, MODELS_DIR, THUMB_DIR]:
    os.makedirs(d, exist_ok=True)

os.environ['HF_HOME'] = os.path.join(MODELS_DIR, "huggingface")
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
os.makedirs(os.environ['HF_HOME'], exist_ok=True)

ctk.set_appearance_mode("Dark")

# ================= 默认配置项 =================
DEFAULT_CONFIG = {
    "llm_path": "",
    "whisper_model": "small (均衡)",
    "whisper_prompt": "",
    "custom_prompt": "你是一个严谨且精通多国文化的字幕组翻译专家。请将以下文本翻译为目标语言，必须要求信达雅、符合语境。请只输出最终的翻译结果，绝对不要输出拼音、解释或任何多余的标点。",
    "context_percent": DEFAULT_PERCENT,
    "correct_source": False,
    "separate_vocals": True,
    "review_translation": True,
}


def load_config():
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                config = json.load(f)
                config["context_percent"] = configured_percentage(config)
                config.pop("context_window", None)
                return {**DEFAULT_CONFIG, **config}
        except Exception:
            pass
    return DEFAULT_CONFIG.copy()


def save_config(config):
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)


# ================= 颜色规范 =================
BG_COLOR, LIST_BG, CARD_COLOR = "#0D0D0D", "#121212", "#1A1A1A"
ACCENT_COLOR, ACCENT_HOVER = "#2196F3", "#1976D2"
STOP_COLOR, STOP_HOVER = "#FF4D4F", "#CF1322"
TEXT_MAIN, TEXT_MUTED = "#E0E0E0", "#808080"

if HAS_DND:
    class CTkDnD(ctk.CTk, TkinterDnD.DnDWrapper):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.TkdndVersion = TkinterDnD._require(self)
else:
    class CTkDnD(ctk.CTk):
        pass


class SettingsWindow(ctk.CTkToplevel):
    def __init__(self, master, config, update_callback):
        super().__init__(master)
        self.title("⚙️ 高级设置中心")
        self.geometry("580x640")
        self.minsize(560, 630)
        self.configure(fg_color=BG_COLOR)
        self.config = config
        self.update_callback = update_callback

        self.transient(master)
        self.grab_set()

        ctk.CTkButton(self, text="保存设置", font=ctk.CTkFont(size=14, weight="bold"), height=40,
                      fg_color=ACCENT_COLOR, hover_color=ACCENT_HOVER, command=self.save).pack(
            side="bottom", pady=(0, 16))
        main_frame = ctk.CTkFrame(self, fg_color=CARD_COLOR, corner_radius=12)
        main_frame.pack(fill="both", expand=True, padx=20, pady=(20, 12))

        ctk.CTkLabel(main_frame, text="系统与 AI 模型全局配置", font=ctk.CTkFont(size=18, weight="bold"),
                     text_color=TEXT_MAIN).pack(pady=(12, 8))

        ctk.CTkLabel(main_frame, text="本地大语言模型 (GGUF) 路径:", font=ctk.CTkFont(size=13),
                     text_color=TEXT_MUTED).pack(anchor="w", padx=20, pady=(0, 5))
        llm_frame = ctk.CTkFrame(main_frame, fg_color="transparent")
        llm_frame.pack(fill="x", padx=20)
        self.entry_llm = ctk.CTkEntry(llm_frame, height=32, fg_color="#2A2A2A", border_width=1, border_color="#3E3E42")
        self.entry_llm.insert(0, self.config.get("llm_path", ""))
        self.entry_llm.pack(side="left", fill="x", expand=True, padx=(0, 10))
        ctk.CTkButton(llm_frame, text="浏览文件", width=70, height=32, fg_color="#333333", hover_color="#444444",
                      command=self.browse_llm).pack(side="right")

        # 🌟 Whisper 专有名词注入框
        ctk.CTkLabel(main_frame, text="参考词表（逗号分隔，可填 原词=译法，听写时只用原词）", font=ctk.CTkFont(size=13),
                     text_color=TEXT_MUTED).pack(anchor="w", padx=20, pady=(12, 5))
        self.entry_whisper_prompt = ctk.CTkEntry(main_frame, height=32, fg_color="#2A2A2A", border_width=1,
                                                 border_color="#3E3E42")
        self.entry_whisper_prompt.insert(0, self.config.get("whisper_prompt", ""))
        self.entry_whisper_prompt.pack(fill="x", padx=20)

        # 🌟 翻译大模型自定义 Prompt
        ctk.CTkLabel(main_frame, text="自定义大模型提示词 (仅当任务中选择“自定义”时生效):", font=ctk.CTkFont(size=13),
                     text_color=TEXT_MUTED).pack(anchor="w", padx=20, pady=(12, 5))
        self.textbox_prompt = ctk.CTkTextbox(main_frame, height=82, fg_color="#2A2A2A", border_width=1,
                                             border_color="#3E3E42", font=ctk.CTkFont(size=13))
        self.textbox_prompt.insert("1.0", self.config.get("custom_prompt", ""))
        self.textbox_prompt.pack(fill="x", padx=20)

        row = ctk.CTkFrame(main_frame, fg_color="transparent")
        row.pack(fill="x", padx=20, pady=(16, 4))
        ctk.CTkLabel(row, text="上下文参考", font=ctk.CTkFont(size=14, weight="bold"),
                     text_color=TEXT_MAIN).pack(side="left")
        self.context_label = ctk.CTkLabel(row, text="", text_color=ACCENT_COLOR,
                                          font=ctk.CTkFont(size=13, weight="bold"))
        self.context_label.pack(side="right")
        self.context_slider = ctk.CTkSlider(main_frame, from_=0, to=100, number_of_steps=100,
                                            progress_color=ACCENT_COLOR, button_color=ACCENT_COLOR,
                                            command=self.update_context_label)
        self.context_slider.pack(fill="x", padx=20, pady=4)
        ctk.CTkLabel(main_frame, text="按整份字幕的段数计算。0% 只看当前句，100% 尽量参考全篇，受模型容量限制。",
                     text_color="#B0B0B0", font=ctk.CTkFont(size=12)).pack(anchor="w", padx=20)
        self.correct_source_var = ctk.BooleanVar(value=self.config.get("correct_source", False))
        self.correct_source_switch = ctk.CTkSwitch(
            main_frame, text="校对听写原文（结合读音、词表和上下文）",
            variable=self.correct_source_var, text_color=TEXT_MAIN, progress_color=ACCENT_COLOR)
        self.correct_source_switch.pack(anchor="w", padx=20, pady=(6, 0))
        self.review_var = ctk.BooleanVar(value=self.config.get("review_translation", True))
        ctk.CTkSwitch(main_frame, text="复核译文（检查语义、漏译、重复和残留原文）",
                      variable=self.review_var, text_color=TEXT_MAIN, progress_color=ACCENT_COLOR
                      ).pack(anchor="w", padx=20, pady=(9, 0))
        self.vocals_var = ctk.BooleanVar(value=self.config.get("separate_vocals", True))
        ctk.CTkSwitch(main_frame, text="Demucs 人声分离（仅纯音频生成 LRC，视频始终跳过）",
                      variable=self.vocals_var, text_color=TEXT_MAIN, progress_color=ACCENT_COLOR
                      ).pack(anchor="w", padx=20, pady=(9, 12))
        self.context_slider.set(configured_percentage(self.config))
        self.update_context_label(self.context_slider.get())

    def update_context_label(self, value):
        percent = context_percentage(value)
        hint = {0: " · 单句", 100: " · 全篇"}.get(percent, "")
        self.context_label.configure(text=f"{percent}%{hint}")
        self.correct_source_switch.configure(state="normal" if percent else "disabled")

    def browse_llm(self):
        path = filedialog.askopenfilename(title="选择 GGUF 模型文件", initialdir=MODELS_DIR,
                                          filetypes=[("GGUF Model", "*.gguf"), ("All Files", "*.*")])
        if path:
            self.entry_llm.delete(0, tk.END)
            self.entry_llm.insert(0, path)

    def save(self):
        self.config["llm_path"] = self.entry_llm.get().strip()
        self.config["whisper_prompt"] = self.entry_whisper_prompt.get().strip()
        self.config["custom_prompt"] = self.textbox_prompt.get("1.0", "end-1c").strip()
        self.config["context_percent"] = context_percentage(self.context_slider.get())
        self.config["enable_context"] = self.config["context_percent"] > 0
        self.config.pop("context_window", None)
        self.config["correct_source"] = self.correct_source_var.get()
        self.config["review_translation"] = self.review_var.get()
        self.config["separate_vocals"] = self.vocals_var.get()

        save_config(self.config)
        self.update_callback(self.config)
        self.destroy()


SUBTITLES = "字幕翻译"
SEPARATE = "分离音轨"


class VideoTaskCard(ctk.CTkFrame):
    def __init__(self, master, video_path, delete_callback, config, **kwargs):
        super().__init__(master, fg_color=CARD_COLOR, corner_radius=12, **kwargs)
        self.video_path = video_path
        self.filename = os.path.basename(video_path)
        self.delete_callback = delete_callback
        self.config = config
        self.is_completed = False
        self.task_var = ctk.StringVar(value=SUBTITLES)
        self.track_mode = ctk.StringVar(value=TWO_STEMS)
        self.track_quality = ctk.StringVar(value=STANDARD)
        self.stem_vars = {key: ctk.BooleanVar(value=True) for key in TEN_LABELS}
        self.cpu_only = ctk.BooleanVar(value=False)

        self.format_var = ctk.StringVar(value="ASS (高级排版)")
        self.trans_style_var = ctk.StringVar(value="自然口语 (推荐)")
        self.main_lang_var = ctk.StringVar(value="中文")
        self.sub_lang_var = ctk.StringVar(value="英文")

        self.supported_langs = [
            "中文", "英文", "日文", "韩文", "法文",
            "德文", "西班牙文", "俄文", "葡萄牙文", "意大利文",
            "阿拉伯文", "印地文", "泰文", "越南文", "印尼文"
        ]

        self.style_preset_var = ctk.StringVar(value="默认风格")
        self.main_size_var = ctk.StringVar(value="22")
        self.sub_size_var = ctk.StringVar(value="14")
        self.primary_color = "#FFFFFF"
        self.outline_color = "#000000"

        self.grid_columnconfigure(1, weight=1)
        self.build_ui()
        self.load_video_info_async()

    def build_ui(self):
        self.lbl_thumb = ctk.CTkLabel(self, text="正在解析...", width=192, height=108, fg_color="#121212",
                                      text_color=TEXT_MUTED, corner_radius=8)
        self.lbl_thumb.grid(row=0, column=0, rowspan=2, padx=15, pady=15, sticky="nw")

        info_frame = ctk.CTkFrame(self, fg_color="transparent")
        info_frame.grid(row=0, column=1, padx=5, pady=(15, 0), sticky="new")
        self.mode_switch = ctk.CTkSegmentedButton(
            info_frame, values=[SUBTITLES, SEPARATE], variable=self.task_var, height=32,
            selected_color=ACCENT_COLOR, selected_hover_color=ACCENT_HOVER,
            unselected_color="#303030", unselected_hover_color="#404040",
            command=self.update_menus)
        self.mode_switch.pack(side="right", padx=(12, 0), anchor="n")

        self.lbl_title = ctk.CTkLabel(info_frame, text=self.filename, font=ctk.CTkFont(size=18, weight="bold"),
                                      text_color=TEXT_MAIN)
        self.lbl_title.pack(anchor="w")

        self.lbl_info = ctk.CTkLabel(info_frame, text="⏳ 解析时长与大小中...", font=ctk.CTkFont(size=13),
                                     text_color=TEXT_MUTED)
        self.lbl_info.pack(anchor="w", pady=(2, 0))

        self.settings_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.settings_frame.grid(row=1, column=1, padx=5, pady=(0, 15), sticky="sw")

        main_lang_options = ["源语言"] + self.supported_langs
        sub_lang_options = ["源语言"] + self.supported_langs + ["无(单语)"]

        self._create_setting_menu(self.settings_frame, 0, 0, "导出格式", self.format_var,
                                  ["ASS (高级排版)", "SRT (通用文本)", "VTT (Web通用)", "LRC (音乐歌词)"], 115)
        self.menu_trans = self._create_setting_menu(self.settings_frame, 0, 1, "大模型风格", self.trans_style_var,
                                                    ["基础机翻 (快)", "自然口语 (推荐)", "诗意歌词 (感性)",
                                                     "理工科专业 (严谨)", "自定义 (高级)"], 125)
        self._create_setting_menu(self.settings_frame, 0, 2, "主字幕", self.main_lang_var, main_lang_options, 75)
        self._create_setting_menu(self.settings_frame, 0, 3, "副字幕", self.sub_lang_var, sub_lang_options, 75)
        self.menu_preset = self._create_setting_menu(self.settings_frame, 0, 4, "排版预设", self.style_preset_var,
                                                     ["默认风格", "Netflix 质感", "Bilibili 双语", "高亮大字"], 95)

        self._create_size_config(self.settings_frame, 0, 5)
        self._create_color_config(self.settings_frame, 0, 6)

        self.tracks_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.track_menu = self._create_setting_menu(
            self.tracks_frame, 0, 0, "分离方式", self.track_mode, list(TRACK_MODES), 224)
        self.track_menu.configure(command=self.update_menus)
        self.quality_menu = self._create_setting_menu(
            self.tracks_frame, 0, 1, "分离质量", self.track_quality, list(QUALITIES), 94)
        self.quality_menu.configure(command=self.update_menus)
        self.cpu_switch = ctk.CTkSwitch(self.tracks_frame, text="仅用 CPU", variable=self.cpu_only,
                                        command=self.update_menus, text_color=TEXT_MAIN,
                                        progress_color=ACCENT_COLOR, width=106)
        self.cpu_switch.grid(row=0, column=2, padx=(10, 14), sticky="sw")
        self.track_hint = ctk.CTkLabel(self.tracks_frame, text="", text_color=TEXT_MUTED,
                                       justify="left", anchor="w", font=ctk.CTkFont(size=12))
        self.track_hint.grid(row=0, column=3, padx=6, sticky="sw")

        self.custom_frame = ctk.CTkFrame(self.tracks_frame, fg_color="#222222", corner_radius=8)
        for i, (key, label) in enumerate(TEN_LABELS.items()):
            box = ctk.CTkCheckBox(self.custom_frame, text=label, variable=self.stem_vars[key],
                                  command=self.update_menus, width=78, checkbox_width=18, checkbox_height=18,
                                  text_color=TEXT_MAIN, fg_color=ACCENT_COLOR, hover_color=ACCENT_HOVER)
            box.grid(row=i // 5, column=i % 5, padx=(12, 2), pady=6, sticky="w")
        for i, label in enumerate(("全选", "清空")):
            button = ctk.CTkButton(self.custom_frame, text=label, width=62, height=24,
                                    fg_color="#383838", hover_color=ACCENT_HOVER,
                                    command=lambda value=i == 0: self.select_stems(value))
            button.grid(row=i, column=5, padx=(6, 12), pady=5)
        self.stem_count = ctk.CTkLabel(self.custom_frame, text="", text_color=TEXT_MUTED, width=90)
        self.stem_count.grid(row=0, column=6, rowspan=2, padx=(0, 12))

        self.progress_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.progress_bar = ctk.CTkProgressBar(self.progress_frame, height=18, corner_radius=9,
                                               progress_color=ACCENT_COLOR, fg_color="#333333")
        self.progress_bar.set(0)
        self.progress_bar.pack(side="left", fill="x", expand=True)
        self.progress_target = 0.0
        self.progress_job = None
        self.lbl_percent = ctk.CTkLabel(self.progress_frame, text="0.0%", width=64, text_color=TEXT_MAIN,
                                       font=ctk.CTkFont(family="Consolas", size=15, weight="bold"))
        self.lbl_percent.pack(side="left", padx=(6, 12))

        self.lbl_status = ctk.CTkLabel(self.progress_frame, text="队列等待中...",
                                       font=ctk.CTkFont(size=13, weight="bold"), text_color=TEXT_MUTED, width=130,
                                       anchor="w")
        self.lbl_status.pack(side="right")

        self.btn_delete = ctk.CTkButton(self, text="✕", width=36, height=36, corner_radius=18, fg_color="transparent",
                                        text_color=TEXT_MUTED, hover_color="#331818", font=ctk.CTkFont(size=16),
                                        command=lambda: self.delete_callback(self))
        self.btn_delete.grid(row=0, column=2, padx=15, pady=15, sticky="ne")

    def select_stems(self, value):
        for var in self.stem_vars.values():
            var.set(value)
        self.update_menus()

    def selected_stems(self):
        return tuple(key for key, var in self.stem_vars.items() if var.get())

    def update_menus(self, _value=None):
        if self.is_completed or self.progress_frame.winfo_manager():
            return
        if self.task_var.get() == SEPARATE:
            self.settings_frame.grid_remove()
            self.tracks_frame.grid(row=1, column=1, padx=5, pady=(0, 15), sticky="sw")
            mode = self.track_mode.get()
            if mode == CUSTOM_STEMS:
                self.custom_frame.grid(row=1, column=0, columnspan=4, sticky="w", pady=(12, 0))
                count = len(self.selected_stems())
                self.stem_count.configure(text=f"已选 {count} / 10" if count else "至少选一轨",
                                          text_color=TEXT_MUTED if count else STOP_COLOR)
            else:
                self.custom_frame.grid_remove()
            if mode == SOURCE_TRACKS:
                self.cpu_switch.grid_remove()
                self.quality_menu.master.grid_remove()
                self.track_hint.configure(text="FFmpeg · 每条原音轨导出一份 WAV，保留采样率和声道数")
            else:
                self.quality_menu.master.grid()
                self.cpu_switch.grid()
                hint = {
                    SIX_STEMS: "人声、鼓、吉他、钢琴、贝斯、其他",
                    TEN_STEMS: "主唱、和声和四轨鼓组优先用 GPU",
                    CUSTOM_STEMS: "只导出勾选项，自动跳过无关的细分",
                }.get(mode, "显存不足时自动使用 CPU")
                if self.cpu_only.get():
                    hint = "所有分离步骤均使用 CPU"
                detail = "高质量耗时较长" if self.track_quality.get() == HIGH else "立体声"
                self.track_hint.configure(text=f"{hint}\n44.1 kHz / 24 位 WAV · {detail}")
        else:
            self.tracks_frame.grid_remove()
            self.settings_frame.grid(row=1, column=1, padx=5, pady=(0, 15), sticky="sw")

    def show_progress_mode(self):
        if self.progress_job is not None:
            self.after_cancel(self.progress_job)
            self.progress_job = None
        self.progress_target = 0.0
        self.progress_bar.set(0)
        self.lbl_percent.configure(text="0.0%")
        if hasattr(self, "media_info"):
            self.lbl_info.configure(text=self.media_info, text_color=TEXT_MUTED)
        self.settings_frame.grid_remove()
        self.tracks_frame.grid_remove()
        self.mode_switch.configure(state="disabled")
        self.btn_delete.configure(state="disabled")
        self.progress_frame.grid(row=1, column=1, padx=5, pady=(0, 15), sticky="ew")

    def show_settings_mode(self):
        if not self.is_completed:
            self.progress_frame.grid_remove()
            self.mode_switch.configure(state="normal")
            self.update_menus()
            self.btn_delete.configure(state="normal")

    def _advance_progress(self):
        # 仅向已完成的进度平滑移动，等待模型时不估算或虚增。
        current = self.progress_bar.get()
        remaining = self.progress_target - current
        step = min(0.018, max(0.001, remaining * 0.22))
        value = self.progress_target if remaining <= step else current + step
        self.progress_bar.set(value)
        self.lbl_percent.configure(text=f"{int(value * 1000 + 1e-8) / 10:.1f}%")
        self.progress_job = self.after(16, self._advance_progress) if value < self.progress_target else None

    def update_progress(self, value, text, is_error=False, is_done=False):
        def _safe_update():
            self.progress_target = 1.0 if is_done else max(self.progress_target, min(value, 0.999))
            if self.progress_job is None:
                self._advance_progress()
            self.lbl_status.configure(text=text)
            if is_error:
                self.lbl_info.configure(text=text, text_color=STOP_COLOR)
                self.progress_bar.configure(progress_color=STOP_COLOR)
                self.lbl_status.configure(text_color=STOP_COLOR)
            elif is_done:
                self.progress_bar.configure(progress_color="#52C41A")
                self.lbl_status.configure(text_color="#52C41A")
            else:
                self.progress_bar.configure(progress_color=ACCENT_COLOR)
                self.lbl_status.configure(text_color=ACCENT_COLOR)

        self.after(0, _safe_update)

    def _create_setting_menu(self, parent, r, c, label_text, variable, values, width):
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.grid(row=r, column=c, padx=(0, 8), sticky="w")
        ctk.CTkLabel(frame, text=label_text, font=ctk.CTkFont(size=12), text_color=TEXT_MUTED).pack(anchor="w",
                                                                                                    pady=(0, 2))
        menu = ctk.CTkOptionMenu(frame, variable=variable, values=values, width=width, height=26, corner_radius=6,
                                 fg_color="#2A2A2A", button_color="#333333", button_hover_color=ACCENT_HOVER,
                                 dropdown_fg_color="#2A2A2A", dropdown_hover_color=ACCENT_HOVER,
                                 font=ctk.CTkFont(size=12))
        menu.pack(anchor="w")
        return menu

    def _create_size_config(self, parent, r, c):
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.grid(row=r, column=c, padx=(0, 8), sticky="w")
        ctk.CTkLabel(frame, text="字号(主/副)", font=ctk.CTkFont(size=12), text_color=TEXT_MUTED).pack(anchor="w",
                                                                                                       pady=(0, 2))
        inner = ctk.CTkFrame(frame, fg_color="transparent")
        inner.pack(anchor="w")
        ctk.CTkEntry(inner, textvariable=self.main_size_var, width=32, height=26, fg_color="#2A2A2A", border_width=0,
                     justify="center").pack(side="left")
        ctk.CTkLabel(inner, text="/", text_color=TEXT_MUTED).pack(side="left", padx=2)
        ctk.CTkEntry(inner, textvariable=self.sub_size_var, width=32, height=26, fg_color="#2A2A2A", border_width=0,
                     justify="center").pack(side="left")

    def _create_color_config(self, parent, r, c):
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.grid(row=r, column=c, padx=(0, 8), sticky="w")
        ctk.CTkLabel(frame, text="主色/描边", font=ctk.CTkFont(size=12), text_color=TEXT_MUTED).pack(anchor="w",
                                                                                                     pady=(0, 2))
        inner = ctk.CTkFrame(frame, fg_color="transparent")
        inner.pack(anchor="w")
        self.btn_primary_color = ctk.CTkButton(inner, text="", width=26, height=26, corner_radius=13,
                                               fg_color=self.primary_color, hover_color=self.primary_color,
                                               border_width=2, border_color="#555",
                                               command=lambda: self.pick_color('primary'))
        self.btn_primary_color.pack(side="left")
        ctk.CTkLabel(inner, text="", width=4).pack(side="left")
        self.btn_outline_color = ctk.CTkButton(inner, text="", width=26, height=26, corner_radius=13,
                                               fg_color=self.outline_color, hover_color=self.outline_color,
                                               border_width=2, border_color="#555",
                                               command=lambda: self.pick_color('outline'))
        self.btn_outline_color.pack(side="left")

    def pick_color(self, target):
        initial = self.primary_color if target == 'primary' else self.outline_color
        color_info = colorchooser.askcolor(title="选择字幕颜色", initialcolor=initial)
        if color_info[1]:
            hex_code = color_info[1]
            if target == 'primary':
                self.primary_color = hex_code
                self.btn_primary_color.configure(fg_color=hex_code, hover_color=hex_code)
            else:
                self.outline_color = hex_code
                self.btn_outline_color.configure(fg_color=hex_code, hover_color=hex_code)

    def load_video_info_async(self):
        def task():
            try:
                size_mb = os.path.getsize(self.video_path) / (1024 * 1024)
                cmd_duration = ['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of',
                                'default=noprint_wrappers=1:nokey=1', self.video_path]
                duration_sec = float(subprocess.check_output(cmd_duration, text=True).strip())
                mins, secs = divmod(int(duration_sec), 60)

                thumb_path = os.path.join(THUMB_DIR, f"thumb_{abs(hash(self.video_path))}.jpg")
                is_audio = self.video_path.lower().endswith(AUDIO_EXTENSIONS)

                if not os.path.exists(thumb_path):
                    if is_audio:
                        cmd_cover = ['ffmpeg', '-y', '-i', self.video_path, '-an', '-frames:v', '1', thumb_path]
                        subprocess.run(cmd_cover, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    else:
                        cmd_cover = ['ffmpeg', '-y', '-ss', '00:00:01', '-i', self.video_path, '-frames:v', '1', '-q:v',
                                     '2', thumb_path]
                        subprocess.run(cmd_cover, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

                self.after(0, self.update_ui_info, size_mb, f"{mins:02d}:{secs:02d}", thumb_path, is_audio)
            except Exception:
                self.after(0, lambda: self.lbl_info.configure(text=f"未知时长  |  {size_mb:.1f} MB"))

        threading.Thread(target=task, daemon=True).start()

    def update_ui_info(self, size_mb, duration_str, thumb_path, is_audio=False):
        self.media_info = f"{duration_str}  •  {size_mb:.1f} MB"
        self.lbl_info.configure(text=self.media_info)
        if os.path.exists(thumb_path):
            try:
                img = Image.open(thumb_path)
                ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(192, 108))
                self.lbl_thumb.configure(image=ctk_img, text="")
            except Exception:
                self.lbl_thumb.configure(text="🎵 纯音频" if is_audio else "无画面")
        else:
            self.lbl_thumb.configure(text="🎵 纯音频" if is_audio else "无画面")


class ModernVideoTranslator(CTkDnD):
    def __init__(self):
        super().__init__()
        self.config = load_config()
        self._apply_global_env()

        self.title("Subtitle Studio Pro")
        self.geometry("1300x750")
        self.minsize(1200, 600)
        self.configure(fg_color=BG_COLOR)

        self.output_dir = ctk.StringVar(value=OUTPUT_DIR)
        self.task_cards = []
        self.is_processing = False

        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self.build_header()
        self.build_task_area()

        self.protocol("WM_DELETE_WINDOW", self.on_closing)

        if HAS_DND:
            self.drop_target_register(DND_FILES)
            self.dnd_bind('<<Drop>>', self.handle_drop)

    def _apply_global_env(self):
        os.environ["LOCAL_GEMMA_PATH"] = self.config.get("llm_path", "")

    def build_header(self):
        header_frame = ctk.CTkFrame(self, fg_color=BG_COLOR, corner_radius=0)
        header_frame.grid(row=0, column=0, sticky="ew", padx=30, pady=(30, 10))
        header_frame.grid_columnconfigure(0, weight=1)

        title_frame = ctk.CTkFrame(header_frame, fg_color="transparent")
        title_frame.grid(row=0, column=0, sticky="w")
        ctk.CTkLabel(title_frame, text="Subtitle Studio", font=ctk.CTkFont(size=28, weight="bold"),
                     text_color=TEXT_MAIN).pack(side="left")
        ctk.CTkLabel(title_frame, text="Pro", font=ctk.CTkFont(size=28, weight="bold"), text_color=ACCENT_COLOR).pack(
            side="left", padx=(5, 0))

        action_frame = ctk.CTkFrame(header_frame, fg_color="transparent")
        action_frame.grid(row=0, column=1, sticky="e")

        self.btn_add = ctk.CTkButton(action_frame, text="+ 导入影音", font=ctk.CTkFont(size=14, weight="bold"),
                                     fg_color="#2A2A2A", hover_color="#333333", text_color=TEXT_MAIN,
                                     width=120, height=40, corner_radius=8, command=self.add_videos)
        self.btn_add.pack(side="left", padx=(0, 15))

        self.btn_start = ctk.CTkButton(action_frame, text="▶ 开始处理", font=ctk.CTkFont(size=14, weight="bold"),
                                       fg_color=ACCENT_COLOR, hover_color=ACCENT_HOVER, text_color="#FFFFFF",
                                       width=140, height=40, corner_radius=8, command=self.toggle_processing)
        self.btn_start.pack(side="left")

        path_frame = ctk.CTkFrame(header_frame, fg_color="transparent")
        path_frame.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(15, 0))

        ctk.CTkLabel(path_frame, text="输出目录:", font=ctk.CTkFont(size=13), text_color=TEXT_MUTED).pack(side="left")

        self.lbl_path = ctk.CTkLabel(path_frame, textvariable=self.output_dir,
                                     font=ctk.CTkFont(size=13, underline=True), text_color=ACCENT_COLOR, cursor="hand2")
        self.lbl_path.pack(side="left", padx=(10, 10))
        self.lbl_path.bind("<Button-1>", lambda e: self.open_output_folder())

        ctk.CTkButton(path_frame, text="更改", width=50, height=24, fg_color="transparent", hover_color="#2A2A2A",
                      border_width=1, border_color="#333333", text_color=TEXT_MUTED,
                      command=self.choose_output_dir).pack(side="left")

        ctk.CTkLabel(path_frame, text="全局听写模型:", font=ctk.CTkFont(size=13), text_color=TEXT_MUTED).pack(
            side="left", padx=(30, 5))
        self.global_whisper_var = ctk.StringVar(value=self.config.get("whisper_model", "small (均衡)"))
        ctk.CTkOptionMenu(path_frame, variable=self.global_whisper_var,
                          values=["base (极速)", "small (均衡)", "medium (精准)", "large-v3 (极致)"],
                          width=110, height=24, fg_color="#2A2A2A", button_color="#333333",
                          button_hover_color=ACCENT_HOVER,
                          font=ctk.CTkFont(size=12), command=self.save_whisper_choice).pack(side="left")

        ctk.CTkButton(path_frame, text="⚙️ 系统配置", width=85, height=24, fg_color="#2A2A2A", hover_color="#333333",
                      text_color=TEXT_MAIN, command=self.open_settings).pack(side="right", padx=(10, 0))
        ctk.CTkButton(path_frame, text="清空列表", width=70, height=24, fg_color="transparent", hover_color="#331818",
                      text_color=STOP_COLOR, command=self.clear_tasks).pack(side="right")

    def build_task_area(self):
        self.list_container = ctk.CTkFrame(self, fg_color=LIST_BG, corner_radius=12, border_width=1,
                                           border_color="#1E1E1E")
        self.list_container.grid(row=1, column=0, sticky="nsew", padx=30, pady=(0, 30))
        self.list_container.grid_columnconfigure(0, weight=1)
        self.list_container.grid_rowconfigure(0, weight=1)

        self.scrollable_frame = ctk.CTkScrollableFrame(self.list_container, fg_color="transparent",
                                                       bg_color="transparent")
        self.scrollable_frame.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        self.scrollable_frame.grid_columnconfigure(0, weight=1)

        self.empty_label = ctk.CTkLabel(self.list_container,
                                        text="导入影音，或将文件拖到这里\n\n在任务卡上选择「字幕翻译」或「分离音轨」",
                                        font=ctk.CTkFont(size=16), text_color=TEXT_MUTED, justify="center")
        self.empty_label.place(relx=0.5, rely=0.4, anchor="center")

    def save_whisper_choice(self, choice):
        self.config["whisper_model"] = choice
        save_config(self.config)

    def open_output_folder(self):
        folder = self.output_dir.get()
        if os.path.exists(folder): os.startfile(folder)

    def handle_drop(self, event):
        if self.is_processing: return
        files = self.tk.splitlist(event.data)
        for f in files:
            if f.lower().endswith(MEDIA_EXTENSIONS): self.add_task_card(f)

    def open_settings(self):
        SettingsWindow(self, self.config, self.on_config_updated)

    def on_config_updated(self, new_config):
        self.config = new_config
        self._apply_global_env()
        for card in self.task_cards:
            card.config = new_config
            card.update_menus()

    def choose_output_dir(self):
        dir_path = filedialog.askdirectory(title="选择输出目录", initialdir=OUTPUT_DIR)
        if dir_path: self.output_dir.set(dir_path)

    def add_videos(self):
        if self.is_processing: return
        files = filedialog.askopenfilenames(title="导入媒体文件", initialdir=INPUT_DIR, filetypes=[
            ("Media Files", " ".join("*" + ext for ext in MEDIA_EXTENSIONS))])
        for f in files: self.add_task_card(f)

    def add_task_card(self, video_path):
        if self.empty_label.winfo_exists(): self.empty_label.place_forget()
        card = VideoTaskCard(self.scrollable_frame, video_path, delete_callback=self.remove_task, config=self.config)
        card.grid(row=len(self.task_cards), column=0, sticky="ew", padx=10, pady=(10, 5))
        self.task_cards.append(card)

    def remove_task(self, card):
        if self.is_processing: return
        card.destroy()
        self.task_cards.remove(card)
        for i, c in enumerate(self.task_cards): c.grid(row=i, column=0, sticky="ew", padx=10, pady=(10, 5))
        if not self.task_cards: self.empty_label.place(relx=0.5, rely=0.4, anchor="center")

    def clear_tasks(self):
        if self.is_processing: return
        for card in self.task_cards: card.destroy()
        self.task_cards.clear()
        self.empty_label.place(relx=0.5, rely=0.4, anchor="center")

    def toggle_processing(self):
        if not self.task_cards: return
        if not self.is_processing:
            self.is_processing = True
            self.btn_start.configure(text="■ 停止处理", fg_color=STOP_COLOR, hover_color=STOP_HOVER)
            self.btn_add.configure(state="disabled")
            for card in self.task_cards:
                if not getattr(card, 'is_completed', False):
                    card.show_progress_mode()
                    card.update_progress(0, "等待处理队列...")
            threading.Thread(target=self._process_all_tasks_thread, daemon=True).start()
        else:
            self.is_processing = False
            self.btn_start.configure(text="正在停止...", state="disabled")

    def _process_all_tasks_thread(self):
        try:
            output_dir = self.output_dir.get()
            os.makedirs(output_dir, exist_ok=True)
            self._process_queue(output_dir)
        except Exception as e:
            print(f"[严重错误] 无法处理队列: {e}")
        finally:
            self.after(0, self._reset_ui_after_process)

    def _export_tracks(self, card, output_dir):
        mode = card.track_mode.get()
        cpu_only = card.cpu_only.get()
        selected = card.selected_stems() if mode == CUSTOM_STEMS else None
        if mode == CUSTOM_STEMS and not selected:
            raise ValueError("自定义分轨请至少勾选一轨")
        if mode != SOURCE_TRACKS and not cpu_only:
            release_translation_models()
        name = "FFmpeg 提取音轨" if mode == SOURCE_TRACKS else "准备分轨"

        def set_stage(label):
            nonlocal name
            name = label

        def report(fraction):
            if not self.is_processing:
                raise InterruptedError
            card.update_progress(min(fraction, 0.999), name)

        folder = export_tracks(card.video_path, output_dir, MODELS_DIR, mode,
                               cpu_only=cpu_only, progress=report, on_stage=set_stage,
                               selected=selected, quality=card.track_quality.get())
        card.is_completed = True
        card.update_progress(1.0, f"已导出至 {folder.name}", is_done=True)

    def _process_queue(self, output_dir):
        for card in self.task_cards:
            if not self.is_processing: break
            if card.is_completed: continue

            audio_path = None
            try:
                if card.task_var.get() == SEPARATE:
                    self._export_tracks(card, output_dir)
                    continue

                from core.speech_recognizer import SpeechRecognizer
                from core.subtitle_generator import SubtitleGenerator

                translator = SubtitleTranslator()
                base_name = os.path.splitext(card.filename)[0]
                ext = card.format_var.get().split()[0].lower()
                ass_path = os.path.join(output_dir, f"{base_name}.{ext}")
                model_size = self.global_whisper_var.get().split()[0]
                m_lang = card.main_lang_var.get()
                s_lang = card.sub_lang_var.get()
                trans_style = card.trans_style_var.get()

                with tempfile.NamedTemporaryFile(dir=WORKSPACE_DIR, suffix=".wav", delete=False) as tmp:
                    audio_path = tmp.name
                config = self.config.copy()
                vocals = use_lrc_vocals(card.video_path, ext, config.get("separate_vocals", True))
                langs_to_translate = list(dict.fromkeys(
                    lang for lang in (m_lang, s_lang) if lang not in ("源语言", "无(单语)")))
                custom_prompt_text = config.get("custom_prompt", "")
                basic = "基础机翻" in trans_style
                percent = 0 if basic else configured_percentage(config)
                correct_source = bool(percent and config.get("correct_source", False))
                review = not basic and config.get("review_translation", True)

                def report(value, label):
                    if not self.is_processing:
                        raise InterruptedError
                    card.update_progress(value, label)

                progress = SubtitleProgress(langs_to_translate, vocals, correct_source, review, report)

                def audio_progress(fraction):
                    name = "Demucs 分离人声" if vocals else "提取音频"
                    progress.update("音频", fraction, 1, f"{name} {fraction:.0%}")

                def asr_progress(fraction):
                    progress.update("听写", fraction, 1, f"Whisper 听写 {fraction:.0%}")

                audio_progress(0)
                if vocals:
                    from core.vocals import extract_vocals

                    extract_vocals(card.video_path, audio_path, MODELS_DIR, audio_progress)
                else:
                    AudioExtractor().extract(card.video_path, audio_path, progress=audio_progress)
                if not self.is_processing: break

                progress.update("听写", 0, 1, "加载 Whisper 模型…")
                whisper_models_dir = os.path.join(MODELS_DIR, "whisper")
                os.makedirs(whisper_models_dir, exist_ok=True)
                recognizer = SpeechRecognizer(model_size=model_size, models_dir=whisper_models_dir)

                whisper_task = "translate" if basic else "transcribe"

                # 🌟 核心：提取用户输入的 Whisper 专有名词引导词，并传给底层
                w_prompt = config.get("whisper_prompt", "")
                try:
                    asr_progress(0)
                    segments = recognizer.transcribe(audio_path, task=whisper_task, initial_prompt=w_prompt,
                                                     vocals=vocals, progress=asr_progress)
                finally:
                    # Whisper 和 GGUF 使用不同的显存分配器，切换时归还 PyTorch 的空闲缓存。
                    used_cuda = recognizer.device == "cuda"
                    del recognizer
                    if used_cuda:
                        import torch
                        torch.cuda.empty_cache()

                if not self.is_processing: break

                def show_proofread(done, total):
                    progress.update("校对听写", done, total)

                progress.update("切分", 0, 1, "按词时间戳切分字幕…")
                base_segments = translator.prepare_segments(
                    segments, context_percent=percent, correct_source=correct_source,
                    glossary=w_prompt, on_progress=show_proofread)
                if not self.is_processing: break
                if not base_segments:
                    raise ValueError("未识别到有效字幕，请检查音轨或更换听写模型")

                lang_results = {}
                for lang in langs_to_translate:
                    def show_translation(stage, done, total):
                        progress.update(lang + stage, done, total)

                    progress.update(lang + "翻译", 0, len(base_segments), f"准备{lang}翻译…")
                    lang_results[lang] = translator.translate_prepared(
                        base_segments, target_lang=lang, style=trans_style,
                        custom_prompt=custom_prompt_text, context_percent=percent, glossary=w_prompt,
                        review=review, on_progress=show_translation
                    )
                    if not self.is_processing: break

                if not self.is_processing: break

                progress.update("导出", 0, 1, f"正在写入 {ext.upper()} 文件…")
                render_segments = []
                for i, seg in enumerate(base_segments):
                    orig_text = seg["text"]

                    main_t = orig_text if m_lang == "源语言" else lang_results[m_lang][i]['translated_text']

                    if s_lang == "无(单语)":
                        sub_t = ""
                    elif s_lang == "源语言":
                        sub_t = orig_text
                    else:
                        sub_t = lang_results[s_lang][i]['translated_text']

                    render_segments.append(
                        {'start': seg['start'], 'end': seg['end'], 'main_text': main_t, 'sub_text': sub_t})

                generator = SubtitleGenerator()
                if ext == "srt":
                    generator.generate_srt(render_segments, ass_path)
                elif ext == "vtt":
                    generator.generate_vtt(render_segments, ass_path)
                elif ext == "lrc":
                    generator.generate_lrc(render_segments, ass_path)
                else:
                    generator.generate_ass(render_segments, ass_path, card.main_size_var.get(), card.sub_size_var.get(),
                                           card.primary_color, card.outline_color, card.style_preset_var.get())

                card.is_completed = True
                card.update_progress(1.0, "✅ 任务完成", is_done=True)

            except InterruptedError:
                break
            except Exception as e:
                reason = str(e) if isinstance(e, ValueError) else "处理出错，请查看控制台"
                card.update_progress(0, f"❌ {reason}", is_error=True)
                import traceback
                traceback.print_exc()
            finally:
                if audio_path and os.path.exists(audio_path):
                    os.remove(audio_path)

    def _reset_ui_after_process(self):
        self.is_processing = False
        self.btn_start.configure(text="▶ 开始处理", fg_color=ACCENT_COLOR, hover_color=ACCENT_HOVER, state="normal")
        self.btn_add.configure(state="normal")
        for card in self.task_cards:
            if not card.is_completed: card.show_settings_mode()

    def on_closing(self):
        if os.path.exists(THUMB_DIR):
            try:
                shutil.rmtree(THUMB_DIR)
                os.makedirs(THUMB_DIR, exist_ok=True)
            except Exception:
                pass
        self.destroy()
        os._exit(0)


if __name__ == "__main__":
    app = ModernVideoTranslator()
    app.mainloop()
