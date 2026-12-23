"""所有文件复用同一组参数控件。选中文件时恢复它自己的任务配置。"""

from tkinter import colorchooser

import customtkinter as ctk

from core.audio_tracks import (
    CUSTOM_STEMS,
    FAST,
    HIGH,
    LABELS,
    PRESETS,
    QUALITIES,
    SOURCE_TRACKS,
    STANDARD,
    TEN_LABELS,
    TRACK_MODES,
)
from core.jobs import (
    FORMATS,
    LANGUAGES,
    LAYOUTS,
    SEPARATE,
    SINGLE,
    STYLES,
    SUBTITLES,
    SubtitleOptions,
    TaskOptions,
    TrackOptions,
)

from . import design as ui


class Inspector(ctk.CTkFrame):
    def __init__(self, parent, changed, apply_all, open_settings):
        super().__init__(
            parent, fg_color=ui.PANEL, corner_radius=16, border_width=1, border_color=ui.BORDER
        )
        self._changed = changed
        self._loading = True
        self._percent = 0
        self._controls = []
        self.mode = ctk.StringVar(self, value=SUBTITLES)

        heading = ui.frame(self)
        heading.pack(fill="x", padx=20, pady=(16, 10))
        self.title = ui.label(heading, "默认参数", size=16, bold=True)
        self.title.pack(side="left")
        self.apply_all = ui.button(heading, "应用到全部", apply_all, style="quiet", width=94, height=28)
        self.apply_all.pack(side="right")
        self.mode_tabs = ui.tabs(self, (SUBTITLES, SEPARATE), self.mode, self._edit)
        self.mode_tabs.pack(fill="x", padx=20, pady=(0, 4))
        self._controls.append(self.mode_tabs)

        # 两个面板独立滚动，切换任务类型后不会落在上一个面板的底部。
        self.sub_panel = ui.scroll(self)
        self.track_panel = ui.scroll(self)
        self._build_subtitles(self.sub_panel, open_settings)
        self._build_tracks(self.track_panel)

    def _menu(self, parent, name, values):
        ui.label(parent, name, color=ui.MUTED, size=12).pack(anchor="w", pady=(13, 5))
        var = ctk.StringVar(self, value=values[0])
        control = ui.menu(parent, values, var, self._edit, width=98)
        control.pack(fill="x")
        self._controls.append(control)
        return var

    @staticmethod
    def _columns(parent):
        row = ui.frame(parent)
        row.pack(fill="x")
        row.grid_columnconfigure((0, 1), weight=1, uniform="pair")
        left, right = ui.frame(row), ui.frame(row)
        left.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        right.grid(row=0, column=1, sticky="ew", padx=(6, 0))
        return left, right

    def _build_subtitles(self, panel, open_settings):
        area = ui.frame(panel)
        area.pack(fill="x", padx=(10, 4), pady=(2, 16))
        self.format = self._menu(area, "导出格式", FORMATS)
        self.style = self._menu(area, "翻译风格", STYLES)
        left, right = self._columns(area)
        self.main = self._menu(left, "主字幕", LANGUAGES)
        self.sub = self._menu(right, "副字幕", (*LANGUAGES, SINGLE))
        self.context = ui.button(area, "", open_settings, style="tint", glyph="settings")
        self.context.pack(fill="x", pady=(16, 0))
        self._controls.append(self.context)

        self.ass = ui.frame(area)
        ui.rule(self.ass)
        ui.label(self.ass, "ASS 排版", bold=True, size=14).pack(anchor="w")
        self.layout = self._menu(self.ass, "样式预设", LAYOUTS)
        left, right = self._columns(self.ass)
        self.sizes, self.swatches = [], []
        for holder, name, caption in ((left, "主字幕字号", "文字颜色"), (right, "副字幕字号", "描边颜色")):
            ui.label(holder, name, size=12, color=ui.MUTED).pack(anchor="w", pady=(10, 4))
            var = ctk.StringVar(self)
            box = ui.entry(holder, width=90, textvariable=var)
            box.pack(fill="x")
            var.trace_add("write", self._edit)
            self.sizes.append(var)
            row = ui.frame(holder)
            row.pack(fill="x", pady=(10, 2))
            ui.label(row, caption, size=12, color=ui.MUTED).pack(side="left")
            chip = ctk.CTkButton(
                row,
                text="",
                width=34,
                height=23,
                corner_radius=7,
                border_width=1,
                border_color=ui.HOVER,
                command=lambda n=len(self.swatches): self._pick(n),
            )
            chip.pack(side="right")
            self.swatches.append(chip)
            self._controls.extend((box, chip))

    def _pick(self, index):
        color = colorchooser.askcolor(parent=self, color=self.colors[index], title="字幕颜色")[1]
        if color:
            self.colors[index] = color
            self.swatches[index].configure(fg_color=color, hover_color=color)
            self._edit()

    def _build_tracks(self, panel):
        area = ui.frame(panel)
        area.pack(fill="x", padx=(10, 4), pady=(2, 16))
        self.track_mode = self._menu(area, "分离方式", TRACK_MODES)
        self.description = ui.label(area, "", size=12, color=ui.MUTED, wraplength=280, justify="left")
        self.description.pack(fill="x", pady=(8, 0))

        self.ai = ui.frame(area)
        ui.label(self.ai, "分离质量", size=12, color=ui.MUTED).pack(anchor="w", pady=(16, 5))
        self.quality = ctk.StringVar(self, value=STANDARD)
        quality = ui.tabs(self.ai, QUALITIES, self.quality, self._edit)
        quality.pack(fill="x")
        self.quality_note = ui.label(self.ai, "", size=12, color=ui.MUTED)
        self.quality_note.pack(anchor="w", pady=(6, 0))
        self.cpu = ctk.BooleanVar(self)
        cpu = ui.switch(self.ai, "仅用 CPU", self.cpu, self._edit)
        cpu.pack(anchor="w", pady=(15, 3))
        self.device_note = ui.label(self.ai, "", size=12, color=ui.ACCENT)
        self.device_note.pack(anchor="w")
        self._controls.extend((quality, cpu))

        self.custom = ui.frame(self.ai)
        ui.rule(self.custom)
        bar = ui.frame(self.custom)
        bar.pack(fill="x")
        self.count = ui.label(bar, "", bold=True)
        self.count.pack(side="left")
        for name, value in (("清空", False), ("全选", True)):
            button = ui.button(
                bar, name, lambda v=value: self._select_all(v), style="quiet", width=52, height=28
            )
            button.pack(side="right")
            self._controls.append(button)

        grid = ui.frame(self.custom)
        grid.pack(fill="x", pady=(5, 0))
        grid.grid_columnconfigure((0, 1), weight=1, uniform="stem")
        self.stems = {}
        for i, (key, name) in enumerate(TEN_LABELS.items()):
            var = self.stems[key] = ctk.BooleanVar(self, value=True)
            box = ctk.CTkCheckBox(
                grid,
                variable=var,
                text=name,
                width=90,
                height=27,
                checkbox_width=18,
                checkbox_height=18,
                fg_color=ui.ACCENT,
                hover_color=ui.ACCENT_HOVER,
                checkmark_color=ui.INK,
                border_width=2,
                border_color=ui.SUBTLE,
                corner_radius=5,
                text_color=ui.TEXT,
                font=ui.font(),
                command=self._edit,
            )
            box.grid(row=i % 5, column=i // 5, pady=3, sticky="w")
            self._controls.append(box)

    def _select_all(self, value):
        for var in self.stems.values():
            var.set(value)
        self._edit()

    def _edit(self, *_):
        if not self._loading:
            options = self.read()
            self._refresh(options)
            self._changed(options)

    def read(self) -> TaskOptions:
        subs = SubtitleOptions(
            format=self.format.get(),
            style=self.style.get(),
            main=self.main.get(),
            sub=self.sub.get(),
            layout=self.layout.get(),
            main_size=self.sizes[0].get().strip(),
            sub_size=self.sizes[1].get().strip(),
            primary=self.colors[0],
            outline=self.colors[1],
        )
        tracks = TrackOptions(
            mode=self.track_mode.get(),
            quality=self.quality.get(),
            cpu_only=self.cpu.get(),
            selected=tuple(key for key, var in self.stems.items() if var.get()),
        )
        return TaskOptions(self.mode.get(), subs, tracks)

    def load(self, options: TaskOptions, *, percent: int, title: str, locked: bool, batch: bool):
        self._loading = True
        self._percent = percent
        subs, tracks = options.subtitles, options.tracks
        self.title.configure(text=title)
        for var, value in (
            (self.mode, options.mode),
            (self.format, subs.format),
            (self.style, subs.style),
            (self.main, subs.main),
            (self.sub, subs.sub),
            (self.layout, subs.layout),
            (self.sizes[0], subs.main_size),
            (self.sizes[1], subs.sub_size),
            (self.track_mode, tracks.mode),
            (self.quality, tracks.quality),
            (self.cpu, tracks.cpu_only),
        ):
            var.set(value)
        self.colors = [subs.primary, subs.outline]
        for chip, color in zip(self.swatches, self.colors):
            chip.configure(fg_color=color, hover_color=color)
        for key, var in self.stems.items():
            var.set(key in tracks.selected)

        for widget in self._controls:
            widget.configure(state="disabled" if locked else "normal")
        self.apply_all.configure(state="normal" if batch and not locked else "disabled")
        self._refresh(options)
        self._loading = False

    def _refresh(self, options):
        subtitles = options.mode == SUBTITLES
        active, other = (
            (self.sub_panel, self.track_panel) if subtitles else (self.track_panel, self.sub_panel)
        )
        other.pack_forget()
        active.pack(fill="both", expand=True, padx=(10, 5), pady=(0, 14))
        if subtitles:
            basic = options.subtitles.style == STYLES[0]
            self.context.configure(
                text="基础机翻不使用上下文" if basic else f"上下文参考  ·  {self._percent}%"
            )
            if options.subtitles.extension == "ass":
                self.ass.pack(fill="x")
            else:
                self.ass.pack_forget()
            return

        tracks = options.tracks
        if tracks.mode == SOURCE_TRACKS:
            self.ai.pack_forget()
            self.description.configure(text="直接提取每条内置音轨，保留原始采样率和声道数。")
            return
        self.ai.pack(fill="x")
        if tracks.mode == CUSTOM_STEMS:
            self.custom.pack(fill="x")
            selected = len(tracks.selected)
            self.count.configure(
                text=f"已选 {selected} / 10 轨" if selected else "至少选择一轨",
                text_color=ui.TEXT if selected else ui.DANGER,
            )
            self.description.configure(text="只导出勾选的声部，自动跳过无关的细分步骤。")
        else:
            self.custom.pack_forget()
            names = "、".join(LABELS[key] for key in PRESETS[tracks.mode])
            self.description.configure(text=names + "\n44.1 kHz / 24 位立体声 WAV")
        self.quality_note.configure(
            text={
                FAST: "10% 分块重叠，适合快速试听",
                STANDARD: "25% 分块重叠，兼顾耗时与质量",
                HIGH: "50% 分块重叠，多次推理，耗时较长",
            }[tracks.quality]
        )
        self.device_note.configure(
            text="所有分离步骤均使用 CPU" if tracks.cpu_only else "优先使用 GPU，显存不足时转用 CPU"
        )
