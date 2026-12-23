"""队列中的文件、缩略图和每项任务的进度。所有控件只在 Tk 主线程更新。"""

from io import BytesIO
from pathlib import Path
from typing import Callable

import customtkinter as ctk
from PIL import Image, ImageDraw, ImageOps

from core.audio_extractor import AUDIO_EXTENSIONS
from core.jobs import SEPARATE, TaskOptions
from core.media import MediaInfo
from core.pipeline import Update

from . import design as ui


def _cover(data: bytes) -> ctk.CTkImage:
    with Image.open(BytesIO(data)) as source:
        tile = ImageOps.fit(source.convert("RGBA"), (216, 150), method=Image.Resampling.LANCZOS)
    mask = Image.new("L", tile.size)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, 215, 149), radius=22, fill=255)
    tile.putalpha(mask)
    return ctk.CTkImage(light_image=tile, dark_image=tile, size=(72, 50))


class EmptyQueue(ctk.CTkFrame):
    def __init__(self, parent, add, drag_enabled):
        super().__init__(parent, fg_color=ui.PANEL, corner_radius=12)
        content = ui.frame(self)
        content.place(relx=0.5, rely=0.48, anchor="center")
        ui.label(content, "", image=ui.waveform(), height=66).pack(pady=(0, 20))
        heading = "把影音文件拖到这里" if drag_enabled else "导入影音文件"
        ui.label(content, heading, size=21, bold=True, height=32).pack()
        ui.label(content, "翻译视频字幕、制作双语歌词或分离音轨", color=ui.MUTED).pack(pady=(6, 20))
        ui.button(content, "选择文件", add, glyph="plus", style="primary", width=140, height=40).pack()
        ui.label(
            content, "MP4   ·   MKV   ·   M4A   ·   FLAC   ·   WAV   等", size=12, color=ui.SUBTLE
        ).pack(pady=(18, 0))


class TaskRow(ctk.CTkFrame):
    def __init__(
        self,
        parent,
        path: Path,
        options: TaskOptions,
        select: Callable,
        remove: Callable,
        open_result: Callable,
    ):
        super().__init__(
            parent, fg_color=ui.FIELD, corner_radius=12, border_width=1, border_color=ui.BORDER
        )
        self.path = path
        self.options = options
        self.result: Path | None = None
        self._target = 0.0
        self._tick = None
        self._failed = False
        self.grid_columnconfigure(1, weight=1)
        audio = path.suffix.lower() in AUDIO_EXTENSIONS
        picture = ui.icon("wave" if audio else "video", ui.ACCENT if audio else ui.VIOLET, 26)
        self.cover = ui.label(
            self, "", width=72, height=50, fg_color=ui.BG, corner_radius=8, image=picture, anchor="center"
        )
        self.cover.grid(row=0, column=0, rowspan=2, padx=(15, 14), pady=15)
        title_area = ui.frame(self, width=1, height=24)
        title_area.grid(row=0, column=1, sticky="ew", pady=(14, 0))
        self.title = ui.label(title_area, path.name, size=14, bold=True, height=24)
        self.title.place(x=0, y=0, relwidth=1)
        self.title.bind("<Configure>", self._fit_name)

        self.metadata = ui.label(self, "正在读取媒体信息…", size=12, color=ui.MUTED)
        self.metadata.grid(row=1, column=1, sticky="w", pady=(0, 14))
        self.summary = ui.label(self, "", size=12, bold=True, anchor="e")
        self.summary.grid(row=0, column=2, sticky="e", padx=8, pady=(14, 0))
        self.status = ui.label(self, "待处理", size=12, color=ui.SUBTLE, anchor="e")
        self.status.grid(row=1, column=2, sticky="e", padx=8, pady=(0, 14))
        self.remove_button = ui.button(
            self, "", lambda: remove(self), glyph="cross", style="quiet", width=30, height=30
        )
        self.remove_button.grid(row=0, column=3, rowspan=2, padx=(2, 10))
        self.open_button = ui.button(
            self,
            "打开结果",
            lambda: open_result(self.result),
            glyph="open",
            style="quiet",
            width=95,
            height=26,
        )

        self.progress = ui.frame(self)
        self.progress.grid_columnconfigure(0, weight=1)
        self.step = ui.label(self.progress, "", size=12, color=ui.MUTED)
        self.step.grid(row=0, column=0, sticky="w")
        self.percent = ui.label(self.progress, "0.0%", size=13, color=ui.ACCENT, bold=True)
        self.percent.grid(row=0, column=1, sticky="e")
        self.bar = ctk.CTkProgressBar(
            self.progress, height=6, corner_radius=3, progress_color=ui.ACCENT, fg_color=ui.BG
        )
        self.bar.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(7, 0))
        self.bar.set(0)
        self.error = ui.label(self, "", size=12, color=ui.DANGER, wraplength=400, justify="left")

        for widget in (
            self,
            self.cover,
            self.title,
            self.metadata,
            self.summary,
            self.status,
            self.progress,
            self.step,
            self.percent,
            self.bar,
            self.error,
        ):
            widget.bind("<Button-1>", lambda event: select(self))
        self.set_options(options)

    def _fit_name(self, _event):
        # 限制文件名的请求宽度，长路径不会把右侧操作挤出窗口。
        width = self.title.winfo_width()
        if width <= 1:
            return
        name = self.path.name
        available = width * 24 / max(1, self.title.winfo_height()) - 6
        measure = self.title.cget("font").measure
        if measure(name) > available:
            end = "…" + self.path.suffix
            low, high = 0, len(self.path.stem)
            while low < high:
                mid = (low + high + 1) // 2
                if measure(name[:mid] + end) <= available:
                    low = mid
                else:
                    high = mid - 1
            name = name[:low] + end
        if name != self.title.cget("text"):
            self.title.configure(text=name)

    def set_info(self, info: MediaInfo):
        self.metadata.configure(text=info.description)
        if info.cover:
            try:
                self.cover.configure(image=_cover(info.cover))
            except (OSError, ValueError):
                pass

    def set_options(self, options: TaskOptions):
        self.options = options
        color = ui.VIOLET if options.mode == SEPARATE else ui.ACCENT
        self.summary.configure(text=options.summary, text_color=color)
        if self._failed:
            self.error.grid_remove()
            self._failed = False
            self.status.configure(text="待处理", text_color=ui.SUBTLE)

    def select(self, selected: bool):
        self.configure(
            fg_color=ui.SELECTED if selected else ui.FIELD,
            border_color=ui.ACCENT if selected else ui.BORDER,
        )

    def lock(self, busy: bool):
        self.remove_button.configure(state="disabled" if busy else "normal")
        if self.result:
            return
        if busy:
            self._failed = False
            self.error.grid_remove()
            if self._tick is not None:
                self.after_cancel(self._tick)
                self._tick = None
            self._target = 0
            self.bar.set(0)
            self.percent.configure(text="0.0%")
            self.status.configure(text="排队中", text_color=ui.MUTED)
        elif not self._failed:
            if self.progress.winfo_manager():
                self.status.configure(text="已停止", text_color=ui.MUTED)
            else:
                self.status.configure(text="待处理", text_color=ui.SUBTLE)
            self.progress.grid_remove()

    def fail(self, reason: str):
        self._failed = True
        self.progress.grid_remove()
        self.status.configure(text="需检查", text_color=ui.DANGER)
        self.error.configure(text=reason)
        self.error.grid(row=2, column=0, columnspan=4, padx=16, pady=(0, 14), sticky="ew")

    def update_progress(self, event: Update):
        if event.failed:
            self.fail(event.label)
            return
        if not self.progress.winfo_manager():
            self.progress.grid(row=2, column=0, columnspan=4, sticky="ew", padx=16, pady=(0, 15))
            self.status.configure(text="处理中", text_color=ui.ACCENT)
        self.step.configure(text=event.label)
        self._target = max(self._target, event.fraction)
        if event.result:
            self.result = event.result
            self.status.grid_remove()
            self.open_button.grid(row=1, column=2, sticky="e", padx=4, pady=(0, 10))
        if self._tick is None:
            self._advance()

    def _advance(self):
        current = self.bar.get()
        step = min(0.018, max(0.001, (self._target - current) * 0.22))
        value = min(self._target, current + step)
        self.bar.set(value)
        self.percent.configure(text=f"{int(value * 1000 + 1e-8) / 10:.1f}%")
        self._tick = self.after(16, self._advance) if value < self._target else None

    def destroy(self):
        if self._tick is not None:
            self.after_cancel(self._tick)
        super().destroy()
