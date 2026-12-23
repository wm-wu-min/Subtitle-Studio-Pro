"""主窗口。收集任务设置、管理文件队列，并在主线程消费工作消息。"""

import os
import subprocess
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
from tkinter import TclError, filedialog, messagebox

import customtkinter as ctk

from core.audio_extractor import MEDIA_EXTENSIONS
from core.config import INPUT, OUTPUT, ROOT, WHISPER_MODELS, Preferences
from core.jobs import Job, TaskOptions
from core.media import MediaInfo, inspect_media
from core.pipeline import Update, process_batch
from core.translator import release_translation_models

from . import design as ui
from .inspector import Inspector
from .queue_view import EmptyQueue, TaskRow
from .settings import SettingsWindow

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:
    TkinterDnD = None

if TkinterDnD:

    class Window(ctk.CTk, TkinterDnD.DnDWrapper):
        def __init__(self):
            super().__init__()
            try:
                self.TkdndVersion = TkinterDnD._require(self)
                self.drop_target_register(DND_FILES)
                self.dnd_bind("<<Drop>>", lambda event: self.add_files(self.tk.splitlist(event.data)))
                self.drag_enabled = True
            except (RuntimeError, TclError):
                self.drag_enabled = False
else:

    class Window(ctk.CTk):
        drag_enabled = False


class ModernVideoTranslator(Window):
    def __init__(self):
        super().__init__()
        self.title("Subtitle Studio Pro")
        self.configure(fg_color=ui.BG)
        scale = self._get_window_scaling()
        width = max(910, min(1220, round(self.winfo_screenwidth() / scale) - 72))
        height = max(510, min(790, round(self.winfo_screenheight() / scale) - 104))
        self.geometry(f"{width}x{height}")
        self.minsize(910, 510)
        if sys.platform == "win32" and (ROOT / "icon.ico").is_file():
            try:
                self.iconbitmap(str(ROOT / "icon.ico"))
            except TclError:
                pass

        self.prefs = Preferences.load()
        os.environ["LOCAL_GEMMA_PATH"] = self.prefs.llm_path
        self.whisper = ctk.StringVar(self, value=self.prefs.whisper_model)
        self.output = OUTPUT
        self.rows: list[TaskRow] = []
        self.selected: TaskRow | None = None
        self.defaults = TaskOptions()
        self.busy = False
        self.closing = False
        self.stop = Event()
        self.messages: SimpleQueue[Update | None] = SimpleQueue()
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="media-info")
        self.previews: dict[TaskRow, Future[MediaInfo]] = {}
        self.settings = None

        self._build_header()
        self._build_footer()
        self._build_workspace()
        self._sync_controls()
        self.bind("<Control-o>", lambda event: self.add_videos())
        self.bind("<Control-Return>", lambda event: self.start() if not self.busy else None)
        self.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.after(60, self._drain)

    def _build_header(self):
        header = ui.frame(self)
        header.pack(fill="x", padx=26, pady=(18, 16))
        logo = ui.label(
            header,
            "",
            image=ui.icon("wave", ui.INK, 26),
            width=42,
            height=42,
            anchor="center",
            fg_color=ui.ACCENT,
            corner_radius=12,
        )
        logo.pack(side="left")
        ui.label(header, "Subtitle Studio", size=22, bold=True).pack(side="left", padx=(12, 7))
        ui.label(
            header,
            "PRO",
            size=11,
            bold=True,
            color=ui.ACCENT,
            fg_color=ui.TINT,
            corner_radius=6,
            anchor="center",
            width=41,
            height=22,
        ).pack(side="left", pady=(3, 0))
        self.settings_button = ui.button(
            header, "偏好设置", self.open_settings, glyph="settings", width=112
        )
        self.settings_button.pack(side="right")
        self.model_menu = ui.menu(header, WHISPER_MODELS, self.whisper, self._save_model, width=164)
        self.model_menu.pack(side="right", padx=(10, 14))
        ui.label(header, "听写模型", size=12, color=ui.MUTED).pack(side="right")

    def _build_footer(self):
        footer = ui.frame(self, ui.PANEL)
        footer.pack(side="bottom", fill="x")
        ui.frame(footer, ui.BORDER, height=1).pack(fill="x")
        controls = ui.frame(footer)
        controls.pack(fill="x", padx=26, pady=15)
        self.start_button = ui.button(
            controls,
            "开始处理",
            self.toggle_processing,
            glyph="play",
            width=148,
            height=43,
            style="primary",
        )
        self.start_button.pack(side="right")
        self.counter = ui.label(controls, "", color=ui.MUTED, size=12)
        self.counter.pack(side="right", padx=(12, 18))
        ui.button(
            controls, "", lambda: self._open(self.output), style="quiet", width=38, glyph="folder"
        ).pack(side="left", padx=(0, 6))
        self.change_button = ui.button(controls, "更改", self.choose_output_dir, style="normal", width=58)
        self.change_button.pack(side="right")
        path = ui.frame(controls, height=44)
        path.pack(side="left", fill="x", expand=True, padx=(0, 10))
        path.pack_propagate(False)
        ui.label(path, "输出目录", size=12, color=ui.SUBTLE).pack(anchor="w")
        self.path_label = ui.label(path, "", color=ui.TEXT, cursor="hand2", width=1)
        self.path_label.pack(fill="x")
        self.path_label.bind("<Button-1>", lambda event: self._open(self.output))
        self._display_path()

    def _build_workspace(self):
        area = ui.frame(self)
        area.pack(fill="both", expand=True, padx=24, pady=(0, 18))
        area.grid_columnconfigure(0, weight=1)
        area.grid_rowconfigure(0, weight=1)
        self.inspector = Inspector(area, self._change_options, self._apply_all, self.open_settings)
        self.inspector.configure(width=360)
        self.inspector.pack_propagate(False)
        self.inspector.grid(row=0, column=1, sticky="ns", padx=(16, 0))

        queue = ui.frame(area, ui.PANEL, radius=16, border_width=1, border_color=ui.BORDER)
        queue.grid(row=0, column=0, sticky="nsew")
        queue.grid_columnconfigure(0, weight=1)
        queue.grid_rowconfigure(1, weight=1)
        heading = ui.frame(queue)
        heading.grid(row=0, column=0, padx=20, pady=(16, 12), sticky="ew")
        ui.label(heading, "任务队列", size=17, bold=True).pack(side="left")
        self.count = ui.label(
            heading,
            "0",
            size=12,
            color=ui.MUTED,
            fg_color=ui.FIELD,
            width=30,
            height=23,
            corner_radius=7,
            anchor="center",
        )
        self.count.pack(side="left", padx=9)
        self.add_button = ui.button(
            heading, "导入文件", self.add_videos, width=108, glyph="plus", style="tint"
        )
        self.add_button.pack(side="right")
        self.clear_button = ui.button(heading, "清空", self.clear_tasks, width=57, style="quiet")
        self.clear_button.pack(side="right", padx=7)
        self.files = ui.scroll(queue)
        self.files.grid(row=1, column=0, padx=(14, 5), pady=(0, 14), sticky="nsew")
        self.files.grid_columnconfigure(0, weight=1)
        self.empty = EmptyQueue(queue, self.add_videos, self.drag_enabled)
        self.empty.grid(row=1, column=0, padx=12, pady=(0, 12), sticky="nsew")

    def _display_path(self):
        value = str(self.output)
        if len(value) > 49:
            value = value[:11] + " … " + value[-34:]
        self.path_label.configure(text=value)

    def _open(self, path: Path):
        try:
            target = path if path.is_dir() else path.parent
            if sys.platform == "win32":
                os.startfile(target)
            else:
                subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(target)])
        except OSError as exc:
            messagebox.showerror("无法打开目录", str(exc), parent=self)

    def choose_output_dir(self):
        folder = filedialog.askdirectory(parent=self, title="选择输出目录", initialdir=str(self.output))
        if folder:
            self.output = Path(folder)
            self._display_path()

    def _save_model(self, model):
        if not self._save_prefs(replace(self.prefs, whisper_model=model)):
            self.whisper.set(self.prefs.whisper_model)

    def _save_prefs(self, updated: Preferences) -> bool:
        try:
            updated.save()
        except OSError as exc:
            messagebox.showerror("无法保存设置", str(exc), parent=self)
            return False
        if updated.llm_path != self.prefs.llm_path:
            release_translation_models()
            os.environ["LOCAL_GEMMA_PATH"] = updated.llm_path
        self.prefs = updated
        self._show_options()
        return True

    def open_settings(self):
        if self.busy:
            return
        if self.settings and self.settings.winfo_exists():
            self.settings.focus_set()
        else:
            self.settings = SettingsWindow(self, self.prefs, self._save_prefs)

    def add_videos(self):
        if not self.busy:
            files = filedialog.askopenfilenames(
                parent=self,
                title="导入影音文件",
                initialdir=str(INPUT),
                filetypes=[("影音文件", " ".join("*" + ext for ext in MEDIA_EXTENSIONS))],
            )
            self.add_files(files)

    def add_files(self, paths):
        if self.busy:
            return
        first = len(self.rows)
        for source in paths:
            path = Path(source)
            if path.suffix.lower() not in MEDIA_EXTENSIONS or not path.is_file():
                continue
            row = TaskRow(self.files, path, self.defaults, self.select, self.remove_task, self._open)
            row.grid(row=len(self.rows), column=0, sticky="ew", padx=(1, 4), pady=(0, 9))
            self.rows.append(row)
            self.previews[row] = self.pool.submit(inspect_media, path)
        if len(self.rows) > first:
            self.empty.grid_remove()
            self.select(self.rows[first])
            self._sync_controls()

    def select(self, row: TaskRow | None):
        if self.selected is not None:
            self.selected.select(False)
        self.selected = row
        if row is not None:
            row.select(True)
        self._show_options()

    def _show_options(self):
        current = self.selected
        options = current.options if current else self.defaults
        title = f"任务参数  ·  {self.rows.index(current) + 1:02d}" if current else "默认参数"
        self.inspector.load(
            options,
            percent=self.prefs.context_percent,
            title=title,
            locked=self.busy or bool(current and current.result),
            batch=sum(row.result is None for row in self.rows) > 1,
        )

    def _change_options(self, options):
        if self.selected is None:
            self.defaults = options
        elif not self.busy and not self.selected.result:
            self.selected.set_options(options)

    def _apply_all(self):
        if self.busy or not self.selected:
            return
        options = self.selected.options
        for row in self.rows:
            if not row.result:
                row.set_options(options)

    def remove_task(self, row):
        if self.busy:
            return
        index = self.rows.index(row)
        self.rows.pop(index)
        if row in self.previews:
            self.previews.pop(row).cancel()
        if row is self.selected:
            self.selected = None
            self.select(self.rows[min(index, len(self.rows) - 1)] if self.rows else None)
        row.destroy()
        for i, item in enumerate(self.rows):
            item.grid(row=i, column=0, sticky="ew", padx=(1, 4), pady=(0, 9))
        self._sync_controls()

    def clear_tasks(self):
        if self.busy:
            return
        for future in self.previews.values():
            future.cancel()
        self.previews.clear()
        for row in self.rows:
            row.destroy()
        self.rows.clear()
        self.selected = None
        self._sync_controls()

    def _sync_controls(self):
        state = "disabled" if self.busy else "normal"
        for widget in (self.model_menu, self.settings_button, self.change_button, self.add_button):
            widget.configure(state=state)
        self.clear_button.configure(state=state if self.rows else "disabled")
        self.count.configure(text=str(len(self.rows)))
        if not self.rows:
            self.empty.grid()
        self._show_options()
        self._update_count()
        if self.busy:
            self.start_button.configure(
                text="停止处理",
                state="normal",
                image=ui.icon("stop", ui.DANGER),
                text_color=ui.DANGER,
                fg_color=ui.DANGER_BG,
                hover_color="#583237",
            )
        else:
            ready = any(not row.result for row in self.rows)
            self.start_button.configure(
                text="开始处理",
                state="normal" if ready else "disabled",
                fg_color=ui.ACCENT if ready else ui.FIELD,
                hover_color=ui.ACCENT_HOVER,
                text_color=ui.INK,
                image=ui.icon("play", ui.INK if ready else ui.SUBTLE),
            )

    def _update_count(self):
        done = sum(row.result is not None for row in self.rows)
        self.counter.configure(text=f"已完成  {done} / {len(self.rows)}" if self.rows else "等待导入")

    def toggle_processing(self):
        if self.busy:
            self.stop.set()
            self.start_button.configure(state="disabled", text="正在停止")
        else:
            self.start()

    def start(self):
        jobs = {i: Job(row.path, row.options) for i, row in enumerate(self.rows) if not row.result}
        if self.busy or not jobs:
            return
        for index, job in jobs.items():
            try:
                job.options.validate()
            except ValueError as exc:
                row = self.rows[index]
                self.select(row)
                row.fail(str(exc))
                return
        self.busy = True
        self.stop.clear()
        for row in self.rows:
            row.lock(True)
        self._sync_controls()
        Thread(
            target=process_batch,
            args=(jobs, self.output, self.prefs, self.stop, self.messages),
            name="media-worker",
            daemon=True,
        ).start()

    def _drain(self):
        for row, future in list(self.previews.items()):
            if future.done():
                self.previews.pop(row)
                if future.exception():
                    row.set_info(MediaInfo("无法读取媒体信息", None))
                else:
                    row.set_info(future.result())
        # 每帧限制消息数量，保留界面重绘和停止按钮的响应时间。
        for _ in range(80):
            try:
                event = self.messages.get_nowait()
            except Empty:
                break
            if event is None:
                self.busy = False
                if self.closing:
                    self.on_closing()
                    return
                for row in self.rows:
                    row.lock(False)
                self._sync_controls()
                break
            self.rows[event.index].update_progress(event)
            if event.result:
                self._update_count()
        self.after(32 if self.busy else 130, self._drain)

    def on_closing(self):
        if self.busy:
            self.closing = True
            self.toggle_processing()
            return
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.destroy()
