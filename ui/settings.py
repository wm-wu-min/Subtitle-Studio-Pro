"""全局偏好设置。对话框关闭前不改动运行中的配置。"""

from dataclasses import replace
from tkinter import filedialog

import customtkinter as ctk

from core.config import MODELS, Preferences, context_percentage

from . import design as ui


class SettingsWindow(ctk.CTkToplevel):
    def __init__(self, master, prefs: Preferences, on_save):
        super().__init__(master)
        self.prefs = prefs
        self.on_save = on_save
        self.title("偏好设置 · Subtitle Studio Pro")
        self.geometry("580x640")
        self.minsize(480, 440)
        self.configure(fg_color=ui.BG)
        self.transient(master)
        self.bind("<Escape>", lambda event: self.destroy())

        bar = ui.frame(self)
        bar.pack(side="bottom", fill="x", padx=22, pady=16)
        ui.button(bar, "保存设置", self.save, style="primary", width=112, height=38).pack(side="right")
        ui.button(bar, "取消", self.destroy, style="quiet", width=70).pack(side="right", padx=8)
        ui.label(self, "偏好设置", size=21, bold=True, height=32).pack(anchor="w", padx=24, pady=(20, 14))
        area = ui.scroll(self)
        area.pack(fill="both", expand=True, padx=16)
        body = ui.frame(area)
        body.pack(fill="x", padx=(18, 8), pady=16)
        self._context(body)
        ui.rule(body)
        self._prompts(body)
        ui.rule(body)
        self._models(body)
        self.after(120, self._activate)

    def _activate(self):
        if self.winfo_viewable():
            self.grab_set()
            self.focus_set()

    def _context(self, body):
        title = ui.frame(body)
        title.pack(fill="x")
        ui.label(title, "上下文参考", size=15, bold=True).pack(side="left")
        self.percent = ui.label(title, "", size=14, bold=True, color=ui.ACCENT)
        self.percent.pack(side="right")
        self.slider = ctk.CTkSlider(
            body,
            from_=0,
            to=100,
            number_of_steps=100,
            fg_color=ui.BORDER,
            progress_color=ui.ACCENT,
            button_color=ui.ACCENT,
            button_hover_color=ui.ACCENT_HOVER,
            command=self._set_percent,
        )
        self.slider.pack(fill="x", pady=(12, 5))
        ui.label(body, "按整份字幕的段数计算，实际范围取决于模型容量。", size=12, color=ui.MUTED).pack(
            anchor="w"
        )
        self.correct = ctk.BooleanVar(self, value=self.prefs.correct_source)
        self.review = ctk.BooleanVar(self, value=self.prefs.review_translation)
        self.correction = ui.switch(body, "校对听写原文", self.correct)
        self.correction.pack(anchor="w", pady=(14, 10))
        ui.switch(body, "复核译文", self.review).pack(anchor="w")
        self.slider.set(self.prefs.context_percent)
        self._set_percent(self.prefs.context_percent)

    def _set_percent(self, value):
        percent = context_percentage(value)
        hint = {0: "仅当前句  ·  ", 100: "尽量参考全篇  ·  "}.get(percent, "")
        self.percent.configure(text=f"{hint}{percent}%")
        self.correction.configure(state="normal" if percent else "disabled")

    def _prompts(self, body):
        ui.label(body, "参考词表", size=15, bold=True).pack(anchor="w")
        ui.label(body, "用逗号分隔。支持“原词=译法”，听写只读取原词。", size=12, color=ui.MUTED).pack(
            anchor="w", pady=(3, 7)
        )
        self.glossary = ui.entry(body, placeholder_text="人名、术语、容易听错的短语")
        self.glossary.pack(fill="x")
        if self.prefs.whisper_prompt:
            self.glossary.insert(0, self.prefs.whisper_prompt)
        ui.label(body, "自定义翻译提示词", size=14, bold=True).pack(anchor="w", pady=(16, 7))
        self.prompt = ctk.CTkTextbox(
            body,
            height=86,
            font=ui.font(),
            fg_color=ui.FIELD,
            text_color=ui.TEXT,
            border_width=1,
            border_color=ui.BORDER,
            corner_radius=8,
            wrap="char",
        )
        self.prompt.pack(fill="x")
        self.prompt.insert("1.0", self.prefs.custom_prompt)

    def _models(self, body):
        ui.label(body, "本地翻译模型 · GGUF", size=15, bold=True).pack(anchor="w", pady=(0, 8))
        path_row = ui.frame(body)
        path_row.pack(fill="x")
        ui.button(path_row, "浏览", self.browse, width=64).pack(side="right", padx=(10, 0))
        self.model = ui.entry(path_row, placeholder_text="留空使用项目默认模型")
        self.model.pack(fill="x", expand=True)
        if self.prefs.llm_path:
            self.model.insert(0, self.prefs.llm_path)
            self.model.xview_moveto(1)
        self.vocals = ctk.BooleanVar(self, value=self.prefs.separate_vocals)
        ui.switch(body, "Demucs 人声分离", self.vocals).pack(anchor="w", pady=(18, 4))
        ui.label(body, "仅用于纯音频生成 LRC。视频字幕始终跳过分离。", size=12, color=ui.MUTED).pack(
            anchor="w"
        )

    def browse(self):
        path = filedialog.askopenfilename(
            parent=self,
            title="选择翻译模型",
            initialdir=str(MODELS),
            filetypes=[("GGUF 模型", "*.gguf"), ("所有文件", "*.*")],
        )
        if path:
            self.model.delete(0, "end")
            self.model.insert(0, path)
            self.model.xview_moveto(1)

    def save(self):
        updated = replace(
            self.prefs,
            llm_path=self.model.get().strip(),
            whisper_prompt=self.glossary.get().strip(),
            custom_prompt=self.prompt.get("1.0", "end-1c").strip(),
            context_percent=context_percentage(self.slider.get()),
            correct_source=self.correct.get(),
            review_translation=self.review.get(),
            separate_vocals=self.vocals.get(),
        )
        if self.on_save(updated):
            self.destroy()
