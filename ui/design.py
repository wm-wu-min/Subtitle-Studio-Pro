"""应用统一的色板、图标与控件样式。尺寸为逻辑像素。"""

import math
import sys
from functools import lru_cache

import customtkinter as ctk
from PIL import Image, ImageDraw

BG = "#101419"
PANEL = "#181E25"
FIELD = "#242C36"
BORDER = "#303A45"
HOVER = "#323F4C"
TEXT = "#F0F4F7"
MUTED = "#A4B0BF"
SUBTLE = "#8493A6"
ACCENT = "#7EE3C1"
ACCENT_HOVER = "#A1EFD6"
INK = "#10261F"
TINT = "#203B36"
SELECTED = "#1B2D2D"
VIOLET = "#C3AEFF"
DANGER = "#FF9899"
DANGER_BG = "#42282E"
FAMILY = "Microsoft YaHei UI" if sys.platform == "win32" else "TkDefaultFont"


def font(size=13, bold=False, *, family=FAMILY):
    return ctk.CTkFont(family=family, size=size, weight="bold" if bold else "normal")


def frame(parent, color="transparent", radius=0, **kwargs):
    return ctk.CTkFrame(parent, fg_color=color, corner_radius=radius, **kwargs)


def label(parent, text, *, size=13, color=TEXT, bold=False, **kwargs):
    kwargs.setdefault("height", 20)
    kwargs.setdefault("anchor", "w")
    return ctk.CTkLabel(parent, text=text, font=font(size, bold), text_color=color, **kwargs)


def rule(parent):
    frame(parent, BORDER, height=1).pack(fill="x", pady=15)


@lru_cache(maxsize=48)
def icon(name: str, color: str = TEXT, size: int = 18):
    """以 24 单位网格绘制线性图标，避免不同系统的表情字体改变布局。"""
    scale = 5
    image = Image.new("RGBA", (24 * scale, 24 * scale))
    draw = ImageDraw.Draw(image)

    def coords(*values):
        return tuple(round(v * scale) for v in values)

    def line(*points, width=1.8):
        draw.line(coords(*points), fill=color, width=round(width * scale), joint="curve")

    def rect(x1, y1, x2, y2, radius=2, solid=False):
        draw.rounded_rectangle(
            coords(x1, y1, x2, y2),
            radius=round(radius * scale),
            outline=color,
            width=2 * scale,
            fill=color if solid else None,
        )

    if name == "wave":
        for x, h in zip((3, 7.5, 12, 16.5, 21), (3, 6.5, 10, 5, 2.5)):
            rect(x - 1.35, 12 - h, x + 1.35, 12 + h, 1.35, True)
    elif name == "plus":
        line(12, 4, 12, 20)
        line(4, 12, 20, 12)
    elif name == "cross":
        line(5, 5, 19, 19)
        line(19, 5, 5, 19)
    elif name == "play":
        draw.polygon(coords(6, 3, 21, 12, 6, 21), fill=color)
    elif name == "stop":
        rect(5, 5, 19, 19, solid=True)
    elif name == "settings":
        for y, x in ((5, 8), (12, 16), (19, 10)):
            line(2, y, x - 2, y)
            line(x + 2, y, 22, y)
            draw.ellipse(coords(x - 2, y - 2, x + 2, y + 2), outline=color, width=7)
    elif name == "folder":
        line(2, 9, 22, 9, 22, 18, 20, 20, 4, 20, 2, 18, 2, 6, 4, 4, 9, 4, 12, 7, 20, 7, 22, 9)
    elif name == "video":
        rect(2, 4, 22, 20, 3)
        draw.polygon(coords(10, 8, 16, 12, 10, 16), fill=color)
    elif name == "open":
        line(10, 5, 4, 5, 4, 20, 19, 20, 19, 14)
        line(13, 3, 21, 3, 21, 11)
        line(10, 14, 21, 3)
    return ctk.CTkImage(light_image=image, dark_image=image, size=(size, size))


def waveform():
    """空白队列的装饰波形，无外部资源依赖。"""
    image = Image.new("RGBA", (1080, 264))
    draw = ImageDraw.Draw(image)
    for i in range(81):
        t = (i - 40) / 40
        envelope = math.exp(-4 * t * t)
        pulse = 0.30 + 0.45 * math.cos(i * 0.45) ** 2 + 0.25 * math.sin(i * 1.41) ** 2
        h = round(5 + 122 * envelope * pulse)
        x = 20 + 13 * i
        tint = (128, 229, 193) if i < 40 else (153, 179, 246)
        draw.rounded_rectangle(
            (x - 3, 132 - h, x + 3, 132 + h), radius=3, fill=(*tint, int(55 + 200 * envelope))
        )
    return ctk.CTkImage(light_image=image, dark_image=image, size=(270, 66))


def button(parent, text, command, *, width=90, height=34, style="normal", glyph=None, **kwargs):
    bg, hover, fg = {
        "normal": (FIELD, HOVER, TEXT),
        "primary": (ACCENT, ACCENT_HOVER, INK),
        "quiet": ("transparent", FIELD, MUTED),
        "tint": (TINT, "#294D45", ACCENT),
    }[style]
    return ctk.CTkButton(
        parent,
        text=text,
        command=command,
        width=width,
        height=height,
        corner_radius=8,
        fg_color=bg,
        hover_color=hover,
        text_color=fg,
        text_color_disabled=SUBTLE,
        image=icon(glyph, fg, 17) if glyph else None,
        font=font(13, style == "primary"),
        **kwargs,
    )


def menu(parent, values, variable, command=None, width=120):
    return ctk.CTkOptionMenu(
        parent,
        values=list(values),
        variable=variable,
        command=command,
        width=width,
        height=34,
        corner_radius=8,
        fg_color=FIELD,
        button_color=FIELD,
        button_hover_color=HOVER,
        dropdown_fg_color=FIELD,
        dropdown_hover_color=HOVER,
        dropdown_text_color=TEXT,
        text_color=TEXT,
        text_color_disabled=SUBTLE,
        font=font(),
        dropdown_font=font(),
        dynamic_resizing=False,
    )


def tabs(parent, values, variable, command):
    return ctk.CTkSegmentedButton(
        parent,
        values=list(values),
        variable=variable,
        command=command,
        height=37,
        corner_radius=9,
        border_width=3,
        dynamic_resizing=False,
        fg_color=BG,
        selected_color="#30534B",
        selected_hover_color="#366356",
        unselected_color=BG,
        unselected_hover_color=FIELD,
        text_color=TEXT,
        text_color_disabled=MUTED,
        font=font(13, True),
    )


def switch(parent, text, variable, command=None):
    return ctk.CTkSwitch(
        parent,
        text=text,
        variable=variable,
        command=command,
        font=font(),
        fg_color=HOVER,
        progress_color="#388B75",
        button_color=TEXT,
        button_hover_color=ACCENT_HOVER,
        switch_width=38,
        switch_height=21,
        text_color=TEXT,
        text_color_disabled=SUBTLE,
    )


def entry(parent, **kwargs):
    return ctk.CTkEntry(
        parent,
        height=34,
        corner_radius=8,
        fg_color=FIELD,
        border_color=BORDER,
        border_width=1,
        text_color=TEXT,
        font=font(),
        **kwargs,
    )


def scroll(parent, **kwargs):
    return ctk.CTkScrollableFrame(
        parent,
        fg_color=PANEL,
        corner_radius=0,
        scrollbar_fg_color=PANEL,
        scrollbar_button_color=BORDER,
        scrollbar_button_hover_color=HOVER,
        **kwargs,
    )
