"""Subtitle Studio Pro 桌面程序入口。"""

import logging
import sys
from logging.handlers import RotatingFileHandler

import customtkinter as ctk

from core.config import ROOT, prepare_environment
from ui.application import ModernVideoTranslator


def main() -> None:
    prepare_environment()
    handlers = [
        RotatingFileHandler(
            ROOT / "error_log.txt", maxBytes=2_000_000, backupCount=2, encoding="utf-8", delay=True
        )
    ]
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        handlers=handlers,
    )
    ctk.set_appearance_mode("dark")
    app = ModernVideoTranslator()
    app.mainloop()


if __name__ == "__main__":
    main()
