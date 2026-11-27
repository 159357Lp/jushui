"""Probe: timeline of the chat footer during a LONG NInfer generation.

Answers two questions at once:
  1. does the footer show any live speed while streaming?
  2. does the final footer survive (or get lost) for a multi-hundred-token answer?
"""
from __future__ import annotations

import sys
import time

from PySide6.QtWidgets import QApplication, QLabel

from lmloader.gui.api_client import LMLoaderAPI
from lmloader.gui.pages import chat as chat_mod

MODEL = "Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer"
PROMPT = "写一段 600 字左右的中文说明，介绍变压器的工作原理，分三段。"


def main() -> int:
    app = QApplication.instance() or QApplication([])
    chat_mod.ChatPage._init_chat_db = lambda self: None
    chat_mod.ChatPage._load_models = lambda self: None

    page = chat_mod.ChatPage(LMLoaderAPI())
    page.resize(900, 700)
    conv = {
        "title": "probe",
        "model_name": MODEL,
        "system_prompt": "",
        "messages": [{"role": "user", "content": PROMPT}],
    }
    page.conversations = [conv]
    page.current_conv_id = 0
    page._render_messages()
    page._db_ready = False
    page._model_loaded_map = {MODEL: True}

    page._do_send(conv, PROMPT, MODEL)

    t0 = time.time()
    seen: list[tuple[float, int, str]] = []
    last = None
    while page._is_streaming and time.time() - t0 < 240:
        app.processEvents()
        time.sleep(0.05)
        cur = conv["messages"][-1].get("_stats")
        n = len(conv["messages"][-1].get("content") or "")
        if cur != last:
            seen.append((round(time.time() - t0, 2), n, cur or ""))
            last = cur

    print("== footer timeline ==")
    for t, n, s in seen:
        print(f"  t={t:6.2f}s  chars={n:5d}  footer={s}")

    deadline = time.time() + 15
    while time.time() < deadline:
        app.processEvents()
        time.sleep(0.05)
        if conv["messages"][-1].get("_stats"):
            break

    msg = conv["messages"][-1]
    lbl = page._message_rows[-1].findChild(QLabel, "messageStats")
    print("\n== final ==")
    print("  chars:", len(msg.get("content") or ""))
    print("  _stats:", repr(msg.get("_stats")))
    print("  label :", repr(lbl.text()) if lbl else None, "visible:",
          (not lbl.isHidden()) if lbl else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
