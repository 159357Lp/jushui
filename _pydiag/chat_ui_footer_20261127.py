"""Probe: drive the REAL ChatPage against the live backend and print the footer.

No fakes except chat_db (not needed for the footer): real ApiClient, real
ChatStreamWorker over a real QThread, real backend at 8900. This is the same
path the user's window takes, so whatever shows up here is what they see.
"""
from __future__ import annotations

import sys
import time

from PySide6.QtWidgets import QApplication

from lmloader.gui.api_client import LMLoaderAPI
from lmloader.gui.pages import chat as chat_mod

MODEL = "Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer"
PROMPT = "数到40"


def main() -> int:
    app = QApplication.instance() or QApplication([])

    chat_mod.ChatPage._init_chat_db = lambda self: None
    chat_mod.ChatPage._load_models = lambda self: None

    api = LMLoaderAPI()
    page = chat_mod.ChatPage(api)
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

    # The GUI refuses to send to a model it thinks is unloaded; it is loaded.
    page._model_loaded_map = {MODEL: True}

    page._do_send(conv, PROMPT, MODEL)

    polls = 0
    t0 = time.time()
    while page._is_streaming and time.time() - t0 < 180:
        app.processEvents()
        time.sleep(0.02)
        if int((time.time() - t0) * 10) % 10 == 0:
            continue
    # let the final poll land
    deadline = time.time() + 12
    while time.time() < deadline:
        app.processEvents()
        time.sleep(0.02)
        if conv["messages"][-1].get("_stats"):
            break

    msg = conv["messages"][-1]
    print("content len:", len(msg.get("content") or ""))
    print("_stats repr:", repr(msg.get("_stats")))
    print("_stats empty? ", not bool(msg.get("_stats")))

    from PySide6.QtWidgets import QLabel
    lbl = page._message_rows[-1].findChild(QLabel, "messageStats")
    print("label text:", repr(lbl.text()) if lbl is not None else "<no label>")
    print("label visible:", (not lbl.isHidden()) if lbl is not None else None)

    loaded = api.get_loaded_models()
    for e in loaded:
        print("backend metrics:", {k: e.get("metrics", {}).get(k) for k in
                                  ("ts", "prompt_tokens", "gen_tokens", "tg_final", "tg")
                                  if e.get("metrics")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
