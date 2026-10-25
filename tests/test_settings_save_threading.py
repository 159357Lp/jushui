"""设置页保存/导航不得在 UI 线程等待下载配置。

The download-config endpoint waits for ConfigGuardian's approval dialog, which
is driven by the GUI's own event loop. A synchronous call deadlocks the window
until the HTTP timeout — and the theme repaint that was just applied waits too.
"""

import threading
import time

import pytest
from PySide6.QtWidgets import QApplication


class _Api:
    base_url = "http://127.0.0.1:1"
    token = ""

    def _headers(self):
        return {}

    def __init__(self, get_sleeps=0.0):
        self.calls = []
        self.get_sleeps = get_sleeps

    def set_download_config(self, cfg, timeout=310.0):
        self.calls.append(("set", threading.get_ident()))
        time.sleep(0.8)
        return {"status": "ok", "changed": [], "proxy": cfg["proxy"],
                "ollama_dir": cfg["ollama_dir"]}

    def get_download_config(self):
        self.calls.append(("get", threading.get_ident()))
        time.sleep(self.get_sleeps)
        return {"proxy": "", "ollama_dir": "", "detected_ollama_root": ""}


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _page(api, tmp_path, monkeypatch):
    from importlib import import_module

    from lmloader.gui.pages import settings as settings_mod

    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("ui:\n  theme: dark\n", encoding="utf-8")

    class _Box:
        @staticmethod
        def information(*_args, **_kwargs):
            return None

        @staticmethod
        def critical(*_args, **_kwargs):
            return None

    # Patch the module that actually holds the caller. _save_settings now lives in
    # settings_config (the page is split into mixins); patching the façade would
    # silently miss it and the real modal dialog would hang the test.
    holder = import_module(settings_mod.SettingsPage._save_settings.__module__)
    assert hasattr(holder, "QMessageBox"), "no QMessageBox to intercept in " + holder.__name__
    monkeypatch.setattr(holder, "QMessageBox", _Box)
    return settings_mod.SettingsPage(api)


def _wait_for_calls(qapp, api, count, timeout=4.0):
    deadline = time.time() + timeout
    while len(api.calls) < count and time.time() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    return list(api.calls)


def test_save_settings_hands_download_config_to_a_worker(
        qapp, tmp_path, monkeypatch):
    api = _Api()
    page = _page(api, tmp_path, monkeypatch)

    started = time.perf_counter()
    page._save_settings()
    elapsed = time.perf_counter() - started

    assert elapsed < 0.4, f"save blocked the UI thread for {elapsed:.2f}s"
    calls = _wait_for_calls(qapp, api, 2)
    assert len(calls) == 2, calls
    assert all(tid != threading.get_ident() for _name, tid in calls), (
        "download config was requested on the UI thread"
    )


def test_download_config_reload_is_async(qapp, tmp_path, monkeypatch):
    api = _Api(get_sleeps=0.8)
    page = _page(api, tmp_path, monkeypatch)

    started = time.perf_counter()
    page._load_download_config()
    elapsed = time.perf_counter() - started

    assert elapsed < 0.4, f"set_download_config blocked for {elapsed:.2f}s"
    calls = _wait_for_calls(qapp, api, 1)
    assert len(calls) == 1, calls
    assert calls[0][1] != threading.get_ident(), "reload ran on the UI thread"


def test_detected_ollama_path_never_fills_the_editable_field(
        qapp, tmp_path, monkeypatch):
    api = _Api()
    page = _page(api, tmp_path, monkeypatch)

    page._apply_download_config({
        "proxy": "",
        "ollama_dir": "",
        "detected_ollama_root": "D:/ollama/models",
    })

    assert page.dl_ollama_dir.text() == ""
    assert "D:/ollama/models" in page.dl_ollama_detected.text()
