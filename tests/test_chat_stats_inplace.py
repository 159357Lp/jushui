"""统计轮询不许整页重建。

旧实现里非 final 轮询走 ``_render_stream_update``，final 轮询直接
``_render_messages``：统计标签只在 footer 非空时创建，所以第一次拿到统计
就会把整份对话拆掉重建；生成结束后的 final 轮询再拆一次。两次重建隔十几
毫秒，界面上就是闪一下。

这里直接调 ``_poll_generation_stats``，断言行对象身份不变、统计文本原地
更新；新实现三态：标签初始隐藏、有数据时显示、数据过期时隐藏，且都不重建。
"""

import time

import pytest
from PySide6.QtWidgets import QApplication, QLabel

from lmloader.gui.pages import chat as chat_mod


class FakeApi:
    base_url = "http://127.0.0.1:1"
    token = ""

    def __init__(self):
        self.metrics = {}
        self.ctx_size = "131072"

    def _headers(self):
        return {}

    def get_loaded_models(self):
        return [{
            "model": {"name": "probe-model"},
            "port": 8100,
            "ctx_size": self.ctx_size,
            "metrics": dict(self.metrics),
        }]

    def list_models(self):
        return [{"name": "probe-model"}]

    def list_conversations(self):
        return []


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _make_page(monkeypatch, api):
    monkeypatch.setattr(chat_mod.ChatPage, "_load_models", lambda self: None)
    monkeypatch.setattr(chat_mod.ChatPage, "_init_chat_db", lambda self: None)
    monkeypatch.setattr(
        chat_mod, "run_in_thread", lambda fn, ok, err: ok(fn())
    )
    # final 轮询在拿不到收尾统计时会先重试几次（引擎那条 req# done 偶尔比
    # [DONE] 晚几毫秒）；这里让重试同步跑完，免得等真实事件循环。
    monkeypatch.setattr(
        chat_mod.QTimer, "singleShot", staticmethod(lambda _ms, fn: fn())
    )
    page = chat_mod.ChatPage(api)
    page.resize(900, 700)
    conv = {
        "title": "probe",
        "model_name": "probe-model",
        "system_prompt": "",
        "messages": [
            {"role": "user", "content": "问题"},
            {"role": "assistant", "content": "回答", "_model": "probe-model"},
        ],
    }
    page.conversations = [conv]
    page.current_conv_id = 0
    page._render_messages()
    page._stream_conv = conv
    page._stream_model_name = "probe-model"
    page._stream_started_at = time.time() - 2.0
    page._stream_generation = 1
    return page, conv


def _record_renders(page):
    renders = []
    original = page._render_messages

    def wrapped(preserve_scroll=False):
        renders.append(1)
        return original(preserve_scroll=preserve_scroll)

    page._render_messages = wrapped
    return renders


def _stats_label(page):
    return page._message_rows[-1].findChild(QLabel, "messageStats")


def _live_metrics():
    return {
        "ts": time.time(),
        "prompt_tokens": 1234,
        "gen_tokens": 56,
        "n_gen": 56,
        "tg_final": 33.2,
        "tg_3s": 40.0,
        "prompt_tps": 812.5,
    }


def test_stats_label_exists_hidden_before_stats(qapp, monkeypatch):
    page, _ = _make_page(monkeypatch, FakeApi())
    stats = _stats_label(page)
    assert stats is not None, "统计标签必须在建行时就存在，否则首次统计只能靠重建"
    assert stats.isHidden()
    assert stats.text() == ""


def test_non_final_poll_updates_the_label_without_rebuild(qapp, monkeypatch):
    api = FakeApi()
    page, _ = _make_page(monkeypatch, api)
    api.metrics = _live_metrics()
    page._is_streaming = True
    stats = _stats_label(page)
    ids = [id(row) for row in page._message_rows]
    renders = _record_renders(page)

    page._poll_generation_stats()

    assert renders == [], "非 final 统计轮询触发了整页重建"
    assert [id(row) for row in page._message_rows] == ids
    assert not stats.isHidden()
    assert "56" in stats.text() and "40.0" in stats.text(), stats.text()


def test_final_poll_updates_the_label_without_rebuild(qapp, monkeypatch):
    api = FakeApi()
    page, _ = _make_page(monkeypatch, api)
    api.metrics = _live_metrics()
    page._is_streaming = False
    stats = _stats_label(page)
    ids = [id(row) for row in page._message_rows]
    renders = _record_renders(page)

    page._poll_generation_stats(final=True)

    assert renders == [], "final 统计轮询触发了整页重建"
    assert [id(row) for row in page._message_rows] == ids
    assert not stats.isHidden()
    assert "1,234" in stats.text() and "33.2" in stats.text(), stats.text()


def test_final_poll_without_metrics_hides_label_without_rebuild(qapp, monkeypatch):
    api = FakeApi()
    page, conv = _make_page(monkeypatch, api)
    conv["messages"][-1]["_stats"] = "旧统计"
    page._render_messages()
    stats = _stats_label(page)
    assert not stats.isHidden()
    api.metrics = {"ts": time.time() - 10.0}  # 早于本轮开始，视为没有统计
    page._is_streaming = False
    ids = [id(row) for row in page._message_rows]
    renders = _record_renders(page)

    page._poll_generation_stats(final=True)

    assert renders == [], "final 轮询清空统计时触发了整页重建"
    assert [id(row) for row in page._message_rows] == ids
    assert stats.isHidden()
    assert stats.text() == ""
