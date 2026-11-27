"""聊天页的两条速度显示契约（NInfer 专用）。

1. 生成过程中：NInfer 只有一条 5 s 窗口的吞吐线，里面没有 prompt / 累计
   token。硬套完整模板会输出一串 "-"，所以走单独的「生成中 · Xs · Y t/s
   （近 5 秒）」文案。
2. 收尾那一刻：引擎的 `req# done` 偶尔比 SSE 的 [DONE] 晚几毫秒被解析到，
   这时不能立刻把 footer 清掉，要先重试几次；重试仍拿不到才认命隐藏。
"""

import time

import pytest
from PySide6.QtWidgets import QApplication, QLabel

from lmloader.gui.pages import chat as chat_mod


class FakeApi:
    base_url = "http://127.0.0.1:1"
    token = ""

    def __init__(self, metrics):
        self.metrics = metrics
        self.ctx_size = "32768"
        self.calls = 0

    def _headers(self):
        return {}

    def get_loaded_models(self):
        self.calls += 1
        metrics = self.metrics(self.calls) if callable(self.metrics) else self.metrics
        return [{
            "model": {"name": "probe-model"},
            "port": 8100,
            "engine_slot": "ninfer",
            "engine_kind": "ninfer",
            "ctx_size": self.ctx_size,
            "metrics": dict(metrics),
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
    monkeypatch.setattr(chat_mod, "run_in_thread", lambda fn, ok, err: ok(fn()))
    # 重试走 300 ms 定时器，测试里直接同步执行，免得等真实事件循环。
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
    page._stream_started_at = time.time() - 6.0
    page._stream_generation = 1
    page._stats_final_retries = 0
    return page, conv


def _stats_label(page):
    return page._message_rows[-1].findChild(QLabel, "messageStats")


def test_live_window_renders_a_dedicated_line(qapp, monkeypatch):
    api = FakeApi({"ts": time.time(), "tg": 84.1, "tg_3s": 84.1, "live": True})
    page, _ = _make_page(monkeypatch, api)
    page._is_streaming = True

    page._poll_generation_stats()

    text = _stats_label(page).text()
    assert "84.1" in text, text
    assert "近 2 秒" in text, f"实时窗口没标注口径，会被当成整段均值：{text}"
    assert "提示词 -" not in text, "实时行不该套完整模板输出一串 -"


def test_live_metrics_do_not_impersonate_a_finished_request(qapp, monkeypatch):
    """final 轮询拿到实时快照时，不能显示成最终速度。"""
    api = FakeApi({"ts": time.time(), "tg": 84.1, "tg_3s": 84.1, "live": True})
    page, conv = _make_page(monkeypatch, api)
    page._is_streaming = False

    page._poll_generation_stats(final=True)

    text = _stats_label(page).text()
    assert "已生成" not in text, f"实时快照被当成收尾统计了：{text}"


def test_final_poll_retries_then_keeps_the_real_numbers(qapp, monkeypatch):
    """第 1 次只有实时快照，第 2 次引擎收尾行已到 —— 必须显示收尾数。"""
    def metrics(call):
        if call == 1:
            return {"ts": time.time(), "tg": 90.0, "live": True}
        return {"ts": time.time(), "prompt_tokens": 25, "gen_tokens": 400,
                "tg_final": 141.3, "prompt_tps": 479.7}

    api = FakeApi(metrics)
    page, _ = _make_page(monkeypatch, api)
    page._is_streaming = False

    page._poll_generation_stats(final=True)

    text = _stats_label(page).text()
    assert "141.3" in text and "400" in text, text
    assert "近 2 秒" not in text


def test_final_poll_gives_up_after_three_retries(qapp, monkeypatch):
    api = FakeApi(lambda call: {"ts": time.time(), "tg": 90.0, "live": True})
    page, _ = _make_page(monkeypatch, api)
    page._is_streaming = False

    page._poll_generation_stats(final=True)

    assert api.calls == 4, f"应当 1 次首发 + 3 次重试，实际 {api.calls}"
    assert _stats_label(page).isHidden(), "拿不到收尾统计时不该留假数"
