"""生成结束后的滚底判据。

整页重建会先把所有气泡摘下来，滚动范围瞬时塌成 0..0；旧实现只读一次
``maximum()``，落在这个窗口里就把视图钉在顶部。流式期间每 100ms 的重绘
会把它救回来，流一结束定时器停了，错的滚动位置就留住了。

这里直接制造那次塌陷，不依赖真实时序——旧实现没有 rangeChanged 订阅，
值会停在 0；新实现会在范围撑回时跟到底。
"""

import time

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication


class _FakeApi:
    base_url = "http://127.0.0.1:1"
    token = ""

    def _headers(self):
        return {}

    def get_loaded_models(self):
        return []

    def list_conversations(self):
        return []


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _pump(app, ms):
    end = time.time() + ms / 1000
    while True:
        app.processEvents()
        if time.time() >= end:
            break
        time.sleep(0.005)


def _settle(page, qapp, ms=100):
    """Show the rows a painted window would show, then lay them out.

    A test window does not reliably receive the frame that makes Qt show
    newly built rows; without this they stay hidden and the scroll range
    stays 0 for reasons that have nothing to do with the pin under test.
    """
    for row in page._message_rows:
        row.show()
    page.chat_messages_layout.activate()
    page.chat_messages.adjustSize()
    _pump(qapp, ms)


def _long_page(qapp, monkeypatch):
    from lmloader.gui.pages import chat as chat_mod

    monkeypatch.setattr(chat_mod.ChatPage, "_load_models", lambda self: None)
    monkeypatch.setattr(chat_mod.ChatPage, "_init_chat_db", lambda self: None)
    page = chat_mod.ChatPage(_FakeApi())
    page.resize(900, 700)
    page.show()
    # Let the show-time resize render (which sees an empty transcript) finish
    # before adding messages; otherwise it re-renders 120 ms later while the
    # test is already measuring.
    _pump(qapp, 350)

    para = "这是一段很长的历史回答内容。" * 12
    conv = {"title": "t", "model_name": "m", "system_prompt": "", "messages": []}
    for i in range(4):
        conv["messages"].append(
            {"role": "user", "content": f"问题 {i} " + "描述" * 30}
        )
        conv["messages"].append(
            {"role": "assistant",
             "content": "\n\n".join([f"## 小节 {i}"] + [para] * 6)}
        )
    page.conversations = [conv]
    page.current_conv_id = 0
    page._render_messages()
    _settle(page, qapp)
    return page


def test_rebuild_survives_the_range_collapse(qapp, monkeypatch):
    """重建后范围塌成 0..0 再撑开，最终必须仍停在新底部。

    旧实现：singleShot 读到 maximum()==0，值停在 0，撑开后不再跟。
    """
    page = _long_page(qapp, monkeypatch)
    sb = page.chat_scroll.verticalScrollBar()
    assert sb.maximum() > 0, (
        "长对话没有产生可滚动高度，判据无效："
        f"page={page.size().toTuple()} viewport={page.chat_scroll.viewport().size().toTuple()}"
        f" messages={page.chat_messages.size().toTuple()} rows={len(page._message_rows)}"
        f" conv={page.current_conv_id}/{len(page.conversations)}"
        f" visible={page.isVisible()} msg_visible={page.chat_messages.isVisible()}"
        f" hint={page.chat_messages_layout.sizeHint().toTuple()}"
        f" count={page.chat_messages_layout.count()}"
        f" same_layout={page.chat_messages.layout() is page.chat_messages_layout}"
        f" row0={page._message_rows[0].size().toTuple()}"
        f" row0hidden={page._message_rows[0].isHidden()}"
        f" row0hint={page._message_rows[0].sizeHint().toTuple()}"
    )
    sb.setValue(sb.maximum())
    _pump(qapp, 30)

    page._render_messages()          # _on_stream_finished 走的就是这一步
    sb.setRange(0, 0)                # 摘除旧气泡时的真实瞬时状态
    sb.setRange(0, 1000)             # 新布局撑开
    assert sb.value() == 1000, "范围恢复后视图没有跟到底"
    page.close()


def test_pin_expires_so_later_range_changes_leave_the_view_alone(
        qapp, monkeypatch):
    page = _long_page(qapp, monkeypatch)
    _pump(qapp, 600)                 # 钉底窗口（250ms 防抖）早已过去
    sb = page.chat_scroll.verticalScrollBar()
    assert sb.maximum() > 0

    sb.setValue(0)
    sb.setRange(0, sb.maximum() + 200)
    assert sb.value() == 0, "钉底过期后仍把用户拽回底部"
    page.close()


def test_preserve_scroll_cancels_the_pin(qapp, monkeypatch):
    """换肤/改缩放走 preserve_scroll，不能被残留的钉底抢走位置。"""
    page = _long_page(qapp, monkeypatch)
    sb = page.chat_scroll.verticalScrollBar()
    sb.setValue(100)
    _pump(qapp, 20)

    page._render_messages(preserve_scroll=True)
    _settle(page, qapp, 150)
    assert sb.value() == 100, f"preserve_scroll 没回到原位置：{sb.value()}"

    sb.setRange(0, sb.maximum() + 200)
    assert sb.value() == 100, "preserve_scroll 之后范围变化把视图拽走了"
    page.close()
