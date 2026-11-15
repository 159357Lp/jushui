"""发送那一趟不许再拆整页气泡。

主理人报"发送时有删除的小框一闪而过"。逐帧差分（_pydiag/send_flash_probe.py）
量到的真相：``_do_send`` 一次发送里调了两回 ``_render_messages``，每回都把已有
气泡 hide + setParent(None) + deleteLater，新建的行要再过一轮事件循环才落画，
中间那一帧整块转录区的内容像素是 0——"小框"是被删掉的气泡本体，不是删除按钮。

修完的不变量（这里逐条钉住）：
  * 发送只追加新行，不整篇重建，已有行的对象身份与布局位置都不许动；
  * 新行插在末尾 stretch 之前，否则滚到底也看不见它；
  * 追加对不上账（切了会话 / 消息被删过）时退回整篇重建，不能画错转录；
  * 最后一条判据是反向对照：把实现换回整篇重建，前面的身份断言必须失败——
    否则它只是"恰好没坏"，守不住任何东西。
"""

import pytest
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication, QLabel, QWidget

from lmloader.gui.pages import chat as chat_mod


class FakeApi:
    base_url = "http://127.0.0.1:1"
    token = ""

    def _headers(self):
        return {}

    def get_loaded_models(self):
        return []

    def list_models(self):
        return [{"name": "probe-model"}]

    def list_conversations(self):
        return []


class SilentWorker(chat_mod.ChatStreamWorker):
    """照抄类型（moveToThread 要真 QObject），但 run 一个字节都不发。"""

    def run(self):
        pass


class UnstartedThread(QThread):
    def start(self, *a, **kw):
        pass


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _make_page(monkeypatch):
    monkeypatch.setattr(chat_mod.ChatPage, "_load_models", lambda self: None)
    monkeypatch.setattr(chat_mod.ChatPage, "_init_chat_db", lambda self: None)
    monkeypatch.setattr(chat_mod, "ChatStreamWorker", SilentWorker)
    monkeypatch.setattr(chat_mod, "QThread", UnstartedThread)
    page = chat_mod.ChatPage(FakeApi())
    page.resize(900, 700)
    page._db_ready = False          # 判据不落真库
    conv = {
        "title": "probe", "model_name": "probe-model", "system_prompt": "",
        "messages": [
            {"role": "user", "content": "问题"},
            {"role": "assistant", "content": "回答", "_model": "probe-model"},
        ],
    }
    page.conversations = [conv]
    page.current_conv_id = 0
    page.model_combo.addItem("probe-model", "probe-model")
    page._render_messages()
    page._stream_render_timer.stop()
    page._stats_timer.stop()
    return page, conv


def _record_renders(page):
    renders = []
    original = page._render_messages

    def wrapped(*a, **kw):
        renders.append(1)
        return original(*a, **kw)

    page._render_messages = wrapped
    return renders


def _body_text(row):
    body = row.findChild(QLabel, "messageBody")
    return body.text() if body is not None else ""


def test_send_appends_two_rows_and_calls_no_full_rebuild(qapp, monkeypatch):
    page, conv = _make_page(monkeypatch)
    renders = _record_renders(page)

    page._do_send(conv, "及", "probe-model")

    assert renders == [], "发送这一趟仍走了整篇重建"
    assert len(page._message_rows) == len(conv["messages"]) == 4
    assert _body_text(page._message_rows[2]) == "及"
    assert _body_text(page._message_rows[3]) == ""


def test_existing_rows_keep_their_object_and_layout_position(qapp, monkeypatch):
    page, conv = _make_page(monkeypatch)
    old = list(page._message_rows)
    before = [page.chat_messages_layout.indexOf(row) for row in old]

    page._do_send(conv, "及", "probe-model")

    assert [page.chat_messages_layout.indexOf(row) for row in old] == before, (
        "已有气泡被拆掉过（hide/setParent 会让 indexOf 变 -1 或移位）")
    assert all(not row.isHidden() for row in old), "已有气泡在发送那一瞬被 hide 了"


def test_new_rows_go_above_the_trailing_stretch(qapp, monkeypatch):
    page, conv = _make_page(monkeypatch)
    layout = page.chat_messages_layout
    assert layout.itemAt(layout.count() - 1).spacerItem() is not None, (
        "末尾 stretch 不在，_insert_message_row 的分支就白测了")

    page._do_send(conv, "及", "probe-model")

    for row in page._message_rows[2:]:
        assert layout.indexOf(row) < layout.count() - 1, "新气泡排到了 stretch 后面"


def test_two_appends_in_a_row_stay_in_lockstep(qapp, monkeypatch):
    """连续两次追加：行序必须和消息序逐条对齐，第二趟照样不许重建。"""
    page, conv = _make_page(monkeypatch)
    conv["messages"].append({"role": "user", "content": "第二句"})
    page._append_new_message_rows(conv)
    renders = _record_renders(page)

    conv["messages"].append({"role": "assistant", "content": "第二条回答",
                             "_model": "probe-model"})
    page._append_new_message_rows(conv)

    assert renders == [], "第二趟追加走了整篇重建"
    assert [_body_text(row) for row in page._message_rows] == [
        "问题", "回答", "第二句", "第二条回答"]


def test_append_falls_back_when_a_different_conversation_is_on_screen(qapp, monkeypatch):
    page, conv = _make_page(monkeypatch)
    other = {
        "title": "other", "model_name": "probe-model", "system_prompt": "",
        "messages": [{"role": "user", "content": "别页"}],
    }
    page.conversations.append(other)
    page.current_conv_id = 1          # 屏上已经是另一页
    page._render_messages()
    conv["messages"].append({"role": "user", "content": "及"})
    renders = _record_renders(page)

    page._append_new_message_rows(conv)

    assert renders == [1], "屏上会话与目标会话不一致时不退回整篇重建，会往别的转录里画行"


def test_append_falls_back_when_rows_outnumber_messages(qapp, monkeypatch):
    page, conv = _make_page(monkeypatch)
    page._message_rows.append(QWidget())   # 模拟消息被删过：行比消息多
    renders = _record_renders(page)

    page._append_new_message_rows(conv)

    assert renders == [1], "行比消息多时不退回重建，追加会永远对不上账"


def test_row_identity_assertion_is_discriminative(qapp, monkeypatch):
    """反向对照：换回旧行为（发送末尾整篇重建），身份断言必须站不住。"""
    page, conv = _make_page(monkeypatch)
    old = list(page._message_rows)
    monkeypatch.setattr(page, "_append_new_message_rows",
                        lambda _conv: page._render_messages())

    page._do_send(conv, "及", "probe-model")

    assert any(page.chat_messages_layout.indexOf(row) < 0 for row in old), (
        "换回整篇重建后旧行还留在布局里——第二条判据是空的")
