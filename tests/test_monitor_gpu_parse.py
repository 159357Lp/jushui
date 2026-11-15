"""驱动更新后资源监控页说"未检测到 GPU"——解析器的锅，不是卡的锅。

实测根因（2026-11-05，驱动 621.14）：`nvidia-smi --query-gpu=temperature.gpu`
从整数变成了带小数（实测 "38.91"），旧解析里的 ``int(parts[4])`` 抛
ValueError，被外层 ``except Exception: pass`` 整块吞掉，于是
``/api/monitor`` 回 ``gpu.available=false``。卡一直是好的：命令行拿到
16303 MiB，规划器的 ``free_vram_mb``（用的 float()）也拿到 14281 MiB。

这里锁三层：
  1. 小数温度照常出卡，整数量纲的记忆字段（温度）仍按四舍五入成 int；
  2. 驱动拒绝上报的**单个**字段（"[N/A]" / "Not Supported"）不许把整张卡
     抹掉，字段本身必须是 None 而不是 0——0 GB 总显存会被下游当成真读数；
     真失败（跑不起来 / 非零退出 / 一行都解析不出来）要留在日志里，不许再静默；
  3. GUI 三态：没卡时显存说明行写"未检测到 GPU"，不许留着上一次"服务离线"
     的残留文案；字段没上报时不许印出 "None%"。

反向对照：把 ``_gpu_number`` 换回旧的 int() 语义，判据 1 必须炸（旧代码外面
那层 except 只是把同一个异常吞成了"没有 GPU"）。
"""

import logging

import pytest
from PySide6.QtWidgets import QApplication

from lmloader.api.routes import monitor as monitor_mod

# 驱动 621.14 的真实输出（本机实测）与驱动 610 时代的整数输出，两种都得吃下。
FRACTIONAL = "NVIDIA GeForce RTX 5080 Laptop GPU, 10, 1616, 16303, 41.34\n"
INTEGER = "NVIDIA GeForce RTX 4090, 45, 8192, 24576, 61\n"
MIXED_UNREPORTED = (
    "NVIDIA GeForce RTX 5080 Laptop GPU, 10, 1616, 16303, 41.34\n"
    "NVIDIA Tesla M40, [N/A], [N/A], Not Supported, [N/A]\n"
)


class _Completed:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def _stub_smi(monkeypatch, stdout="", returncode=0, stderr="", raises=None):
    """顶掉 routes/monitor 里的 subprocess.run，返回它被怎么调的。"""
    calls = []

    def fake_run(cmd, *args, **kwargs):
        calls.append(cmd)
        if raises is not None:
            raise raises
        return _Completed(returncode=returncode, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(monitor_mod.subprocess, "run", fake_run)
    return calls


def test_fractional_temperature_still_returns_the_card(monkeypatch):
    _stub_smi(monkeypatch, stdout=FRACTIONAL)
    info = monitor_mod._get_gpu_info()
    assert info["available"] is True, "小数温度把整张卡吞掉了（就是这次的故障）"
    gpu = info["gpus"][0]
    assert gpu["name"] == "NVIDIA GeForce RTX 5080 Laptop GPU"
    assert gpu["utilization"] == 10.0
    assert gpu["memory_used"] == 1616 and gpu["memory_total"] == 16303
    assert gpu["temperature"] == 41, "温度要四舍五入成 int，面板才不会印 41.34°C"


def test_integer_temperature_from_older_drivers_still_parses(monkeypatch):
    _stub_smi(monkeypatch, stdout=INTEGER)
    info = monitor_mod._get_gpu_info()
    assert info["available"] is True
    assert info["gpus"][0]["temperature"] == 61


def test_unreported_cells_keep_the_card_and_report_none(monkeypatch):
    _stub_smi(monkeypatch, stdout=MIXED_UNREPORTED)
    info = monitor_mod._get_gpu_info()
    assert info["available"] is True
    assert len(info["gpus"]) == 2, "第二张卡的字段没上报，不该整张消失"
    silent = info["gpus"][1]
    # 必须是 None：写成 0 会让下游把"驱动没报"读成"0 MiB 显存"。
    assert silent["utilization"] is None
    assert silent["memory_used"] is None
    assert silent["memory_total"] is None
    assert silent["temperature"] is None
    assert info["gpus"][0]["memory_total"] == 16303, "同批次里能报的字段不许被连累"


def test_nonzero_exit_is_logged_with_the_reason(monkeypatch, caplog):
    _stub_smi(monkeypatch, returncode=1,
              stderr="NVIDIA-SMI has failed because it couldn't communicate with "
                     "the NVIDIA driver.")
    with caplog.at_level(logging.WARNING, logger="lmloader"):
        info = monitor_mod._get_gpu_info()
    assert info == {"available": False, "gpus": []}
    assert "couldn't communicate" in caplog.text, "失败必须留下原因，不许再静默 pass"


def test_missing_binary_is_logged(monkeypatch, caplog):
    _stub_smi(monkeypatch, raises=FileNotFoundError(2, "nvidia-smi not found"))
    with caplog.at_level(logging.WARNING, logger="lmloader"):
        info = monitor_mod._get_gpu_info()
    assert info["available"] is False
    assert "FileNotFoundError" in caplog.text


def test_unparsable_output_is_logged(monkeypatch, caplog):
    _stub_smi(monkeypatch, stdout="no devices were found\n")
    with caplog.at_level(logging.WARNING, logger="lmloader"):
        info = monitor_mod._get_gpu_info()
    assert info["available"] is False
    assert "没解析出来" in caplog.text, "有输出却解析不出行，下次得能从日志直接定位"


def test_empty_output_is_not_reported_as_a_failure(monkeypatch, caplog):
    """nvidia-smi 正常退出但一行没吐（无卡机器）：这是"没有卡"，不是探测坏了。"""
    _stub_smi(monkeypatch, stdout="")
    with caplog.at_level(logging.WARNING, logger="lmloader"):
        info = monitor_mod._get_gpu_info()
    assert info["available"] is False
    assert caplog.text.strip() == "", "机器上真没卡时不该报警，会把真故障淹在噪音里"


# --- GUI 三态 -----------------------------------------------------------------

@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _page(qapp):
    from lmloader.gui.pages.monitor import MonitorPage

    class _Api:
        base_url = "http://127.0.0.1:1"

        def get_monitor(self):
            return {}

        def get_engine(self):
            return {"engines": {}, "loaded_models": []}

    return MonitorPage(_Api())


_NO_GPU_MONITOR = {"gpu": {"available": False, "gpus": []}}
_NO_GPU_ENGINE = {"engines": {}, "loaded_models": []}


def test_vram_detail_does_not_keep_the_stale_offline_text(qapp):
    """显存说明行以前只在全站离线时写"服务离线"，卡没了那一支不覆盖它——
    于是服务回来了，同一页还能 GPU 栏说"未检测到 GPU"、显存栏说"服务离线"。"""
    page = _page(qapp)
    page._render_data({}, _NO_GPU_ENGINE)  # 先真的离线一次
    assert "服务离线" in page.vram_bar["detail"].text()

    page._render_data(_NO_GPU_MONITOR, _NO_GPU_ENGINE)

    assert page.vram_bar["detail"].text() == "未检测到 GPU", (
        f"残留旧文案：{page.vram_bar['detail'].text()!r}"
    )
    assert page.gpu_bar["detail"].text() == "未检测到 GPU"
    assert page.vram_bar["value"].text() == "N/A"


def test_unreported_utilization_does_not_print_none(qapp):
    page = _page(qapp)
    page._render_data(
        {"gpu": {"available": True, "gpus": [{
            "name": "NVIDIA Tesla M40", "utilization": None, "memory_used": None,
            "memory_total": None, "temperature": None,
        }]}},
        _NO_GPU_ENGINE,
    )
    assert page.gpu_bar["value"].text() == "N/A", "没上报的利用率不许印 None%"
    assert "None" not in page.gpu_bar["detail"].text()
    assert page.gpu_bar["detail"].text() == "NVIDIA Tesla M40"
    assert page.vram_bar["detail"].text() == "驱动未上报"


def test_real_driver_output_renders_read_numbers(qapp):
    page = _page(qapp)
    page._render_data(
        {"gpu": {"available": True, "gpus": [{
            "name": "NVIDIA GeForce RTX 5080 Laptop GPU", "utilization": 10.0,
            "memory_used": 1616, "memory_total": 16303, "temperature": 41,
        }]}},
        _NO_GPU_ENGINE,
    )
    assert page.gpu_bar["value"].text() == "10%"
    assert page.gpu_bar["detail"].text().endswith("| 41°C")
    assert page.vram_bar["value"].text() == "9.9%"
    assert page.vram_bar["detail"].text() == "1.6 / 15.9 GB"


# --- 反向对照 ----------------------------------------------------------------

def test_strict_int_parser_would_erase_the_card(monkeypatch):
    """变异锚点：把容错解析换回旧的非整数即抛语义，判据 1 必须炸。

    旧代码外面那层 ``except Exception: pass`` 把这个异常吞成
    available=False，界面上就是"未检测到 GPU"——所以这里断言异常本身，
    它正是这次故障的形状。
    """
    def strict_int(raw):
        return int(raw)

    monkeypatch.setattr(monitor_mod, "_gpu_number", strict_int)
    _stub_smi(monkeypatch, stdout=FRACTIONAL)
    with pytest.raises(ValueError):
        monitor_mod._get_gpu_info()
