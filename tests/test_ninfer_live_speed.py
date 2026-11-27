"""NInfer 生成过程中的实时速度：从 /stats 的累计计数器算增量比。

背景：NInfer 的准确速度只在请求**结束**那条 `req#N done` 里；生成过程中界面
上只有「⏱ 生成中 · 3.8s」，也就是用户报的"聊天界面不显示速度"。

试过两条路，只有第二条成立：

1. 引擎每 5 s 打的 `throughput | 5.0s | decode X tok/s`：节拍是引擎自己的，
   一次几秒的对话常常一条都碰不到（实测 7.4 s 的请求只碰上一条，窗口大半在
   请求之外，读到 26 t/s 而实际 106 t/s）。**不可用**。
2. `/stats` 里 `counters.committed_decode_tokens` 与
   `host_work.work_class_seconds.decode_device_wait` 都是累计量，增量比就是
   引擎自己的 decode 速率（同口径，分母是设备时间不是墙钟）。实测 102~124，
   与收尾的 109.6 对齐。**采用**。

窗口里没有干净的"本次请求累计 token"，所以实时快照只放速率，绝不放 token 数。
"""

from __future__ import annotations

from lmloader.engine.lifecycle_instance import ModelInstance


def _rate(samples, window_s: float = 2.0):
    return ModelInstance._ninfer_live_rate(samples, window_s)


def test_rate_is_the_counter_delta_ratio():
    # (墙钟, 累计设备秒, 累计 decode token, running)
    samples = [(0.0, 5.0, 600, 1), (1.0, 5.5, 655, 1), (2.0, 6.0, 710, 1)]
    assert abs(_rate(samples) - 110.0) < 1e-6


def test_old_samples_outside_the_window_are_dropped():
    """窗口外的样本会把早期抖动带进来（刚起步那一段速率偏低）。"""
    samples = [(0.0, 0.0, 0, 1), (10.0, 5.0, 600, 1), (11.0, 5.5, 655, 1)]
    assert abs(_rate(samples) - 110.0) < 1e-6


def test_no_rate_without_enough_evidence():
    assert _rate([(0.0, 5.0, 600, 1)]) is None
    # 计数器没动（prefill 阶段 / 空闲）：不能报 0 t/s 冒充"生成很慢"
    assert _rate([(0.0, 5.0, 600, 1), (1.0, 5.0, 600, 1)]) is None
    # 设备时间几乎没走，比值会被放大成天文数字
    assert _rate([(0.0, 5.0, 600, 1), (1.0, 5.01, 700, 1)]) is None


def test_poll_task_is_only_started_for_ninfer():
    """没有这条接线，/stats 的计数器永远读不到，实时速度就是死代码。"""
    from pathlib import Path

    import lmloader.engine.lifecycle_instance as lc_mod

    src = Path(lc_mod.__file__).read_text(encoding="utf-8")
    gate = src.split("def start_stderr_reader", 1)[1].split("async def _read_stdout", 1)[0]
    assert 'self.launch_config.kind == "ninfer"' in gate
    assert "_poll_ninfer_live()" in gate


def test_ctx_size_reads_max_context_for_ninfer():
    """NInfer 用 --max-context，不是 -c；只认 -c 时聊天页的上下文分母永远是 -。"""
    from lmloader.engine.lifecycle import ModelInstance as LifeInstance
    from lmloader.engine.router import LaunchConfig
    from lmloader.infra.database import ModelRecord

    model = ModelRecord(id=1, name="x.ninfer", path="x.ninfer", size=1,
                        architecture="qwen35", quantization="-",
                        parameters="27B", metadata={})

    class _P:
        stderr = None
        returncode = None
        pid = 1

    ninfer = LifeInstance(
        model, _P(),
        LaunchConfig(engine_slot="ninfer", host="127.0.0.1", port=8100,
                     model_path="x.ninfer",
                     args=["x.ninfer", "--max-context", "32768"], kind="ninfer"),
    )
    assert ninfer.to_dict()["ctx_size"] == "32768"

    llama = LifeInstance(
        model, _P(),
        LaunchConfig(engine_slot="prism-stable", host="127.0.0.1", port=8100,
                     model_path="x.gguf", args=["-c", "65536"], kind="ternary"),
    )
    assert llama.to_dict()["ctx_size"] == "65536"
