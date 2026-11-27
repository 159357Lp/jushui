"""NInfer 遥测：/v1/load + /stats 压平后的字段与容错。

为什么单锁这个：NInfer 的两份 JSON 是引擎私有格式，字段名随手就能改，
而 GUI 只按扁平结构读。压平层是唯一缓冲带，所以它的契约要钉死：

  1. 只出现一个端点的响应时，另一边的字段回落到 0，不抛；
  2. 两个端点都不可达时返回 None（不是 {}）——GUI 靠它区分"没数字"和"零"；
  3. ``throughput_tokens_per_second`` 绝不能出现在载荷里。它是按 uptime
     平均出来的（3500 tok / 532 s ≈ 6.6 t/s），而同一台机器实际 decode
     约 88 t/s；一旦被 GUI 当成"当前速度"，就与速度档案直接对打。
"""

import asyncio

import pytest

from lmloader.engine import ninfer


LOAD_SAMPLE = {
    "model": "Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer",
    "object": "ninfer.load",
    "capacity": {
        "device_state_slots": 4, "host_kv_bytes": 0, "host_state_slots": 0,
        "kv_capacity_pages": 1878, "kv_capacity_tokens": 120192,
        "kv_page_tokens": 64, "max_admitted_requests": 17,
        "max_concurrency": 1, "max_context": 32768, "max_pending_requests": 16,
    },
    "counters": {
        "committed_decode_tokens": 3500, "computed_prefill_tokens": 2166,
        "decode_rounds": 3500, "decode_row_rounds": 3500,
        "reused_prompt_tokens": 1938, "shared_prefill_passes": 0,
        "shared_prefill_requests": 0,
    },
    "occupancy": {
        "device_main_kv_pages": 90, "device_main_kv_tokens": 5760,
        "device_state_slots": 3, "host_kv_bytes": 1153433600,
        "host_state_slots": 0,
    },
    "requests": {"admitted": 0, "decode_ready": 0, "materializing": 0,
                 "prefilling": 0, "running": 0, "waiting": 0},
    "uptime_seconds": 464.6,
}

STATS_SAMPLE = {
    "model": "Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer",
    "object": "ninfer.stats",
    "capacity": LOAD_SAMPLE["capacity"],
    "occupancy": {"device_main_kv_pages": 90, "device_main_kv_tokens": 5760,
                  "device_state_slots": 3, "host_kv_bytes": 1153433600,
                  "host_state_slots": 0},
    "requests": {"admitted": 0, "decode_ready": 0, "materializing": 0,
                 "peak_admitted": 1, "prefilling": 0, "running": 0, "waiting": 0},
    "queue": {"depth": 0, "entries": []},
    "tokens": {"committed_decode": 3500, "computed_prefill": 2166},
    "context_cache": {
        "hybrid": {
            "blocks_inserted": 85, "device_blocks": 85, "evictable_blocks": 13,
            "evicted_blocks": 0, "host_block_restores": 0, "host_block_writes": 85,
            "host_capacity_bytes": 8589934592, "host_used_bytes": 1153433600,
            "reused_tokens": 1938, "snapshot_hits": 1, "snapshots": 5,
        },
        "selections": {"reused_prompt_tokens": 1938, "root": 6},
    },
    "pressure": {"spill_pages": 0, "shared_owners_evicted": 0,
                 "search_budget_exhaustions": 0},
    "throughput_tokens_per_second": {"decode": 6.5788, "prefill": 4.0713},
    "uptime_seconds": 532.0,
}


def test_flatten_maps_pool_and_cache_from_both_endpoints():
    out = ninfer.flatten_stats(LOAD_SAMPLE, STATS_SAMPLE)

    assert out["model"] == "Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer"
    assert out["kv"] == {
        "used_tokens": 5760, "capacity_tokens": 120192,
        "used_pages": 90, "capacity_pages": 1878, "page_tokens": 64,
    }
    assert out["slots"]["max_context"] == 32768
    assert out["slots"]["state_slots_total"] == 4
    assert out["tokens"] == {
        "decode": 3500, "prefill": 2166, "reused": 1938,
        "decode_rounds": 3500, "shared_prefill_requests": 0,
    }
    assert out["cache"]["host_used_bytes"] == 1153433600
    assert out["cache"]["host_capacity_bytes"] == 8589934592
    assert out["cache"]["snapshots"] == 5
    assert out["has_stats"] is True and out["has_load"] is True


def test_peak_admitted_comes_from_stats_not_the_load_block():
    """``peak_admitted`` 只在 /stats 里。若把 load.requests 整块当成权威，
    这个字段会永远读 0——而它正是"并发有没有真的打满"的唯一证据。"""
    out = ninfer.flatten_stats(LOAD_SAMPLE, STATS_SAMPLE)
    # LOAD_SAMPLE.requests 没有 peak_admitted；STATS_SAMPLE 里是 1
    assert out["requests"]["peak_admitted"] == 1
    assert out["requests"]["queue_depth"] == 0


def test_only_nonzero_pressure_counters_survive():
    """全零的压力块是噪音，GUI 只该看到真正动了的那几个。"""
    assert ninfer.flatten_stats(LOAD_SAMPLE, STATS_SAMPLE)["pressure"] == {}

    loud = dict(STATS_SAMPLE)
    loud["pressure"] = {"spill_pages": 3, "shared_owners_evicted": 0}
    assert ninfer.flatten_stats(LOAD_SAMPLE, loud)["pressure"] == {"spill_pages": 3}


def test_missing_stats_keeps_load_numbers_and_flags_the_gap():
    out = ninfer.flatten_stats(LOAD_SAMPLE, None)

    assert out["kv"]["capacity_tokens"] == 120192
    assert out["has_load"] is True
    assert out["has_stats"] is False
    # 上下文缓存只存在于 /stats；缺失时必须是 0，不能是 None（Qt 会显示 None）
    assert out["cache"]["snapshots"] == 0
    assert out["cache"]["host_capacity_bytes"] == 0


def test_missing_load_falls_back_to_stats_counters():
    out = ninfer.flatten_stats(None, STATS_SAMPLE)

    assert out["tokens"]["decode"] == 3500
    assert out["tokens"]["reused"] == 1938
    assert out["has_load"] is False


def test_no_throughput_average_leaks_into_the_payload():
    """uptime 平均值不是速度。它一旦进载荷，早晚会被标成「当前 t/s」。"""
    out = ninfer.flatten_stats(LOAD_SAMPLE, STATS_SAMPLE)
    flat = repr(out)
    assert "throughput" not in flat
    assert "6.5788" not in flat


def test_garbage_fields_coerce_to_zero_instead_of_raising():
    broken = {"capacity": {"kv_capacity_tokens": None},
              "occupancy": "not-a-dict", "requests": [],
              "counters": {"committed_decode_tokens": "3500"}}
    out = ninfer.flatten_stats(broken, {})

    assert out["kv"]["capacity_tokens"] == 0
    assert out["kv"]["used_tokens"] == 0
    assert out["tokens"]["decode"] == 3500


class _Resp:
    def __init__(self, payload, status=200):
        self._payload, self.status_code = payload, status

    def json(self):
        return self._payload


class _Client:
    def __init__(self, routes):
        self.routes = routes

    async def get(self, url, timeout=None):
        for suffix, payload in self.routes.items():
            if url.endswith(suffix):
                if isinstance(payload, Exception):
                    raise payload
                return _Resp(payload)
        return _Resp({}, 404)


def test_fetch_returns_none_when_engine_is_gone(monkeypatch):
    """引擎挂了必须返回 None，绝不能抛：这条在 GUI 的 2s 轮询路径上。"""
    monkeypatch.setattr(ninfer, "get_client",
                        lambda: _Client({"/v1/load": OSError("refused"),
                                         "/stats": OSError("refused")}))
    assert asyncio.run(ninfer.fetch_telemetry("http://127.0.0.1:9")) is None


def test_fetch_survives_one_endpoint_dying(monkeypatch):
    monkeypatch.setattr(ninfer, "get_client",
                        lambda: _Client({"/v1/load": LOAD_SAMPLE,
                                         "/stats": OSError("refused")}))
    out = asyncio.run(ninfer.fetch_telemetry("http://127.0.0.1:9"))
    assert out is not None
    assert out["has_load"] is True and out["has_stats"] is False


@pytest.mark.parametrize("payload", [{}, [], "nope"])
def test_fetch_rejects_non_object_bodies(monkeypatch, payload):
    monkeypatch.setattr(ninfer, "get_client",
                        lambda: _Client({"/v1/load": payload, "/stats": payload}))
    assert asyncio.run(ninfer.fetch_telemetry("http://127.0.0.1:9")) is None


# ---------------------------------------------------------------- GUI 侧 ----

def _engine_payload(kind="ninfer", stats="default"):
    item = {
        "model": {"name": "Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer"},
        "port": 8100, "pid": 1, "engine_slot": kind, "engine_kind": kind,
    }
    if stats == "default":
        item["engine_stats"] = ninfer.flatten_stats(LOAD_SAMPLE, STATS_SAMPLE)
    elif stats is not None:
        item["engine_stats"] = stats
    return {"engines": {}, "loaded_models": [item]}


class _FakeApi:
    def __init__(self, engine):
        self._engine = engine

    def get_monitor(self):
        return {}

    def get_engine(self):
        return self._engine


def _page(engine):
    from PySide6.QtWidgets import QApplication
    from lmloader.gui.pages.monitor import MonitorPage
    QApplication.instance() or QApplication([])
    p = MonitorPage(_FakeApi(engine))
    p._render_data({}, engine)
    return p


def test_gui_shows_the_card_and_formats_counts():
    page = _page(_engine_payload())
    try:
        assert not page.ninfer_group.isHidden()
        # 5760 / 120192 —— 千位缩写，不是裸数字
        assert page.ninfer_kv["value"].text() == "5.8k / 120.2k tok"
        assert "90 / 1878" in page.ninfer_kv["detail"].text()
        # 1938 / 2166 = 89.5%
        assert page.ninfer_reuse["value"].text() == "89.5%"
        assert "Ternary-Bonsai" in page.ninfer_note.text()
    finally:
        page.deleteLater()


def test_gui_hides_the_card_for_non_ninfer_engines():
    """llama 那七种引擎没有这份遥测，留个空卡只会被当成故障。"""
    page = _page(_engine_payload(kind="llama", stats=None))
    try:
        assert page.ninfer_group.isHidden()
    finally:
        page.deleteLater()


def test_gui_renders_dashes_when_engine_does_not_answer():
    page = _page(_engine_payload(stats=None))
    try:
        assert not page.ninfer_group.isHidden()
        assert page.ninfer_kv["value"].text() == "—"
        assert "未响应" in page.ninfer_note.text()
    finally:
        page.deleteLater()

