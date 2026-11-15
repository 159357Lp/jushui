"""-ngl 的"没人选过"和"选了 999"必须是两个值；判"没有能跑的档位"时账目要走到人眼前。

2026-10-30 实测：新登记的 Ternary-Bonsai-2-27B-F16.gguf（50.1GB，64 层稠密，
`is_moe=False`）点加载，引擎报
`allocating 48880.10 MiB on device 0: cudaMalloc failed: out of memory` 后 rc=1 退出，
接口只回一句 `500 Failed to load model`。根因是这只模型没存过运行配置，
`_pick` 于是把槽默认 999 当成"用户选的"塞进去，而自动分层只在 -1 时才执行 ——
规划器一次都没跑，50GB 稠密权重整个推给 cudaMalloc。

判据（每条都有反向对照，一刀切会把对照那条写红）：
  * 没存过配置 → 交给自动分层，规划器必须被调用；
  * 存过 999 → 逐字执行，规划器一次都不许调用；
  * 存过但这一列留 NULL → 仍退回槽默认（槽默认这条规则没被我改死）；
  * 稠密模型 CPU 侧权重超出空闲内存 → 判不可行；MoE 同体量不判，内存测不到也不判；
  * 判不可行时不许 spawn，接口回 400 带着 GB 数，GUI 把 detail 抬到状态栏。
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from lmloader.api.routes import models as m
from lmloader.config import settings
from lmloader.engine import offload_planner as op
from lmloader.engine.offload_planner import (
    ModelInfeasibleError,
    OffloadPlan,
    plan_offload,
)
from lmloader.engine.router import EngineRouter, default_n_gpu_layers

# 50.1GB / 64 层稠密的真实体量（gguf_parser 实测：layer_bytes 45.37GiB、tail 4.74GiB）
F16_SIZE_GB = 50.5
F16_LAYER_MB = 46410.0
F16_TAIL_MB = 4854.0
CFG = {"ctx_size": 65536, "parallel": 1, "cache_type_k": "q4_0",
       "cache_type_v": "q4_0", "n_gpu_layers": -1}


def _dense(size_gb=F16_SIZE_GB, layers=64, groups=65):
    meta = {
        "block_count": layers, "embedding_length": 5120, "context_length": 262144,
        "supports_mtp": False, "vocab_size": 151936,
        "layer_bytes": int(F16_LAYER_MB * 1024 * 1024),
        "tail_bytes": int(F16_TAIL_MB * 1024 * 1024),
        "blk_groups": groups,
    }
    return SimpleNamespace(
        name="dense.gguf", path="E:/dense.gguf", architecture="qwen35",
        size=int(size_gb * 1024 ** 3), metadata=meta, backend=None,
    )


def _moe_like_dense():
    """同体量但带专家：MoE 的弹性档是 --n-cpu-moe，内存侧门不该咬它。

    ctx 用 8192：满 65536 时注意力+KV 都放不下，MoE 会退回通用整层解（那时
    它确实没有弹性档，门该咬它），这条对照要的是"走 MoE 分支"的那个世界。
    """
    meta = {
        "block_count": 64, "embedding_length": 2048, "context_length": 40960,
        "supports_mtp": False, "vocab_size": 151669,
        "expert_count": 128, "expert_used": 8, "moe_layer_count": 64,
        "expert_bytes": int(F16_LAYER_MB * 0.94 * 1024 * 1024),
    }
    return SimpleNamespace(
        name="moe.gguf", path="E:/moe.gguf", architecture="qwen3moe",
        size=int(F16_SIZE_GB * 1024 ** 3), metadata=meta, backend=None,
    )


def _record(name="dense.gguf"):
    rec = SimpleNamespace(
        name=name, path=f"E:/{name}", architecture="qwen35", quantization="F16",
        size=int(F16_SIZE_GB * 1024 ** 3), metadata={}, backend=None,
    )
    return rec


def _plan(**over):
    args = dict(
        n_gpu_layers=17, layers_total=65, free_vram_mb=15000, budget_mb=13000,
        tail_reserve_mb=F16_TAIL_MB, kv_full_mb=2000, avg_layer_mb=714,
        layers_on_disk=48, prewarm_suggested=False, prewarm_mb=F16_SIZE_GB * 1024,
        reason="测试用规划",
    )
    args.update(over)
    return OffloadPlan(**args)


# ---------- 默认档的身份 ----------

def test_unsaved_model_is_handed_to_the_planner(monkeypatch):
    """没存过配置 ≠ 选了 999：规划器必须被叫到，解出的档必须真的进启动参数。"""
    router = EngineRouter()
    monkeypatch.setattr(router, "resolve_engine", lambda mm: ("primary", "llama"))
    calls = []

    def fake_plan(mm, cfg):
        calls.append(cfg["n_gpu_layers"])
        return _plan()

    monkeypatch.setattr(op, "plan_for_model", fake_plan)
    args = router.build_launch_config(_record(), 8177, run_config=None).args
    assert calls == [-1], f"没存过配置时该交给自动分层（-1），实际传了 {calls}"
    assert args[args.index("--n-gpu-layers") + 1] == "17"


def test_saved_full_offload_is_executed_verbatim(monkeypatch):
    """反向对照：存过的 999 是用户自己选的，规划器一次都不许插手。"""
    router = EngineRouter()
    monkeypatch.setattr(router, "resolve_engine", lambda mm: ("primary", "llama"))

    def boom(mm, cfg):
        raise AssertionError("存过 -ngl 999 的模型不该再跑自动分层")

    monkeypatch.setattr(op, "plan_for_model", boom)
    args = router.build_launch_config(
        _record(), 8177, run_config={"n_gpu_layers": 999}).args
    assert args[args.index("--n-gpu-layers") + 1] == "999"


def test_saved_row_with_null_ngl_still_uses_the_slot_default(monkeypatch):
    """存档行里这一列留 NULL → 退回槽默认，这条旧规则不能被改死成 -1。"""
    router = EngineRouter()
    monkeypatch.setattr(router, "resolve_engine", lambda mm: ("primary", "llama"))

    def boom(mm, cfg):
        raise AssertionError("槽默认不是 -1 时不该跑自动分层")

    monkeypatch.setattr(op, "plan_for_model", boom)
    slot_default = settings.engines.primary.defaults.n_gpu_layers
    args = router.build_launch_config(
        _record(), 8177, run_config={"ctx_size": 8192, "n_gpu_layers": None}).args
    assert args[args.index("--n-gpu-layers") + 1] == str(slot_default)


def test_default_ngl_rule():
    assert default_n_gpu_layers(None, 999) == -1, "没有存档行 = 没人选过"
    assert default_n_gpu_layers({}, 999) == -1, "空存档行等同于没人选过"
    assert default_n_gpu_layers({"n_gpu_layers": 999}, 999) == 999
    assert default_n_gpu_layers({"n_gpu_layers": 0}, 999) == 0, "0=纯 CPU 是合法选择，不能被 or 吞掉"
    assert default_n_gpu_layers({"n_gpu_layers": None}, 999) == 999


# ---------- GET /config 的回显与实际生效一致 ----------

DEFAULTS = {"ctx_size": 8192, "n_gpu_layers": 999, "threads": 8, "flash_attn": True,
            "cache_type_k": "q4_0", "cache_type_v": "q4_0", "parallel": 1,
            "batch_size": 2048, "ubatch_size": 512, "mtp_enabled": True,
            "spec_draft_max": 2, "cpu_moe_layers": -1}


@pytest.fixture
def stub(monkeypatch):
    store = {"saved": None}
    model = SimpleNamespace(name="t.gguf", metadata={},
                            to_dict=lambda: {"name": "t.gguf"})

    async def get_model_by_name(_name):
        return model

    async def get_run_config(_name):
        return store["saved"]

    monkeypatch.setattr(m.db, "get_model_by_name", get_model_by_name)
    monkeypatch.setattr(m.db, "get_run_config", get_run_config)
    monkeypatch.setattr(m, "_defaults_for_engine_slot", lambda _model: dict(DEFAULTS))
    return store


def test_config_dialog_shows_auto_for_unsaved_model(stub):
    """对话框不能对着一只从没配置过的模型谎称"全量卸载"：加载路径压根不那么做。"""
    stub["saved"] = None
    out = asyncio.run(m.get_model_run_config("t.gguf"))
    assert out["saved"] is False
    assert out["config"]["n_gpu_layers"] == -1, "槽默认 999 不是实际会生效的那一份"


def test_config_dialog_keeps_a_saved_choice(stub):
    """反向对照：存过的值照旧原样回显，不能被规则改成 -1。"""
    stub["saved"] = dict(DEFAULTS, n_gpu_layers=999)
    out = asyncio.run(m.get_model_run_config("t.gguf"))
    assert out["config"]["n_gpu_layers"] == 999


# ---------- 内存侧硬门 ----------

def test_dense_model_beyond_ram_is_declared_infeasible():
    """50GB 稠密、显存只容得下十几层、内存又装不下剩下的：没有能跑的档位。"""
    p = plan_offload(_dense(), CFG, free_vram_mb=15000, free_ram_mb=20000)
    assert p.layers_on_disk > 0
    assert p.infeasible, p.reason
    assert "GB" in p.infeasible and "每个 token" in p.infeasible, p.infeasible


def test_moe_of_the_same_size_is_not_refused():
    """反向对照：门只咬稠密。MoE 留在盘上的专家是按 token 选择性缺页的。"""
    p = plan_offload(_moe_like_dense(), dict(CFG, ctx_size=8192),
                     free_vram_mb=15000, free_ram_mb=20000)
    assert p.cpu_moe_layers > 0, "这条对照必须真的走 MoE 分支，否则测不到门"
    assert p.infeasible == "", p.infeasible


def test_unmeasurable_ram_never_refuses():
    """反向对照：空闲内存测不到时宁可放行，绝不猜一个更紧的界。"""
    p = plan_offload(_dense(), CFG, free_vram_mb=15000, free_ram_mb=None)
    assert p.infeasible == ""


def test_model_that_fits_in_ram_is_not_refused():
    """反向对照：CPU 侧权重装得进内存就只是慢，不是跑不动，不该拦。"""
    p = plan_offload(_dense(size_gb=8.0, layers=32, groups=33), CFG,
                     free_vram_mb=4000, free_ram_mb=20000)
    assert p.infeasible == "", p.infeasible


# ---------- 判不可行就不 spawn，账目送到眼前 ----------

def test_router_refuses_to_build_a_command(monkeypatch):
    router = EngineRouter()
    monkeypatch.setattr(router, "resolve_engine", lambda mm: ("primary", "llama"))
    monkeypatch.setattr(op, "plan_for_model", lambda mm, cfg: _plan(infeasible="放不下"))
    with pytest.raises(ModelInfeasibleError):
        router.build_launch_config(_record(), 8177, run_config=None)


def test_load_route_answers_400_with_the_numbers(monkeypatch):
    """以前这里是一句没有数字的 500；判据是 400 + detail 里带 GB 账。"""
    async def get_model_by_name(_name):
        return _record()

    async def refuse(*a, **kw):
        plan = plan_offload(_dense(), CFG, free_vram_mb=15000, free_ram_mb=20000)
        raise ModelInfeasibleError(plan.infeasible)

    monkeypatch.setattr(m.db, "get_model_by_name", get_model_by_name)
    monkeypatch.setattr(m.engine_router, "is_vision_encoder", lambda mm: False)
    monkeypatch.setattr(m.lifecycle, "load_model", refuse)
    body = m.LoadModelRequest(model_name="dense.gguf")
    with pytest.raises(m.HTTPException) as ei:
        asyncio.run(m.load_model(body))
    assert ei.value.status_code == 400, ei.value.detail
    assert "GB" in ei.value.detail and "自动分层" in ei.value.detail, ei.value.detail


def test_gui_client_surfaces_the_detail_not_the_http_status():
    """状态栏要出现后端那句账目；裸 raise_for_status 只会给一句 for url ...。"""
    from lmloader.gui.api_client import LMLoaderAPI

    msg = "这只模型在这台机器上没有能跑的档位：65 层稠密权重共 50.5GB"
    req = httpx.Request("POST", "http://127.0.0.1:8900/api/models/load")
    resp = httpx.Response(400, json={"detail": msg}, request=req)
    with pytest.raises(RuntimeError) as ei:
        LMLoaderAPI._checked(resp)
    assert str(ei.value) == msg
