"""NInfer 启动参数守门（2026-11-27）

这些不是"看起来对"的参数，是 A/B 实测挑出来的。改任何一个都可能把
+63% 的 decode 收益悄悄改没了，所以在这里钉死。

实测环境：RTX 5080 Laptop 16G (sm120, 60 SM)，
artifact = Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer，
固定负载 prompt≈88 tok / max_tokens=400，3 轮取中位。
"""

from __future__ import annotations

import os
import sys
from datetime import datetime

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lmloader.engine.router import EngineRouter
from lmloader.infra.database import ModelRecord


MODEL_PATH = (r"D:\掬水\lmloader\models\bonsai2.5 pq1\ninfer"
              r"\Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer")


def _record() -> ModelRecord:
    return ModelRecord(
        id=94,
        name="Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer",
        path=MODEL_PATH,
        size=6625487872,
        architecture="qwen35",
        quantization="PTQ1_0",
        parameters="27B",
        metadata={"context_length": 262144},
        status="unloaded",
        created_at=datetime.now().isoformat(),
        updated_at=datetime.now().isoformat(),
    )


def _args(run_config=None) -> list[str]:
    lc = EngineRouter().build_launch_config(
        _record(), port=8100, run_config=run_config or {"ctx_size": 32768}
    )
    assert lc.kind == "ninfer"
    return lc.args


def _flag(args: list[str], name: str) -> str | None:
    """取 `--name <value>` 的值；出现多次取最后一个。"""
    val = None
    for i, a in enumerate(args):
        if a == name and i + 1 < len(args):
            val = args[i + 1]
    return val


def _has(args: list[str], name: str) -> bool:
    return name in args


# --------------------------------------------------------------------------
# 投机解码 —— 唯一真正拉动 decode 吞吐的开关
# --------------------------------------------------------------------------

def test_mtp_speculation_is_enabled():
    """关掉 spec = 丢掉 +63% decode（86.7 → 141.3 t/s）。"""
    args = _args()
    assert _flag(args, "--spec") == "mtp"


def test_draft_tokens_is_three():
    """d=3 稳，d=4 不稳 —— 两轮 A/B/A/B 交替复核给出相反结论。

    交替复核（同一负载，d3/d4 轮流启停，每组 6 个样本）：
      第 1 轮  d3 中位 145.5（极差 2.9%）  d4 中位 150.6（极差 10.9%）
      第 2 轮  d3 中位 144.0（极差 0.4%）  d4 中位 137.7（极差 16.9%）
    两轮 d4 的结论相反（+3.5% / -4.4%），说明它的"更快"不可复现：
    d4 会偶发掉到 115~137。d3 则始终稳在 144~145.5。

    d=6 更糟：比不开 spec 还慢 25%（107.3 vs 88.3 t/s）——
    验证开销吃掉了收益。所以取官方配方值 d=3。
    """
    args = _args()
    assert _flag(args, "--draft-tokens") == "3"


# --------------------------------------------------------------------------
# KV dtype —— 换来 2.2 倍上下文，代价为零
# --------------------------------------------------------------------------

def test_kv_dtype_is_rk8v4():
    """bf16 → rk8v4：速度不变（88.3 vs 88.1 t/s），KV 池 120k → 268k tokens。"""
    args = _args()
    assert _flag(args, "--kv-dtype") == "rk8v4"


def test_kv_capacity_stays_auto():
    """不能给固定 KV 预算：auto 按权重之后的空闲显存算池，
    写死数字要么浪费半张卡要么加载就 OOM。"""
    args = _args()
    assert _flag(args, "--kv-capacity") == "auto"


# --------------------------------------------------------------------------
# CUDA Graph allowance —— 少了它引擎会降级图
# --------------------------------------------------------------------------

def test_cuda_graph_allowance_is_present():
    """不给 allowance 时 KV sizing 只留 24 MiB，而图需要 ~50 MiB，
    引擎打 WARN 并降级。256 MiB 是实测富余值。"""
    args = _args()
    assert _flag(args, "--cuda-graph-allowance-mib") == "256"


def test_gdn_state_fp16_and_fast_prefill_kernel():
    """官方配方两项：GDN 状态存 FP16（host 状态图减半）+ rk* 缓存的
    快速 prefill kernel。"""
    args = _args()
    assert _has(args, "--gdn-state-fp16")
    assert _has(args, "--fast-prefill-kernel")


# --------------------------------------------------------------------------
# 不变量 —— 不能被顺手改掉的
# --------------------------------------------------------------------------

def test_model_is_positional_and_model_id_is_db_name():
    """artifact 走位置参数（不是 --model）；--model-id 必须是 DB 名，
    否则 /v1/models 回 artifact 自带名，按 DB 名发的请求全部落空。"""
    args = _args()
    assert args[0] == MODEL_PATH
    assert _flag(args, "--model-id") == "Ternary-Bonsai-2.5-27B-PTQ1_0.ninfer"


def test_max_context_follows_run_config():
    args = _args({"ctx_size": 65536})
    assert _flag(args, "--max-context") == "65536"


def test_prefill_cublas_is_not_enabled():
    """prefill-cublas 官方说"large prefill speedup for a small perplexity
    cost"，但实测在本地模型上是 -3.2% decode、prefill 也没动。
    不开：拿不到收益还要付困惑度代价。"""
    args = _args()
    assert not _has(args, "--prefill-cublas")


@pytest.mark.parametrize("flag", [
    "--full-draft-head",     # 完整输出头做 draft，实测不比默认差
    "--ngram-draft-tokens",  # ngram 已在 --spec 时自动开 15
])
def test_flags_that_did_not_help_stay_off(flag: str):
    args = _args()
    assert not _has(args, flag)


# --------------------------------------------------------------------------
# 可配置性 —— NInfer 的调参不该写死在代码里
# --------------------------------------------------------------------------

def _router_module():
    """lmloader.engine.__init__ 把 `router` 属性指向 EngineRouter 类，
    直接 `import lmloader.engine.router` 拿到的是类而不是模块。"""
    import sys
    import lmloader.engine.router  # noqa: F401 — 触发模块加载
    return sys.modules["lmloader.engine.router"]


def _patch_engines(monkeypatch, custom):
    """settings.engines 是只读 property，底层存放在 _config.engines。"""
    router_mod = _router_module()
    monkeypatch.setattr(router_mod.settings._config, "engines", custom)
    return router_mod


def test_ninfer_knobs_come_from_config_not_hardcoded(monkeypatch):
    """NInfer 的 spec/draft/kv-dtype/graph-allowance 走 settings.engines.custom。

    写死在 router 里意味着换个模型（另一个 artifact 有没有 MTP head 都要
    重新测一遍）就得改代码重新发布；放到 config 后只是改一个数。
    """
    from lmloader.config import NInferConfig, EngineSlotConfig, EnginesConfig

    custom = EnginesConfig(custom={
        "ninfer": EngineSlotConfig(
            ninfer=NInferConfig(
                spec="mtp", draft_tokens=5, kv_dtype="rk8v4",
                cuda_graph_allowance_mib=512,
            ),
        ),
    })
    _patch_engines(monkeypatch, custom)

    args = _args()
    assert _flag(args, "--draft-tokens") == "5"
    assert _flag(args, "--cuda-graph-allowance-mib") == "512"


def test_spec_none_disables_speculation(monkeypatch):
    """spec=none 必须真的把投机解码关掉（有些 artifact 没有 MTP head）。"""
    from lmloader.config import NInferConfig, EngineSlotConfig, EnginesConfig

    custom = EnginesConfig(custom={
        "ninfer": EngineSlotConfig(ninfer=NInferConfig(spec="none")),
    })
    _patch_engines(monkeypatch, custom)

    args = _args()
    assert _flag(args, "--spec") == "none"
