"""显存预算：从"盲扣一个比例"改成"实测头寸 + 逐笔明码"。

5080 行原来只有一条 `预算 = 空闲 × 0.9104 − 固定开销`。那 0.0896（16k 空闲时约
1390MB）同时替三样东西挡枪：加载后还会在卡上长的 prompt 缓存、每进程一份的引擎
CUDA 上下文、以及真正量不出来的越界余量。把它们拆开明码之后，实测数据都在盘上，
不用另加载任何模型：
  * 稠密 NVFP4-MTP-LOW（不是 MoE，靠 -ngl 提速度）：阶梯 60/62/64/66 档的短题
    均值 27.0/33.9/45.1/63.8 t/s —— 62→64 就是 +33%，两头都还在存活档之内；
  * MoE 35B-A3B（靠 --n-cpu-moe 提速度）：18 → 17 层下 CPU，拐点实测 16。

判据（每条配反向对照，见 _pydiag/vram_headroom_break.py）：
  * 没量过头寸的行——通用兜底、旧表、别的卡——预算式子逐字节不变；
  * 带实测头寸的行：头寸 / prompt 缓存上限 / 引擎上下文 / 固定开销各扣且只扣一次；
  * 循环状态不许被 base_overhead 与 rs_charged 收两遍；
  * prompt 缓存落在**主机内存**（2026-11-16 实测：缓存顶到 851.952MiB 时显存反而
    少 87MiB），所以它只进内存侧的账，一分显存都不许从预算里扣；
  * 切分档位（有层留 CPU）另留一笔 1024MB 运行期余量——那不是缓存，是线性账
    算不到的增量：64k/63 层实测 15160MB 对账面 14363MB，落地 3.82 t/s 分页；
  * 解出的 -ngl 落在实测存活带内，且够不到那个 502 的死档；
  * 两条分支（单模型 / MoE 专家分层）的日志都必须来自真实式子。
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from lmloader.engine.hardware_costs import (
    CostCoefficients,
    GENERIC_COEFFICIENTS,
    HardwareCostError,
    _validate,
)
from lmloader.engine.offload_planner import (
    ENGINE_DEFAULT_CACHE_RAM_MB,
    ModelInfeasibleError,
    cache_ram_reserve_mb,
    plan_offload,
    vram_budget_mb,
)

# ---------- 实测证据（2026-10-30 那条阶梯，_pydiag/calib_rows.jsonl）----------
# 存活档的最大越界 55.7MiB → 头寸取 64；死档越界 1325.6MiB。
# 同一只模型、同一张卡、只变 -ngl 与 ctx，long 请求 502 的那一档永远不许碰。
# 2026-11-16 复测（drive 621.24 + CUDA12 运行时，gen=2048 ×2 / gen=512 ×2）：
# 66→64.69、65→62.58、63→46.41、59→27.06 t/s —— 16k 上 66 层仍是峰值，且
# 63 层并不比 66 省显存（15825 vs 15771MiB），所以"留几层在 CPU"是纯亏。
LADDER = {
    16000: {"alive": [60, 62, 64, 66], "dead": []},
    65536: {"alive": [60], "dead": [66]},
}
HEADROOM_MB = 64.0
# 5080 行现在盘上的四个值（fit_cost_row.py 拟合，provenance 记着测量方法）
ROW_5080 = dict(
    vram_safety_fraction=0.9104, base_overhead_mb=596.4,
    paging_ceiling_fraction=0.8662, engine_context_mb=180.4,
)
# 35B MoE 标定模型的循环状态——它已经躺在 base_overhead_mb 的 596.4 里了。
CALIB_RS_MB = 188.44

# Qwen3.8-27B-NVFP4-MTP-LOW.gguf 的真实元数据（lmloader.db 里的原文，_fp 除外）
NVFP4_LOW_META = {
    "architecture": "qwen35", "attention_head_count": 24,
    "attention_head_count_kv": 4, "attention_key_length": 256,
    "attention_value_length": 256, "blk_groups": 65, "block_count": 65,
    "context_length": 262144, "embedding_length": 5120,
    "feed_forward_length": 17408, "full_attention_interval": 4,
    "kv_count": 49, "layer_bytes": 13974022656, "parameters": "27B",
    "quantization": "NVFP4", "ssm_conv_kernel": 4, "ssm_group_count": 16,
    "ssm_inner_size": 6144, "ssm_state_size": 128, "supports_mtp": True,
    "tail_bytes": 1549537280, "tensor_count": 1202, "vocab_size": 496645,
}
NVFP4_LOW_SIZE = 15534575072
FREE_VRAM_MB = 15511.0  # 拟合那趟扫描加载前的空闲显存（provenance 里的同一个数）

# Qwen3.6-35B-A3B-MXFP4_MOE.gguf —— 头寸这行就是在它身上量出来的（41 层 MoE）。
MOE35_META = {
    "architecture": "qwen35moe", "attention_head_count": 16,
    "attention_head_count_kv": 2, "attention_key_length": 256,
    "attention_value_length": 256, "blk_groups": 41, "block_count": 41,
    "context_length": 262144, "embedding_length": 2048,
    "expert_bytes": 19451084800, "expert_count": 256, "expert_used": 8,
    "feed_forward_length": 0, "full_attention_interval": 4, "kv_count": 58,
    "layer_bytes": 21090886144, "moe_layer_count": 41, "parameters": "35B-A3B",
    "quantization": "MXFP4", "ssm_conv_kernel": 4, "ssm_group_count": 16,
    "ssm_inner_size": 4096, "ssm_state_size": 128, "supports_mtp": True,
    "tail_bytes": 1080696832, "tensor_count": 753, "vocab_size": 496645,
}
MOE35_SIZE = 22182574368  # 21155 MiB = 20.659 GiB
# _pydiag/cal_results.json 的实测拐点：下 CPU 的专家层数少于 16 就进分页塌陷区
KNEE_NCMOE = 16
PLATEAU_NCMOE = {16, 18, 20}  # ≥90% 峰值 64.71 t/s 的档位


def _model(meta=None, size_bytes=NVFP4_LOW_SIZE):
    return SimpleNamespace(
        name="t.gguf", path="C:/tmp/t.gguf", architecture="qwen35",
        size=size_bytes, metadata=NVFP4_LOW_META if meta is None else meta,
        backend=None,
    )


def _cfg(ctx=16000, cache_ram_mb=1024):
    cfg = {"ctx_size": ctx, "parallel": 1, "cache_type_k": "q4_0",
           "cache_type_v": "q4_0", "n_gpu_layers": -1}
    if cache_ram_mb is not None:
        cfg["cache_ram_mb"] = cache_ram_mb
    return cfg


def _row(**kw):
    return CostCoefficients(**{**GENERIC_COEFFICIENTS, **ROW_5080, **kw},
                            source="测试用的 5080 行")


# ---------- prompt 缓存那笔预留的口径 ----------

@pytest.mark.parametrize("raw,want", [
    (1024, 1024.0),          # 设了上限就按上限扣
    (0, 0.0),                # 填 0 = 缓存关掉，一分不扣
    (-1, ENGINE_DEFAULT_CACHE_RAM_MB),   # -1 = 交给引擎 = 引擎自带的 8192
    (None, ENGINE_DEFAULT_CACHE_RAM_MB),
])
def test_cache_reserve_uses_the_engine_default_when_unset(raw, want):
    assert cache_ram_reserve_mb({"cache_ram_mb": raw}) == want


def test_cache_reserve_ignores_a_non_numeric_slot():
    """GUI 传进来的是字符串时不许崩，也不许当成 0（那是白送 8192MB 的窟窿）。"""
    assert cache_ram_reserve_mb({"cache_ram_mb": "abc"}) == ENGINE_DEFAULT_CACHE_RAM_MB
    assert cache_ram_reserve_mb({}) == ENGINE_DEFAULT_CACHE_RAM_MB


# ---------- 预算式子：每笔钱只收一次 ----------

def test_headroom_row_charges_each_term_exactly_once():
    """头寸 / 运行期余量 / 引擎上下文 / 固定开销各扣且只扣一次。

    prompt 缓存不在这张单子里——它在主机内存（下方 test_prompt_cache_* 有实测）。
    """
    cost = _row(overhead_rs_mb=CALIB_RS_MB, vram_headroom_mb=HEADROOM_MB)
    budget, split = vram_budget_mb(FREE_VRAM_MB, cost, 111.0, 1024.0)
    assert budget == pytest.approx(
        FREE_VRAM_MB - HEADROOM_MB - 1024.0 - 180.4 - 596.4 - 111.0)
    for term in ("实测头寸 64MB", "运行期余量 1024MB",
                 "引擎上下文 180MB", "固定开销 596MB"):
        assert term in split, f"账目里少了这一笔：{term}"
    assert "prompt 缓存" not in split, "缓存不该再从显存预算里扣"


def test_ratio_row_is_untouched_by_the_headroom_field():
    """没量过头寸的行必须逐字节沿用旧式子——这条是"别的卡一条决策都不改"的凭据。"""
    cost = _row()
    budget, split = vram_budget_mb(FREE_VRAM_MB, cost, 0.0, 8192.0)
    assert budget == pytest.approx(FREE_VRAM_MB * 0.9104 - 596.4)
    assert "0.91" in split or "×0.91" in split
    assert "prompt 缓存" not in split


def test_generic_fallback_has_no_headroom():
    assert CostCoefficients(**GENERIC_COEFFICIENTS).vram_headroom_mb == 0.0


def test_headroom_is_not_a_hole_for_a_discount():
    """头寸是量出来的绝对值。填成几个 G 说明把它当成了折扣的替身——直接拒。"""
    def row_with(value):
        return _validate({**GENERIC_COEFFICIENTS, "vram_headroom_mb": value},
                         "machines[0]")
    with pytest.raises(HardwareCostError, match="不可能要好几个 G"):
        row_with(8192.0)
    assert row_with(64.0)["vram_headroom_mb"] == 64.0
    with pytest.raises(HardwareCostError, match="低于下限"):
        row_with(-1.0)


# ---------- 阶梯存活带：解出来的档位必须落在量过的区间里 ----------

@pytest.mark.parametrize("ctx,expected", [(16000, 62), (65536, 58)])
def test_measured_row_without_headroom_keeps_the_old_ladder_answers(ctx, expected):
    p = plan_offload(_model(), _cfg(ctx=ctx), free_vram_mb=FREE_VRAM_MB,
                     free_ram_mb=65536, coefficients=_row())
    assert p.n_gpu_layers == expected


@pytest.mark.parametrize("ctx,expected", [(16000, 999), (65536, 59)])
def test_headroom_row_lands_inside_the_measured_alive_band(ctx, expected):
    """16k 走全量门（实测 66 层 64.69 t/s 是峰值），64k 只有 59 层进得了存活带。"""
    p = plan_offload(_model(), _cfg(ctx=ctx), free_vram_mb=FREE_VRAM_MB,
                     free_ram_mb=65536,
                     coefficients=_row(overhead_rs_mb=CALIB_RS_MB,
                                       vram_headroom_mb=HEADROOM_MB))
    assert p.n_gpu_layers == expected
    layers = p.layers_total if p.n_gpu_layers == 999 else p.n_gpu_layers
    band = LADDER[ctx]
    assert layers <= max(band["alive"]), "超出了实测能存活的最高一档"
    assert p.n_gpu_layers not in band["dead"], "解到了那个 502 的死档"
    assert p.infeasible == ""


def test_headroom_row_leaves_the_alive_band_when_the_runtime_reserve_is_forgotten(
        monkeypatch):
    """反向对照：切分档位的运行期余量一旦漏记，64k 就从存活带里的 59 跳到 64。

    实测依据（2026-11-16）：64k/63 层落地 15160MB，模型账面只算 14363MB，多出来
    的那 797MB 是 ctx 走的计算缓冲，后果是首轮 3.82 t/s 的分页。这笔增量必须留。
    """
    monkeypatch.setattr("lmloader.engine.planner.offload.SPLIT_RUNTIME_RESERVE_MB", 0.0)
    cost = _row(overhead_rs_mb=CALIB_RS_MB, vram_headroom_mb=HEADROOM_MB)
    no_reserve = plan_offload(_model(), _cfg(ctx=65536),
                              free_vram_mb=FREE_VRAM_MB, free_ram_mb=65536,
                              coefficients=cost)
    assert no_reserve.n_gpu_layers > max(LADDER[65536]["alive"]), (
        "运行期余量漏记时档位竟然还在存活带内——说明这一笔根本没进预算")


def test_prompt_cache_is_priced_against_host_ram_not_vram():
    """prompt 缓存落在主机内存，设多少都不该动 -ngl 的解。

    2026-11-16 实测（b12405，`_pydiag/cache_ram_occupancy_20261116.py`）：缓存顶到
    851.952MiB 时 nvidia-smi 从 15695 变成 15608（−87MiB）。旧口径按 VRAM 扣它，
    16k 因此只解出 63 层（46.4 t/s），而全量 66 层是 64.7 t/s。
    """
    cost = _row(overhead_rs_mb=CALIB_RS_MB, vram_headroom_mb=HEADROOM_MB)
    tiers = {}
    for cache in (0, 1024, None, 8192):
        p = plan_offload(_model(), _cfg(ctx=16000, cache_ram_mb=cache),
                         free_vram_mb=FREE_VRAM_MB, free_ram_mb=65536,
                         coefficients=cost)
        tiers[cache] = p.n_gpu_layers
    assert set(tiers.values()) == {999}, f"缓存额度竟然影响了显存档位：{tiers}"

    # 反向对照：它必须真的进内存侧的账。64k 那档有 6 层留盘（CPU 侧约 2.7GB），
    # 缓存把 3GB 空闲内存吃到只剩负数时必须判不可行；把缓存设成 0 就得放行。
    tight = plan_offload(_model(), _cfg(ctx=65536, cache_ram_mb=8192),
                         free_vram_mb=FREE_VRAM_MB, free_ram_mb=3000,
                         coefficients=cost)
    assert tight.infeasible, "缓存那 8192MB 没有从空闲内存里扣掉"
    assert "已扣掉 prompt 缓存的 8192MB" in tight.infeasible
    loose = plan_offload(_model(), _cfg(ctx=65536, cache_ram_mb=0),
                         free_vram_mb=FREE_VRAM_MB, free_ram_mb=3000,
                         coefficients=cost)
    assert loose.infeasible == "", "缓存关了却仍判不可行，说明扣的不是缓存那一笔"


def test_recurrent_state_is_not_billed_twice():
    """系数行补上 overhead_rs_mb 之前，rs 被 base_overhead 与 rs_charged 各收一遍。"""
    cost = _row(overhead_rs_mb=CALIB_RS_MB)
    p = plan_offload(_model(), _cfg(16000), free_vram_mb=FREE_VRAM_MB,
                     free_ram_mb=65536, coefficients=cost)
    assert p.rs_full_mb == pytest.approx(299.0, abs=1.0)
    assert p.rs_charged_mb == pytest.approx(p.rs_full_mb - CALIB_RS_MB, abs=0.6)
    assert "已由系数行" not in p.reason

    # 状态小于系数行已含的那笔时，超额为 0，账目要明说"已覆盖"
    # （同一只模型关掉 MTP：草稿槽没了，循环状态从 299MB 掉到 153MB）
    no_mtp = _model(dict(NVFP4_LOW_META, supports_mtp=False))
    p2 = plan_offload(no_mtp, _cfg(16000), free_vram_mb=FREE_VRAM_MB,
                      free_ram_mb=65536,
                      coefficients=_row(overhead_rs_mb=CALIB_RS_MB,
                                        vram_headroom_mb=HEADROOM_MB))
    assert p2.rs_full_mb < CALIB_RS_MB
    assert p2.rs_charged_mb == 0.0
    assert "已由系数行的" in p2.reason


def test_headroom_row_still_refuses_the_50gb_dense_model():
    """上一批立起来的内存侧硬门不能被这笔优化绕过去。"""
    meta = {"block_count": 64, "embedding_length": 5120, "context_length": 262144,
            "supports_mtp": False, "vocab_size": 151936,
            "layer_bytes": int(46410.0 * 1024 * 1024),
            "tail_bytes": int(4854.0 * 1024 * 1024), "blk_groups": 65}
    dense = _model(meta, size_bytes=int(50.5 * 1024 ** 3))
    cost = _row(overhead_rs_mb=CALIB_RS_MB, vram_headroom_mb=HEADROOM_MB)
    p = plan_offload(dense, _cfg(65536), free_vram_mb=FREE_VRAM_MB,
                     free_ram_mb=8192, coefficients=cost)
    assert p.infeasible, "50GB 稠密 + 8GB 空闲内存必须判不可行"
    with pytest.raises(ModelInfeasibleError):
        raise ModelInfeasibleError(p.infeasible)


def _moe35():
    return SimpleNamespace(
        name="35b.gguf", path="C:/tmp/35b.gguf", architecture="qwen35moe",
        size=MOE35_SIZE, metadata=MOE35_META, backend=None,
    )


def test_moe_branch_reason_carries_the_same_arithmetic():
    """MoE 那条分支的日志也必须来自真实式子——它的档位才是这台机器上常用的。"""
    cost = _row(overhead_rs_mb=CALIB_RS_MB, vram_headroom_mb=HEADROOM_MB)
    p = plan_offload(_moe35(), _cfg(16000), free_vram_mb=FREE_VRAM_MB,
                     free_ram_mb=65536, coefficients=cost)
    assert p.cpu_moe_layers > 0, "没走 MoE 专家分层分支"
    assert "实测头寸 64MB" in p.reason and "运行期余量 1024MB" in p.reason
    assert "×0.91" not in p.reason


def test_headroom_row_keeps_the_moe_tier_at_or_above_the_measured_knee(monkeypatch):
    """拐点 16 是实测出来的：下 CPU 的专家层数少于它，就是把模型推进分页塌陷区。

    折扣行给 18、头寸行给 17（17 这一档没实测过，但它在拐点上、且 CPU 侧比最松
    的平台档 20 还少，只会更快不会更慢）；而一旦漏记 prompt 缓存预留（对照那条），
    档位就掉到拐点之下——这正是 14:39 塌陷的那笔账。
    """
    cost = _row(overhead_rs_mb=CALIB_RS_MB, vram_headroom_mb=HEADROOM_MB)
    priced = plan_offload(_moe35(), _cfg(16000), free_vram_mb=FREE_VRAM_MB,
                          free_ram_mb=65536, coefficients=cost)
    ratio = plan_offload(_moe35(), _cfg(16000), free_vram_mb=FREE_VRAM_MB,
                         free_ram_mb=65536, coefficients=_row())
    assert ratio.cpu_moe_layers == 18 and priced.cpu_moe_layers == 17
    for p in (ratio, priced):
        assert p.cpu_moe_layers >= KNEE_NCMOE, "退到拐点之下会进分页塌陷区"
        assert p.cpu_moe_layers <= max(PLATEAU_NCMOE), "留在 CPU 侧比最松的平台档还多"

    monkeypatch.setattr("lmloader.engine.planner.offload.SPLIT_RUNTIME_RESERVE_MB", 0.0)
    forgotten = plan_offload(_moe35(), _cfg(16000),
                             free_vram_mb=FREE_VRAM_MB, free_ram_mb=65536,
                             coefficients=cost)
    assert forgotten.cpu_moe_layers < KNEE_NCMOE, (
        "漏记 1024MB 运行期余量后档位竟然还在拐点之上——说明这一笔没进 MoE 的预算")


def test_reason_shows_the_headroom_arithmetic_in_the_log():
    cost = _row(overhead_rs_mb=CALIB_RS_MB, vram_headroom_mb=HEADROOM_MB)
    p = plan_offload(_model(), _cfg(16000), free_vram_mb=FREE_VRAM_MB,
                     free_ram_mb=65536, coefficients=cost)
    assert "实测头寸" in p.reason and "引擎上下文" in p.reason
    assert "×0.91" not in p.reason, "带头寸的行还在校验折扣，说明分支选错了"
    # 账目必须是可复核的：JSON 里带上原始量
    assert json.dumps(p.as_dict(), ensure_ascii=False, default=str)
