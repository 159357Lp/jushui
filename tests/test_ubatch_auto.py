"""-ub 自动档（-1）的取值与接线。

实测依据见 engine/planner/ubatch.py 的模块注释（2026-11-16 的
_pydiag/ub_scan_20261116.py 三档扫描）。这里只锁行为：dense 拿 512、
MoE 拿 1024、谁都不许超过逻辑批、以及 -1 能一路透传不被提前解掉。
"""

from pathlib import Path

from lmloader.engine.planner.ubatch import (
    UBATCH_DENSE,
    UBATCH_MOE,
    auto_ubatch,
    is_moe,
)

DENSE_META = {"block_count": 65, "moe_layer_count": 0, "expert_count": 0}
MOE_META = {"block_count": 41, "moe_layer_count": 41, "expert_count": 192,
            "expert_used": 8}


def test_dense_models_keep_512_because_it_is_the_measured_peak():
    """dense 提 ub 是负优化：实测 1024 掉 11%、2048 掉 12%，还白吃 compute buffer。

    这条断言的意义是"别再把 MoE 的结论搬给 dense"——两个方向是反的。
    """
    val, why = auto_ubatch(DENSE_META, 2048)
    assert val == UBATCH_DENSE == 512
    assert "越大越慢" in why


def test_moe_models_start_at_1024_because_batching_amortises_cpu_experts():
    """MoE 专家在 CPU 侧时，批越大同一专家命中率越高，实测 1024 快 31~58%。"""
    val, why = auto_ubatch(MOE_META, 2048)
    assert val == UBATCH_MOE == 1024
    assert "MoE" in why


def test_ub_never_exceeds_the_logical_batch():
    """flint 的 -b 只有 819，ub 到不了 1024 —— 引擎的硬约束，不是取舍。"""
    val, why = auto_ubatch(MOE_META, 819)
    assert val == 819
    assert "-b 只有 819" in why


def test_missing_or_broken_metadata_falls_back_to_the_dense_tier():
    """元数据缺失时按 dense 处理：错判成 MoE 会多吃 191~452 MiB 显存。"""
    for meta in (None, {}, {"moe_layer_count": None}, {"expert_count": "x"}):
        assert is_moe(meta) is False
        assert auto_ubatch(meta, 2048)[0] == UBATCH_DENSE


def test_clamp_passes_the_auto_sentinel_through():
    """-1 必须原样活到加载路径：保存路径先解掉它，"自动"就变成一次性了。"""
    from lmloader.engine.router import clamp_run_config
    from lmloader.infra.database import ModelRecord

    model = ModelRecord(id=1, name="m.gguf", path="m.gguf", size=1,
                        architecture="qwen35", quantization="NVFP4",
                        parameters="9B", metadata={**DENSE_META, "context_length": 131072})
    cfg = clamp_run_config(model, {"ctx_size": 32768, "batch_size": 2048,
                                   "ubatch_size": -1, "threads": 8})
    assert cfg["ubatch_size"] == -1, "自动哨兵被 clamp 解成了具体数字"

    # 反向对照：手填的值照旧要卡在 batch 以内
    cfg2 = clamp_run_config(model, {"ctx_size": 32768, "batch_size": 600,
                                    "ubatch_size": 4096, "threads": 8})
    assert cfg2["ubatch_size"] == 600


def _router_src() -> str:
    # `from lmloader.engine import router` 拿到的是 EngineRouter 实例（router.py
    # 末尾有这个同名对象），不是模块，所以要走 sys.modules 拿源码文件。
    import sys

    return Path(sys.modules["lmloader.engine.router"].__file__).read_text(encoding="utf-8")


def test_auto_ubatch_is_resolved_at_load_time_not_save_time():
    """-1 的解析必须在 build_launch_config 里、且在自动分层之前。

    解析太早（clamp 里）保存路径会把数字写回去；太晚（plan 之后）spare 判断
    手上就没有具体值可比。
    """
    src = _router_src()
    body = src.split("def build_launch_config(", 1)
    assert len(body) == 2, "build_launch_config 不见了"
    fn = body[1]
    resolve_at = fn.index("auto_ubatch(")
    plan_at = fn.index("offload_planner.plan_for_model")
    assert resolve_at < plan_at, "自动档必须在自动分层之前解出来"


def test_a_tight_budget_drops_the_moe_tier_back_to_dense():
    """余量不够就退回 512：local_model 加载后只剩 270 MiB，再塞 191 就是贴墙。"""
    src = _router_src()
    fn = src.split("def build_launch_config(", 1)[1]
    seg = fn.split("plan for model", 1)[-1] if "plan for model" in fn else fn
    assert "UBATCH_EXTRA_MB" in seg, "没有按 spare 判余量，MoE 档会硬塞进紧卡"
    assert "spare_mb" in seg
    assert "退回" in seg
