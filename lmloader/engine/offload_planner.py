"""三级存储分层规划器 — 加载时一次性推导 -ngl，杜绝超显存。

背景：-ngl 此前全靠手填（999=全放 / 调低省显存），大模型或两三模型共存
时只能凭经验试。本模块把"空闲显存 − KV 预留 − 固定开销 − 重尾层余量"
的预算数学收进来，供 run config 的"自动分层"档（n_gpu_layers == -1）。

MoE 模型走另一条账：专家权重能占权重的 95%，而一层的注意力只有约 10MB。
按整层 -ngl 卸载会把注意力一起赶下 GPU，白白慢一大截，所以 MoE 用
-ngl 999（注意力与 KV 全驻留）＋ --n-cpu-moe N（把 N 层的专家留在内存）。
GGUF 把一层的全部专家打包进一个张量，能搬的最小单位是"一层的专家"，
NInfer 那种逐专家常驻在 GGUF 上没有对应物。

三个不可约的保守性来源（都是故意的，宁慢勿崩）：
  * 重尾余量：embedding + 输出层远超单层均值（词表 150k+ 的模型单层能差
    10 倍），必须从权重总量里先单独扣除，不能让均值摊平它们。
  * KV 随 ngl 线性增长：只有上 GPU 的层需要 VRAM KV，KV 预算和解按
    ngl*(avg + kv_full/layers) <= budget 精确线性求解，不是先扣满额 KV。
    每 token 的 KV 字节按真实几何算：GQA 的 head_count_kv 远窄于 hidden，
    hybrid 模型只有每 full_attention_interval 层才存 KV。沿用
    "2×hidden×全部层"的老估算会把 35B-A3B 实测 128MB 的缓存读成 6GB，
    预算一开局就被 KV 吃光，后面的卸载决策全部作废。
  * 只信空闲显存：nvidia-smi 的 free 已经把已加载模型、桌面占用算在
    里面，所以单次加载不会把显存顶爆。
  * 循环状态（RS）单独计价：混合模型的大多数层不存 KV，存一份与 ctx 无关的
     recurrent 状态，KV 那一项一字节都盖不住它。它按草稿深度整份翻倍
    （实测 27B NVFP4：不开草稿 149.62MB，深度 1/2/4 = 299.25/448.88/748.12），
    而按卡实测的 base_overhead_mb 里混着的是**校准那只模型**的 188.44MB，
    盖不住另一只。所以行里记 overhead_rs_mb，规划器只扣超出的部分。
  * 但"不顶爆"不等于"共存最优"：free 只会拦住后加载的那个，绝不为它把
    已在卡上的模型往下压，两个引擎合计仍能落在 WDDM 分页区一起掉速。
    多模型常驻由 plan_coexistence 用整卡上限定账（见下）。

多模型共存账本：paging_ceiling_fraction 是从实测拐点算出来的整卡常驻上限
（物理显存×系数，按引擎合计峰值折算，桌面底噪已在折算里扣除），每个引擎的
常驻 = predicted_vram_mb + base_overhead_mb（后者实测正好是一引擎的计算+状态
缓冲峰值）。非 MoE 与钉选决策模型没有让步余地，先整只驻留；MoE 是唯一弹性
档，按专家体量吸收余下预算，退到 dense+满额 KV 为止。内存放不下的分片只提
醒不拒绝——分层到盘本来就是本模块的用途。

运行中不会自动搬层：-ngl 是启动参数，水位变化只重载才生效，规划是
一次性决策。任何缺字段/测不到显存的场景返回 None，调用方保持手动语义，
绝不猜一个更紧的界。

模块拆分后的分层：
  * ``planner/geometry.py``    纯模型几何（每 token KV、循环状态、专家分层）
  * ``planner/probes.py``      机器实测（空闲/总显存、空闲内存、预热）
  * ``planner/offload.py``     单模型解算 ``plan_offload``
  * ``planner/coexistence.py`` 多模型共存账本 ``plan_coexistence``
本模块是 façade：旧 import 路径全部保留，两个会去探测机器的 convenience wrapper
也留在这里。被测试 monkeypatch 的名字必须和它的调用者同模块，否则 patch 静默失效——
``free_vram_mb`` / ``free_ram_mb`` / ``vram_total_mb`` 由 re-export 变成本模块的全局，
``plan_coexistence_for_models`` 干脆不搬。
"""


from __future__ import annotations

from typing import Optional

from lmloader.engine import hardware_costs

from lmloader.engine.planner.coexistence import (  # noqa: F401
    CoexistencePlan,
    YIELD_TOLERANCE_MB,
    _free_for_footprint,
    plan_coexistence,
)
from lmloader.engine.planner.geometry import (  # noqa: F401
    _cache_bytes,
    _manual_cpu_moe,
    _meta_and_size,
    _moe_branch,
    kv_elements_per_token,
    moe_dims,
    recurrent_state_mb,
)
from lmloader.engine.planner.offload import (  # noqa: F401
    ENGINE_DEFAULT_CACHE_RAM_MB,
    ModelInfeasibleError,
    OffloadPlan,
    cache_ram_reserve_mb,
    plan_offload,
    vram_budget_mb,
)
from lmloader.engine.planner.probes import (  # noqa: F401
    free_ram_mb,
    free_vram_mb,
    prewarm_page_cache,
    vram_total_mb,
)


def plan_for_model(model, cfg: dict) -> Optional[OffloadPlan]:
    """Convenience wrapper that measures the machine, then plans.

    显卡探测只在这个非纯入口里做一次，plan_offload 依旧不碰外部状态。
    """
    return plan_offload(model, cfg, free_vram_mb(), free_ram_mb(),
                        coefficients=hardware_costs.resolve_coefficients())


def plan_coexistence_for_models(entries: list) -> Optional[CoexistencePlan]:
    """Convenience wrapper: measures the card, then plans jointly."""
    cost = hardware_costs.resolve_coefficients()
    return plan_coexistence(entries, vram_total_mb=vram_total_mb(),
                           free_ram_mb=free_ram_mb(), coefficients=cost)
