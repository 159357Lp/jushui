"""单模型分层解算：空闲显存 → 预算 → -ngl / --n-cpu-moe。

:func:`plan_offload` 是纯函数——测量值由调用方注入，它自己从不探测显卡。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from lmloader.engine.hardware_costs import (
    CostCoefficients,
    GENERIC_COEFFICIENTS,
)
from lmloader.engine.planner.geometry import (
    _cache_bytes,
    _manual_cpu_moe,
    _meta_and_size,
    _moe_branch,
    kv_elements_per_token,
    recurrent_state_mb,
)


@dataclass
class OffloadPlan:
    n_gpu_layers: int          # 最终 -ngl；999 = 全量卸载（含 MTP/辅助层）
    layers_total: int          # 含 MTP 附加层的总层数
    free_vram_mb: float
    budget_mb: float           # 扣安全系数与固定开销后的可用预算
    tail_reserve_mb: float     # embedding+output 重尾预留
    kv_full_mb: float          # 全层满 ctx×parallel 的 KV 估算
    avg_layer_mb: float
    layers_on_disk: int        # 留在 mmap/CPU 侧的层数（预热判断用）
    prewarm_suggested: bool
    prewarm_mb: float
    reason: str                # 一句中文账目，进事件日志
    cpu_moe_layers: int = 0    # -ncmoe：把这些层数的专家权重留在 CPU
    predicted_vram_mb: float = 0.0   # 本档预计常驻（权重＋满额 KV，不含引擎缓冲）
    rs_full_mb: float = 0.0    # 本模型循环状态总量（含草稿深度倍数）；0=不适用或未知
    rs_charged_mb: float = 0.0  # 实际从预算里扣除的超出代价系数行的那部分
    # 解完之后还剩多少余量（预算 − 这一档预计占用）。调用方拿它判断"还能不能再
    # 多要一点显存干别的事"——目前唯一的用户是 -ub：MoE 自动档（1024）比 dense
    # 档（512）多占 191~452 MiB compute buffer，余量不够就得退回 512，否则加载
    # 时会紧贴着墙跑（实测 local_model 加载后只剩 270 MiB，再加 191 就是 79）。
    spare_mb: float = 0.0
    # 非空 = 这一档在内存侧根本不成立，调用方不该 spawn。只有稠密模型会被判：
    # 稠密每个 token 过一遍全部权重，留在 CPU 侧的部分一旦超出空闲内存，
    # 就等于每 token 从盘上重读差额 —— 那不是"分层到盘"，那是跑不动。
    infeasible: str = ""

    def as_dict(self) -> dict:
        return self.__dict__.copy()


class ModelInfeasibleError(Exception):
    """这只模型在这台机器上没有能跑的档位；消息本身就是给用户看的账目。"""


# 引擎不接 --cache-ram 时自带的那个体量。2026-10-21 14:39 那次塌陷就是它：
# 日志里 `cache state: 6 prompts, 4754.323 MiB (limits: 8192.000 MiB, 16128 tokens)`
# —— 卡上空闲只剩 136MB，而 prompt 缓存还留着 8192MB 的额度可以长。
ENGINE_DEFAULT_CACHE_RAM_MB = 8192.0


# 切分档位（有层留在 CPU）时要多留的那一笔显存。**它不是 prompt 缓存**——缓存
# 在主机内存（见 cache_ram_reserve_mb 的实测）。它买的是"线性账算不到的增量"：
# 实测 64k/63 层落地 15160MB，而模型账面只有 14363MB，差 797MB，后果是 3.82 t/s
# 的分页；16k/63 层更极端（账面 13510、实际 15256，且比 66 层全量还多占 54MB）。
# 也就是说这一档的显存占用根本不随 -ngl 线性下降，账面上必须留缓冲。
# 取值 1024 = 实测 797MB 向上取整再留 200MB 余量。
SPLIT_RUNTIME_RESERVE_MB = 1024.0


def cache_ram_reserve_mb(cfg: dict) -> float:
    """这一趟加载之后还会在**内存**侧长的那块地方——prompt 缓存的额度。

    2026-11-16 实测（`_pydiag/cache_ram_occupancy_20261116.py`，engine b12405）：
    灌 5 条互不相同的长 prompt，引擎日志 `cache state: 1 prompts, 851.952 MiB
    (limits: 1024.000 MiB, ...)` 已经顶到上限，而 nvidia-smi 的占用从 15695 变成
    15608（−87MiB，属计算缓冲的正常抖动）。**缓存在主机内存**，一分显存都不吃。
    引擎自己的措辞也是 "use `--cache-ram 0` to disable the prompt cache"，
    与 `--help` 里 "set the maximum cache size in MiB" 一致。

    所以这笔额度只进内存侧的账（见 plan_offload 里对 free_ram 的扣减），
    不再从显存预算里扣——旧口径把 1024MB 从 VRAM 扣掉，27B-LOW 在 15516MB
    空闲下因此解出 -ngl 63（2 层留 CPU，实测 46.4 t/s），而 -ngl 66 全量是
    64.7 t/s，凭空丢掉 28%。
    """
    raw = cfg.get("cache_ram_mb")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return ENGINE_DEFAULT_CACHE_RAM_MB
    return ENGINE_DEFAULT_CACHE_RAM_MB if value < 0 else value


def vram_budget_mb(free_vram_mb: float, cost: CostCoefficients,
                   rs_charged: float, runtime_reserve_mb: float = 0.0):
    """本次加载真正能占用的显存，以及一句能进日志的账目分解。

    系数行带了实测头寸（vram_headroom_mb > 0）才走绝对值那条式子；其余卡——
    包括通用兜底——沿用比例折扣，一条决策都不改。

    ``runtime_reserve_mb`` 是切分档位时留的运行期余量（见 SPLIT_RUNTIME_RESERVE_MB），
    与 prompt 缓存无关——缓存在主机内存（b12405 实测，见 cache_ram_reserve_mb）。
    全量门用 ``runtime_reserve_mb=0`` 的另一份预算去判：全装上时没有 CPU 层，
    也就没有那笔增量，而且这一档的存活是直接量过的（16k/66 层 15771MiB/64.69 t/s）。
    """
    if cost.vram_headroom_mb > 0:
        budget = (free_vram_mb - cost.vram_headroom_mb - runtime_reserve_mb
                  - cost.engine_context_mb - cost.base_overhead_mb - rs_charged)
        split = (f"空闲显存 {free_vram_mb:.0f}MB − 实测头寸 {cost.vram_headroom_mb:.0f}MB"
                 + (f" − 运行期余量 {runtime_reserve_mb:.0f}MB" if runtime_reserve_mb else "")
                 + f" − 引擎上下文 {cost.engine_context_mb:.0f}MB"
                 f" − 固定开销 {cost.base_overhead_mb:.0f}MB")
    else:
        budget = (free_vram_mb * cost.vram_safety_fraction
                  - cost.base_overhead_mb - rs_charged)
        split = (f"空闲显存 {free_vram_mb:.0f}MB×{cost.vram_safety_fraction:.2f}"
                 f" − 固定开销 {cost.base_overhead_mb:.0f}MB")
    return budget, split


def plan_offload(
    model,
    cfg: dict,
    free_vram_mb: Optional[float],
    free_ram_mb: Optional[float],
    coefficients: Optional[CostCoefficients] = None,
) -> Optional[OffloadPlan]:
    """Derive ngl for one load. Pure: callers inject the measurements.

    ``model`` may be a ModelRecord or the GUI/API dict (size + metadata).
    Returns None when anything essential is unmeasurable — the caller must
    then keep the manual value, never a guessed bound.

    ``coefficients`` 来自 hardware_costs 的按卡实测表；不传即用通用兜底，
    函数本身绝不探测显卡，保持可单测的纯函数性质。
    """
    cost = coefficients or CostCoefficients(**GENERIC_COEFFICIENTS)
    if free_vram_mb is None or free_vram_mb <= 0:
        return None
    meta, size_mb = _meta_and_size(model)
    layers = int(meta.get("block_count") or 0)
    hidden = int(meta.get("embedding_length") or 0)
    if not (layers and hidden and size_mb >= 1):
        return None

    # blk_groups 与 layer_bytes 是 parser 一起发布的：有组数就说明实测字节可信，
    # 每层均值就该按文件里真实的 blk 组数除。草稿嵌在最后一组（NVFP4-LOW 的
    # blk.64.nextn.*）时，block_count+1=66 会把 65 层的体重摊到 66 层上，
    # 单层估小 0.8%，全量门与部分卸载都跟着偏乐观。
    groups = int(meta.get("blk_groups") or 0)
    if not 0 < groups <= layers + 1:
        # 组数只能比 block_count 多一个（草稿独立成组）。DB 里缓存的旧/坏 metadata
        # 若报出别的数，宁可退回层算术，也不能拿它当每层均值的分母。
        groups = 0
    layers_total = groups or layers + (1 if meta.get("supports_mtp") else 0)
    ctx = int(cfg.get("ctx_size") or 4096)
    parallel = max(1, int(cfg.get("parallel") or 1))

    # 重尾：embedding 与 output 层。有张量表实测就用实测字节；没有才退回
    # vocab×hidden×2字节×2 的 f16 猜测——量化表（NVFP4/三元）远小于 f16，
    # 那个猜测能把重尾估大一倍，把单层均值估小一半，全量门随之误判。
    vocab = int(meta.get("vocab_size") or 0)
    layer_bytes = int(meta.get("layer_bytes") or 0)
    measured_tail_bytes = int(meta.get("tail_bytes") or 0)
    measured = (layer_bytes > 1 << 20 and measured_tail_bytes > 1 << 20
                and layer_bytes + measured_tail_bytes <= size_mb * 1024 * 1024)
    if measured:
        tail_mb = measured_tail_bytes / (1024 * 1024)
        trunk_mb = layer_bytes / (1024 * 1024)
        tail_src = "张量表实测"
    else:
        if vocab:
            tail_mb = (2 * vocab * hidden * 2) / (1024 * 1024)
            tail_src = "vocab×hidden 的 f16 估算"
        else:
            tail_mb = size_mb * cost.fallback_tail_fraction
            tail_src = "按体量比例兜底"
        # 估算值才需要封顶：实测字节不会凭空超过文件本身。
        tail_mb = min(tail_mb, size_mb * cost.max_tail_fraction)
        trunk_mb = max(size_mb - tail_mb, 1.0)

    avg_layer_mb = trunk_mb / layers_total

    # KV 只按上 GPU 的层预留，但满额先算出来作为线性方程的系数。
    kv_elems = kv_elements_per_token(meta)
    kv_geometry_exact = kv_elems is not None
    if not kv_geometry_exact:
        kv_elems = 2 * hidden * layers_total
    cb = _cache_bytes(cfg.get("cache_type_k", "q4_0"))
    kv_full_mb = ctx * kv_elems * cb / (1024 * 1024) * parallel
    kv_src = "几何精算" if kv_geometry_exact else "按 MHA 上限估计"
    if kv_geometry_exact and meta.get("supports_mtp") and cfg.get("mtp_enabled", True):
        # 开着 MTP 时草稿层的 KV 不吃 --cache-type-k/v：引擎一律按 f16 存这一层
        # （实测 ctx 16000 → 63.0 MiB、65536 → 256.0 MiB，正好 1 层 × 4 头 ×
        # (256+256) × 2B）。上面的 kv_elements_per_token 已经把这一层算进 trunk 的
        # 量化价，这里只补差价，否则满 ctx 少算 184 MiB，解出来的 -ngl 偏激进。
        # 关掉 MTP 就不能补：引擎那一趟压根不分配草稿 buffer，实测见
        # _pydiag/spec_flags_results.csv 的 no_mtp 行（KV 只有 284，没有 ＋63）。
        d_heads = int(meta.get("attention_head_count_kv") or 0)
        d_k = int(meta.get("attention_key_length") or 0)
        d_v = int(meta.get("attention_value_length") or 0) or d_k
        if d_heads and d_k:
            kv_full_mb += ctx * d_heads * (d_k + d_v) * (2.0 - cb) / (1024 * 1024) * parallel
            kv_src = "几何精算＋草稿层按 f16"

    # 循环状态：与 ctx 无关，但随模型几何、草稿深度和槽位数走，代价系数行里
    # 那笔混着的开销只覆盖校准用的那只模型。超出部分必须单独扣，否则规划器会
    # 把状态大三倍的旗舰判成"装得下"——实测 32k/40k 全驻留塌到 4~5 t/s 就是这一笔。
    draft_positions = 0
    if meta.get("supports_mtp") and cfg.get("mtp_enabled", True):
        # 与 router 下发 --spec-draft-n-max 的截断保持一致，规划算的是引擎真会
        # 分配的那份，不是配置里写野了的数。
        draft_positions = max(0, min(int(cfg.get("spec_draft_max") or 1), 16))
    rs_full = recurrent_state_mb(meta, draft_positions, parallel)
    rs_charged = max(0.0, (rs_full or 0.0) - cost.overhead_rs_mb)
    if rs_full is None:
        rs_note = "循环状态几何未知，未计价"
    elif rs_charged > 0:
        rs_note = (f"循环状态 {rs_full:.0f}MB（草稿深度 {draft_positions}×{parallel} 槽）"
                   f"比系数行里的 {cost.overhead_rs_mb:.0f}MB 多 {rs_charged:.0f}MB")
    else:
        rs_note = f"循环状态 {rs_full:.0f}MB 已由系数行的 {cost.overhead_rs_mb:.0f}MB 覆盖"

    # prompt 缓存记在内存侧：b12405 上它连一 MiB 显存都不吃（见
    # cache_ram_reserve_mb 的实测），但内存要给够——留在 CPU/盘上的层同样住内存。
    cache_reserve_mb = cache_ram_reserve_mb(cfg)
    ram_avail_mb = (None if free_ram_mb is None
                    else max(0.0, free_ram_mb - cache_reserve_mb))
    # 两份预算，只差"运行期余量"这一笔：
    #   * budget_mb      —— 切分档位时用。真要把层留在 CPU，KV 之外还会长出按 ctx
    #     走的计算缓冲（实测 64k/63 层比账面多约 800MB，落地就是 3.82 t/s 分页），
    #     所以这一档留一笔余量，等于旧口径里被误当成"prompt 缓存"的那 1024MB。
    #   * full_budget_mb —— 全量门用。全装上时没有 CPU 层，也就没有那笔增长，
    #     而且这一档的存活是直接量过的（16k/66 层 15771MiB、64.69 t/s），
    #     再拿 1024MB 去挡它就等于白白掉到 63 层的 46.4 t/s。
    budget_mb, budget_split = vram_budget_mb(free_vram_mb, cost, rs_charged,
                                             SPLIT_RUNTIME_RESERVE_MB)
    full_budget_mb, _ = vram_budget_mb(free_vram_mb, cost, rs_charged)

    moe = _moe_branch(meta, size_mb, budget_mb, kv_full_mb)
    if moe:
        manual = _manual_cpu_moe(cfg, moe)
        auto_layers = moe["cpu_moe_layers"]
        if manual is not None:
            moe["cpu_moe_layers"] = manual
        n_keep = moe["moe_layers"] - moe["cpu_moe_layers"]
        predicted_mb = (moe["dense_mb"] + kv_full_mb + n_keep * moe["per_layer_mb"]
                        + rs_charged)
        prewarm = bool(
            moe["cpu_moe_layers"] and ram_avail_mb
            and ram_avail_mb >= size_mb * cost.prewarm_ram_margin)
        reason = (
            f"MoE 专家分层：{budget_split} − {rs_note} → 预算 {budget_mb:.0f}MB"
            f"（系数来源：{cost.source}）；"
            f"权重 {size_mb:.0f}MB 中专家 {moe['expert_mb']:.0f}MB"
            f"（{moe['expert_count']} 选 {moe['expert_used']}，每层 {moe['per_layer_mb']:.0f}MB），"
            f"非专家 {moe['dense_mb']:.0f}MB＋满额 KV {kv_full_mb:.0f}MB（{kv_src}）后余 {budget_mb - moe['dense_mb'] - kv_full_mb:.0f}MB，"
            f"-ngl 999 保注意力与 KV 全驻留，--n-cpu-moe {moe['cpu_moe_layers']}"
            f"（{n_keep}/{moe['moe_layers']} 层专家留显存）"
            + (f"，手填档覆盖自动解算的 {auto_layers} 层" if manual is not None else "")
            + f"，GPU 侧预计占 {predicted_mb:.0f}MB"
        )
        return OffloadPlan(
            n_gpu_layers=999, layers_total=layers_total,
            free_vram_mb=round(free_vram_mb, 1), budget_mb=round(budget_mb, 1),
            tail_reserve_mb=round(tail_mb, 1), kv_full_mb=round(kv_full_mb, 1),
            avg_layer_mb=round(moe["per_layer_mb"], 1),
            layers_on_disk=moe["cpu_moe_layers"],
            prewarm_suggested=prewarm, prewarm_mb=round(size_mb, 1),
            reason=reason, cpu_moe_layers=moe["cpu_moe_layers"],
            predicted_vram_mb=round(predicted_mb, 1),
            rs_full_mb=round(rs_full or 0.0, 1), rs_charged_mb=round(rs_charged, 1),
            spare_mb=round(max(budget_mb - predicted_mb, 0.0), 1),
        )

    # 全量门先判，不与线性解绑定：全量门看的是引擎搬不走的那部分——实测过张量表
    # 时，块层＋满额 KV＋循环状态装得下就放行 999，重尾由 llama.cpp 装载时自行
    # 留在内存（实测 -ngl 66 把 token_embd 644MB 留在内存、output 833MB 压上卡，
    # 自报显存权重 14160MB = 块层 13327＋833）。没有实测字节时不能假设引擎会搬家，
    # 只能按整只文件的旧门判。判定用 full_budget_mb（不含运行期余量）。
    need_full_mb = (trunk_mb if measured else size_mb) + kv_full_mb + rs_charged
    if need_full_mb <= full_budget_mb:
        ngl_out, ngl_eff = 999, layers_total
        why = ""
    elif budget_mb <= 0:
        ngl_out, ngl_eff = 0, 0
        why = "空闲显存不足，全部层留在 CPU"
    else:
        # ngl*avg + kv_full*(ngl/layers_total) <= budget 的整数解，且绝不解到
        # 总层数（那是全量门的语义，走上面那条）。部分卸载时重尾两张表留在
        # CPU 侧，不占这份预算。
        ngl_exact = budget_mb / (avg_layer_mb + kv_full_mb / layers_total)
        ngl_out = ngl_eff = max(0, min(int(ngl_exact), layers_total - 1))
        why = ""
    disk = layers_total - ngl_eff
    predicted_mb = (
        size_mb + kv_full_mb if ngl_out == 999
        else ngl_eff * (avg_layer_mb + kv_full_mb / layers_total)
    ) + rs_charged

    # 预热只在全量卸载之外有意义：真有层留在盘上按需缺页时才值得提前
    # 读进 page cache，且空闲 RAM 必须容得下整个模型并留余量。
    prewarm = False
    if disk > 0 and ram_avail_mb and ram_avail_mb >= size_mb * cost.prewarm_ram_margin:
        prewarm = True

    # 稠密模型的内存侧硬门：留在 CPU 侧的权重必须装得进空闲内存。MoE 的正常档
    # 在上面已经 return，天然不进这里——它每个 token 只碰被路由到的那几层专家，
    # 留在盘上的部分是"按需缺页"；稠密模型每个 token 过一遍全部权重，留在盘上的
    # 部分是"每 token 重读"，超出空闲内存的那一截就是每秒都要付的账。
    # （MoE 只有在注意力+KV 都放不下时才退到这条通用解，那时它同样没有弹性档。）
    infeasible = ""
    cpu_side_mb = tail_mb + disk * avg_layer_mb
    # 判"测没测到"看 free_ram_mb（探针失败给 None，此时不许拒），
    # 判"够不够"看扣掉 prompt 缓存之后的 ram_avail_mb——缓存能把可用内存吃到 0。
    if disk > 0 and free_ram_mb and free_ram_mb > 0 and cpu_side_mb > ram_avail_mb:
        infeasible = (
            f"这只模型在这台机器上没有能跑的档位：{layers_total} 层稠密权重共 "
            f"{size_mb / 1024:.1f}GB，显存预算 {max(budget_mb, 0):.0f}MB 只容得下 "
            f"{ngl_out} 层，剩下 {disk} 层加 embedding/output 约 {cpu_side_mb / 1024:.1f}GB "
            f"要留在内存，而加载前空闲内存只有 {ram_avail_mb / 1024:.1f}GB"
            f"（已扣掉 prompt 缓存的 {cache_reserve_mb:.0f}MB）。放不下的那 "
            f"{(cpu_side_mb - ram_avail_mb) / 1024:.1f}GB 稠密模型每个 token 都要从盘上"
            f"重读一遍，不是慢一点，是跑不动。想强行试跑就在模型的齿轮里取消勾选"
            f"「自动分层」、手填一个 -ngl（那只存过配置的模型仍按配置逐字执行）。"
        )

    reason = (
        f"自动分层：{budget_split} − {rs_note} → 预算 {max(budget_mb, 0):.0f}MB；"
        f"全量门按不含运行期余量的 {full_budget_mb:.0f}MB 判"
        f"（prompt 缓存 {cache_reserve_mb:.0f}MB 记在主机内存，只有内存侧扣它）"
        f"（系数来源：{cost.source}）；"
        f"重尾预留 {tail_mb:.0f}MB（{tail_src}），"
        f"单层均 {avg_layer_mb:.0f}MB，满额 KV {kv_full_mb:.0f}MB（ctx {ctx}×{parallel} 槽，{kv_src}），"
        f"解出 -ngl={ngl_out}，GPU 侧预计占 {predicted_mb:.0f}MB，留盘 {disk} 层"
        + (f"（{why}）" if why else "")
    )
    return OffloadPlan(
        n_gpu_layers=ngl_out, layers_total=layers_total,
        free_vram_mb=round(free_vram_mb, 1), budget_mb=round(budget_mb, 1),
        tail_reserve_mb=round(tail_mb, 1), kv_full_mb=round(kv_full_mb, 1),
        avg_layer_mb=round(avg_layer_mb, 1), layers_on_disk=disk,
        prewarm_suggested=prewarm, prewarm_mb=round(size_mb, 1),
        reason=reason,
        predicted_vram_mb=round(predicted_mb, 1),
        rs_full_mb=round(rs_full or 0.0, 1), rs_charged_mb=round(rs_charged, 1),
        infeasible=infeasible,
        # 全量档的余量按全量门的预算算（那才是这一档真正在用的口径）；
        # 切分档按带运行期余量的 budget 算。
        spare_mb=round(max(
            (full_budget_mb - need_full_mb) if ngl_out == 999
            else (budget_mb - predicted_mb), 0.0), 1),
    )
