"""多模型共存账本：整卡常驻上限 → 每个引擎的常驻额度。

为什么不是 ``free_vram_mb()``：free 只拦得住后加载的那只，绝不为它把已在卡上的
模型往下压，两只合计仍能落进 WDDM 分页区一起掉速。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

from lmloader.engine.hardware_costs import (
    CostCoefficients,
    GENERIC_COEFFICIENTS,
)
from lmloader.engine.planner.geometry import _meta_and_size, moe_dims
from lmloader.engine.planner.offload import plan_offload
from lmloader.logger import logger


@dataclass
class CoexistencePlan:
    """Two or more engines resident at once, fitted to one card ceiling."""

    feasible: bool
    ceiling_mb: float        # 整卡可常驻上限（含每个引擎的缓冲）
    total_mb: float          # 本方案下所有引擎常驻合计
    headroom_mb: float       # ceiling − total；负数即方案本身越界
    spill_mb: float          # 不在显存里的权重（落内存/磁盘）
    spill_destination: str
    plans: dict              # 模型名 -> OffloadPlan
    footprints: dict         # 模型名 -> 该档的真实常驻 MiB（含引擎缓冲）
    rigid_names: list        # 没有让步余地的模型（非 MoE 或钉选）
    reload_names: list       # 需要重载让步的已加载模型
    reason: str

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["plans"] = {k: v.as_dict() for k, v in self.plans.items()}
        return d


def _free_for_footprint(footprint_mb: float, cost: CostCoefficients) -> float:
    """The free-VRAM reading that makes plan_offload land on footprint_mb.

    plan_offload 的账是 budget = free×safety − overhead，解出的 predicted 只会
    ≤ budget，而一个引擎的真实常驻 = predicted + overhead（overhead 实测就是一
    引擎的计算+状态缓冲峰值）。取 free = footprint/safety 让 budget 恰好等于
    footprint − overhead，向下整除只会少不会多 —— 合计常驻因此恒 ≤ 整卡上限。
    把 footprint 当成 budget 再补一次 overhead，就会多放行一层专家，实测越界
    320MB 而方案依旧自称可行。

    共存账本先按整卡上限定出每个引擎的常驻额度，再翻译成 plan_offload 认识的
    空闲显存，卸载解算依旧只有它一个 owner —— 两处各写一遍正是 KV 估算曾经
    偏离 llama.cpp 打印 16.8 倍的成因。
    """
    return footprint_mb / cost.vram_safety_fraction


# 已加载模型的实际常驻与方案 allotment 相差不到这个数就不折腾重载。
YIELD_TOLERANCE_MB = 64.0


def plan_coexistence(
    entries: list,
    *,
    vram_total_mb: Optional[float],
    free_ram_mb: Optional[float] = None,
    coefficients: Optional[CostCoefficients] = None,
) -> Optional[CoexistencePlan]:
    """Joint tiering for N models that must stay resident together.

    ``entries``: ``{"model": ModelRecord|dict, "cfg": dict, "pinned": bool,
    "resident_mb": float|None, "vision_mb": float|None, "name": str}`` —
    ``resident_mb`` is the engine-self-reported footprint of an already-loaded
    instance, used only to decide who must yield; ``vision_mb`` is the mounted
    vision encoder (mmproj) that the engine's own breakdown does not count.

    Why a separate ledger instead of ``free_vram_mb()``: nvidia-smi's *free*
    figure stops a second load from overflowing, but it never moves the
    incumbent down, so the pair can sit jointly in WDDM paging territory where
    every engine on the card decays together. The ceiling here is the measured
    non-paging resident peak (物理显存 × paging_ceiling_fraction), and each
    engine's own non-weight buffers (``base_overhead_mb``), its CUDA context
    (``engine_context_mb``) and any mounted mmproj are priced per entry, so
    Σ(predicted + 这三项) is directly comparable to the ceiling. Measured on the
    5080: two engines + one d3 mmproj really occupied 14858MB while the ledger
    without those two allowances said 13902MB — 736MB past the ceiling, and
    decode fell from the 48.29 t/s plateau to 39-45 t/s.

    Returns None when anything essential is unmeasurable — same rule as
    plan_offload: the caller keeps manual semantics, never a guessed bound.
    """
    cost = coefficients or CostCoefficients(**GENERIC_COEFFICIENTS)
    if not vram_total_mb or vram_total_mb <= 0 or not entries:
        return None
    ceiling = vram_total_mb * cost.paging_ceiling_fraction

    priced = []
    vision_total = 0.0
    for index, entry in enumerate(entries):
        model = entry.get("model")
        cfg = entry.get("cfg") or {}
        meta, size_mb = _meta_and_size(model)
        name = (entry.get("name") or getattr(model, "name", None)
                or (model.get("name") if isinstance(model, dict) else None)
                or f"模型{index + 1}")
        # 每进程三份自有开销：自报口径量不到的 CUDA 上下文，和引擎挂载但从不
        # 计入 breakdown 的视觉编码器。合进 base_overhead_mb 一起走 plan_offload
        # 的预算，budget = free×safety − 这一份，footprint 才能与整卡上限同径。
        vision_mb = max(0.0, float(entry.get("vision_mb") or 0.0))
        vision_total += vision_mb
        entry_cost = replace(cost, base_overhead_mb=(
            cost.base_overhead_mb + cost.engine_context_mb + vision_mb))
        full = plan_offload(model, cfg, _free_for_footprint(size_mb + 1e6, entry_cost),
                            free_ram_mb, entry_cost)
        if full is None:
            logger.info(f"共存规划：{name} 几何不可测，交回手动语义")
            return None
        moe = moe_dims(meta, size_mb)
        rigid = moe is None or bool(entry.get("pinned"))
        footprint = full.predicted_vram_mb + entry_cost.base_overhead_mb
        resident = entry.get("resident_mb")
        # 实测口径是引擎自报（含计算缓冲与状态层，缺上下文与 mmproj），补齐到
        # 与 footprint 同径再比，否则"越界 64MB 才让位"实际是越界 300MB 才让位。
        resident_priced = (None if resident is None
                           else float(resident) + cost.engine_context_mb + vision_mb)
        # 不肯让位的模型按"卡上真实驻留"记账，而不是按 GGUF 几何推算：vLLM/d3
        # 那类引擎的缓冲构成与 llama.cpp 不同，估算只会低估；低估一只就等于
        # 把整卡上限多放行一只，翻页的仍是全体。弹性档不套用这条——它正是
        # 要被压小的那一只，用实测值当上限就永远得不出让步结论。
        if rigid and resident_priced and resident_priced > footprint:
            footprint = resident_priced
        # 弹性模型能让到的最低处：非专家权重 + 满额 KV + 引擎缓冲。
        floor = footprint if rigid else (
            size_mb - moe["expert_mb"] + full.kv_full_mb
            + entry_cost.base_overhead_mb)
        priced.append({
            "name": name, "model": model, "cfg": cfg, "moe": moe,
            "size_mb": size_mb, "full": full, "footprint": footprint,
            "floor": floor, "rigid": rigid, "cost": entry_cost,
            "resident_priced": resident_priced,
        })

    rigid_total = sum(p["footprint"] for p in priced if p["rigid"])
    elastic_floor = sum(p["floor"] for p in priced if not p["rigid"])
    rigid_names = [p["name"] for p in priced if p["rigid"]]
    need = rigid_total + elastic_floor
    if need > ceiling:
        worst = min(priced, key=lambda p: p["footprint"] - p["floor"])
        return CoexistencePlan(
            feasible=False, ceiling_mb=round(ceiling, 1),
            total_mb=round(need, 1), headroom_mb=round(ceiling - need, 1),
            spill_mb=0.0, spill_destination="未规划", plans={}, footprints={},
            rigid_names=rigid_names, reload_names=[],
            reason=(
                f"共存不可行：整卡常驻上限 {ceiling:.0f}MB（物理显存 {vram_total_mb:.0f}MB×"
                f"{cost.paging_ceiling_fraction:.4f}，来源：{cost.source}），"
                f"但{'、'.join(p['name'] for p in priced)} 即使全部退到最低档也要 "
                f"{need:.0f}MB —— 缺口 {need - ceiling:.0f}MB。"
                f"「{'、'.join(rigid_names)}」没有让步余地（非 MoE 或钉选决策模型），"
                f"最小的一档还要 {worst['floor']:.0f}MB（权重+满额 KV+引擎缓冲）。"
                f"请调小上下文/并行槽位，或先卸载一个模型。"
            ),
        )

    leftover = ceiling - need
    expert_demand = sum(p["moe"]["expert_mb"] for p in priced if not p["rigid"])
    plans, foot_map, total, spill, reloads, upgrades = {}, {}, 0.0, 0.0, [], []
    entry_spill: dict[str, float] = {}
    for p in priced:
        if p["rigid"]:
            plan, p["allotment"] = p["full"], p["footprint"]
        else:
            # 按专家体量分摊余量：只有一个弹性模型时它独占余量，正是
            # 「35B 给钉选的 d3-mini 让步」的算术形态。
            share = (leftover * p["moe"]["expert_mb"] / expert_demand
                     if expert_demand else 0.0)
            p["allotment"] = p["floor"] + share
            plan = plan_offload(p["model"], p["cfg"],
                                _free_for_footprint(p["allotment"], p["cost"]),
                                free_ram_mb, p["cost"]) or p["full"]
        footprint = plan.predicted_vram_mb + p["cost"].base_overhead_mb
        if p["rigid"]:
            footprint = max(footprint, p["footprint"])   # 让不掉的按实测计
        plans[p["name"]] = plan
        foot_map[p["name"]] = round(footprint, 1)
        total += footprint
        entry_spill[p["name"]] = max(
            0.0, p["size_mb"] - (plan.predicted_vram_mb - plan.kv_full_mb))
        spill += entry_spill[p["name"]]
        resident = p["resident_priced"]
        if resident is None:
            continue
        if footprint < resident - YIELD_TOLERANCE_MB:
            reloads.append(p["name"])
        elif footprint > resident + YIELD_TOLERANCE_MB:
            upgrades.append(p["name"])

    # 手填档能把一只模型钉在它分到的额度之外：2026-10-19 02:55 实测——上一次让步
    # 由账本代笔写回的 --n-cpu-moe 27 这轮被当成手填档尊重，合计 14907MB 越界
    # 785MB 却仍标着"可行"。联合解算没有权限覆盖用户手感，所以这里只能判不可行，
    # 并把"改成多少才塞得下"直接算给他看。
    overs = [p for p in priced
             if foot_map[p["name"]] > p["allotment"] + YIELD_TOLERANCE_MB]
    if total > ceiling + 1.0:
        hints = []
        for p in overs:
            auto = plan_offload(p["model"],
                                {**p["cfg"], "cpu_moe_layers": -1,
                                 "n_gpu_layers": -1},
                                _free_for_footprint(p["allotment"], p["cost"]),
                                free_ram_mb, p["cost"])
            if auto and auto.cpu_moe_layers:
                key, move = "cpu_moe_layers", f"--n-cpu-moe {auto.cpu_moe_layers}"
            elif auto and auto.n_gpu_layers and auto.n_gpu_layers != 999:
                key, move = "n_gpu_layers", f"-ngl {auto.n_gpu_layers}"
            else:
                key, move = "cpu_moe_layers", "-1（交给自动分层）"
            hand = p["cfg"].get(key, -1)
            hints.append(f"{p['name']} 的运行配置把 {key}={hand} 钉死了，"
                         f"它这一档要 {foot_map[p['name']]:.0f}MB，分给它只有 "
                         f"{p['allotment']:.0f}MB —— 改成 {move} 才不再越界")
        return CoexistencePlan(
            feasible=False, ceiling_mb=round(ceiling, 1),
            total_mb=round(total, 1), headroom_mb=round(ceiling - total, 1),
            spill_mb=round(spill, 1), spill_destination="未规划", plans={},
            footprints={}, rigid_names=rigid_names, reload_names=[],
            reason=(
                f"共存不可行：{'；'.join(hints)}。整卡常驻上限 {ceiling:.0f}MB"
                f"（物理 {vram_total_mb:.0f}MB×{cost.paging_ceiling_fraction:.4f}，"
                f"来源：{cost.source}），按现状合计 {total:.0f}MB 越界 "
                f"{total - ceiling:.0f}MB —— 越界付的是全体引擎一起掉速，不是崩，"
                f"所以照旧不拦加载，只把账报在这里。"
            ),
        )
    if free_ram_mb is None:
        destination = "内存（空闲内存未测到，未校验）"
    elif spill <= free_ram_mb:
        destination = f"内存（空闲 {free_ram_mb:.0f}MB 容得下）"
    else:
        destination = f"内存＋磁盘（会缺页：缺 {spill - free_ram_mb:.0f}MB 内存）"

    # 显存与内存是方向相反的两条边界：专家层推得越深（nc 越大）显存越省、内存分片越多。
    # 只按显存解算会挑出一档"合法但内存装不下"的，2026-10-19 03:30 实测就是这么掉到
    # 33.6 t/s 的（越界那一档反而 39.6–45.2）。这里把内存侧的上限一并算出来，两头
    # 没有交集时把两个数都报给他——账本没有权限替他选要违哪一边。
    fights = []
    if free_ram_mb is not None:
        for p in priced:
            nc = plans[p["name"]].cpu_moe_layers
            if p["rigid"] or not nc:
                continue
            per_layer = p["moe"]["expert_mb"] / max(1, p["moe"]["moe_layers"])
            room = max(0.0, free_ram_mb - (spill - entry_spill[p["name"]]))
            hi = int(room // per_layer)
            if nc > hi:
                fights.append(
                    f"{p['name']} 显存侧要求 --n-cpu-moe ≥ {nc}，内存侧只容得下 "
                    f"≤ {hi}（每层 {per_layer:.0f}MB，扣掉别只的分片后这只还能占 "
                    f"{room:.0f}MB 内存）")

    picks = "；".join(
        f"{p['name']} 常驻 {plans[p['name']].predicted_vram_mb:.0f}MB"
        + (f"（--n-cpu-moe {plans[p['name']].cpu_moe_layers}）"
           if plans[p["name"]].cpu_moe_layers else "（全量驻留）")
        for p in priced
    )
    reason = (
        f"共存账：整卡常驻上限 {ceiling:.0f}MB（物理 {vram_total_mb:.0f}MB×"
        f"{cost.paging_ceiling_fraction:.4f}，来源：{cost.source}；桌面底噪已含在"
        f"上限折算里）；固定档 {'、'.join(rigid_names) or '无'} 共 {rigid_total:.0f}MB，"
        f"弹性档先各自留底 {elastic_floor:.0f}MB，余量 {leftover:.0f}MB 按专家体量分账 → "
        f"{picks}；每进程另计 CUDA 上下文 {cost.engine_context_mb:.0f}MB×{len(priced)}"
        + (f"，挂载的视觉编码器 {vision_total:.0f}MB" if vision_total else "，无视觉编码器")
        + f"；合计 {total:.0f}MB "
        + (f"≤ {ceiling:.0f}MB，余 {ceiling - total:.0f}MB" if total <= ceiling
           else f"已越过 {ceiling:.0f}MB 上限 {total - ceiling:.0f}MB")
        + f"；落显存之外的权重 {spill:.0f}MB → {destination}"
        + (f"；两头没有交集：{'；'.join(fights)} —— 这一对怎么档都要缺页或越界，"
           f"只有卸载一只或调小上下文才能让两边同时留得住" if fights else "")
    )
    if reloads:
        reason += f"；需重载让步：{'、'.join(reloads)}"
    if upgrades:
        reason += f"（{'、'.join(upgrades)} 若重载可回收更多显存、decode 更快，本次不强制）"

    return CoexistencePlan(
        feasible=True, ceiling_mb=round(ceiling, 1), total_mb=round(total, 1),
        headroom_mb=round(ceiling - total, 1), spill_mb=round(spill, 1),
        spill_destination=destination, plans=plans, footprints=foot_map, rigid_names=rigid_names,
        reload_names=reloads, reason=reason,
    )
