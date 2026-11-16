"""-ub（物理批处理）该给多少 —— 按模型架构自适应，不是一刀切 512。

## 为什么不能所有模型都 512

`-ub` 决定 prefill 时每次 GPU 真正算多少 token。它同时影响两件事：prefill 吞吐
（首 token 时间）和 compute buffer 的显存占用。而"最优值"取决于专家层在不在
CPU 上，跟参数量没关系。

2026-11-16 用 `_pydiag/ub_scan_20261116.py` 实测（产品同款参数只换 -ub，
prompt 约 4300 token，每档 3 轮取稳态中位）：

    ┌──────────────────────────────┬──────────┬────────┬──────┬──────┬──────┐
    │ 模型                         │ 架构     │ 量化   │ 512  │ 1024 │ 2048 │
    ├──────────────────────────────┼──────────┼────────┼──────┼──────┼──────┤
    │ Qwen3.8-9B-distill-heretic   │ qwen35   │ NVFP4  │ 4114 │ 3671 │ 3633 │
    │ Qwen3.8-27B-NVFP4-MTP-LOW    │ qwen35   │ NVFP4  │  890 │  844 │    - │
    │ local_model（33 层专家在CPU）│ qwen35moe│ Q4_K   │  628 │  992 │ 1299 │
    │ flint-nvfp4（28 层在CPU）    │ MoE      │ NVFP4  │  463 │  607*│    - │
    └──────────────────────────────┴──────────┴────────┴──────┴──────┴──────┘
    *flint 的 -b 只有 819，这一列实为 819（ub 不能超过逻辑批）。

**dense 模型越大越慢**：512 → 1024 掉 11%，2048 掉 12%。NVFP4 的反量化与 SSM
混合层在小批时更高效，加大 ub 只是让 compute buffer 白涨（9B 上 704→1280 MiB）。

**MoE 模型正相反**：每个 token 只走 8 个专家，批越大同一专家在一批里被命中的
概率越高，CPU 侧那 28~33 层专家的矩阵乘越能摊薄 —— 1024 快 31~58%，2048 快
107%（再多占 494 MiB 显存）。这是 CPU-MoE 的批处理效应，不是巧合。

## 与 2026-10-21 那次 llbench 结论的关系

`_pydiag/llbench_ubatch.csv` 里早有一轮 llama-bench 扫描（prism-stable，
ngl 999，Bonsai 7.6GB），pp512 从 ub 128 的 1235 升到 512 的 1480，再往上
1024/2048 只到 1492/1493（+0.8%），于是把 512 定成了默认值。

那份数据没错，但它测的是 **pp512 —— 一次只跑 512 token 的 prefill**，这个长度
用 ub 512 一批就吃完了，再大当然没有收益。首 token 真正慢的场景是 4000~80000
token（WorkBuddy 首轮注入的上下文），那时批量效应才显现：同样是 4300 token，
local_model 在 ub 1024 下比 512 快 58%。

所以两条结论不冲突：**dense 保持 512（历史数据继续有效），MoE 上调到 1024
（新增长 prompt 数据）**。

## 为什么必须"按模型固定"，不能按实时显存浮动

换 -ub 就换了一套 kernel 组合。实测 9B 上第一次 prefill 要 48.29s，其中约 47s
是 CUDA 从 PTX 现场编译 sm_120 的 kernel（引擎 ARCHS 只到 900）；缓存命中后
同样的活只要 1.14s。所以 ub 一旦因为显存水位上下浮动，每次加载都会重新 JIT
一次，省下来的那点批处理效率一次就赔光。

**结论：值只由模型的静态属性（是否 MoE）和 batch 上限决定，输入只有这两个。**
显存不够时的处理是"上探失败退回 512"，不是"按水位连续调"。
"""

from __future__ import annotations

from typing import Mapping

# dense 模型实测最优。这也是引擎自己的默认值 —— 恰好就是峰值，不是随手取的。
UBATCH_DENSE = 512

# MoE 模型的起档。1024 相对 512 的实测收益：local_model +58%、flint +31%，
# 代价是 compute buffer 多 191 MiB（local_model）/ 34 MiB（flint）。
UBATCH_MOE = 1024

# 再往上一档只在显存宽裕时值得：local_model 2048 又快 31%，但多占 494 MiB。
# 不进自动档（MoE 会把专家丢到 CPU 通常正是因为显存紧），留给手填。
UBATCH_MOE_MAX = 2048

# 引擎的硬下限：低于这个数 prefill 慢到没意义，部分内核还会拒绝。
UBATCH_FLOOR = 32

# 自动档多占的显存（相对 512）。router 用它判断这一档在这张卡上是否成立：
# 实测 local_model 191 MiB、9B 192 MiB、27B 452 MiB，取上界留余量。
UBATCH_EXTRA_MB = 256


def is_moe(meta: Mapping | None) -> bool:
    """这只模型是不是 MoE 结构（有专家层）。"""
    if not isinstance(meta, Mapping):
        return False
    try:
        return (int(meta.get("moe_layer_count") or 0) > 0
                or int(meta.get("expert_count") or 0) > 0)
    except (TypeError, ValueError):
        return False


def auto_ubatch(meta: Mapping | None, batch_size: int) -> tuple[int, str]:
    """-1（自动）解出一个具体值，并回一句进日志的理由。

    batch_size 是逻辑批（``-b``），ub 不能超过它 —— 这是引擎的硬约束，
    所以 flint 那种 ``-b 819`` 的模型只能到 819，到不了 1024。
    """
    try:
        batch = max(int(batch_size or 0), UBATCH_FLOOR)
    except (TypeError, ValueError):
        batch = UBATCH_DENSE

    if is_moe(meta):
        want = UBATCH_MOE
        why = (f"MoE 结构（{int(meta.get('moe_layer_count') or 0)} 个专家层），"
               f"实测大 ub 摊薄 CPU 侧专家计算：1024 比 512 快 31~58%")
    else:
        want = UBATCH_DENSE
        why = ("dense 结构，实测 ub 越大越慢（1024 掉 11%、2048 掉 12%，"
               "且 compute buffer 白涨），512 就是峰值")

    if want > batch:
        # 逻辑批压着物理批：抬不上去就说明这只模型的 -b 本身很小。
        return batch, f"{why}；但 -b 只有 {batch}，ub 不能超过逻辑批，取 {batch}"

    return want, why
