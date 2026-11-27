# 2026-11-27 NInfer 性能数据集

NInfer 引擎接入 `.ninfer` 容器（`Ternary-Bonsai-2.5-27B-PTQ1_0`，PTQ1_0，5.88 GiB 权重）
之后的整轮调参实验。**28 行离线测量 + 12 行产品路径 live 记录**。

## 三份产出

| 文件 | 内容 |
|---|---|
| `speed_records_2026-11-27.csv` | 主表，28 行 × 35 列，一次测量一行 |
| `live_records_2026-11-27.csv` | 掬水 API 端到端的 live 记录，12 行 —— **配置切换前后的真实对比** |
| `run_config_snapshot_2026-11-27.json` | 引擎配置 + 每个采纳/否决项的理由 + DB 全量 live 记录 |

原始数据（`raw_20261127/`，3 份 JSON + 33 份引擎日志）与产生它的探针
（`probes_20261127/`，4 个脚本）都在同目录，CSV 里任何一格都能顺着这两层找回去。
**原始 JSON 与日志未改一字。**

## schema（与 11-15 的 llama 侧不合并）

```
批次 实验组 引擎参数 spec draft_tokens kv_dtype gdn_fp16 fast_prefill
prefill_cublas prefill_chunk graph_allow_mib adaptive_mtp lm_head_draft
full_draft_head gpu_clock_floor max_context prompt_tok gen_tok 轮数
中位decode 最低decode 最高decode 极差pct 中位prefill 中位ttft_ms
峰值显存MiB kv_tokens kv_runtime_gib free_mib engine_ready_s weights_s
mtp接受率pct 接受率样本 结论 备注
```

不与 11-15 那份（`speed_records_2026-11-15.csv`）合并的原因：那份的轴是
`ngl / n_cpu_moe / moe_cache_mib / ubatch`，全是 llama.cpp 的概念；这份的轴是
`spec / draft_tokens / kv_dtype / graph_allowance`，全是 NInfer 的概念。两边唯一的
共同列是"速度"，列语义不同，硬对齐会重演 10-21 那次列位漂移。

`中位/最低/最高/极差` 一律由脚本从 `rounds[]` 现算，不抄探针自报的 median。

## 三个批次

| 批次 | 组数 | 负载 | 轮数 | 用途 |
|---|---:|---|---:|---|
| `ab1-explore` | 13 | 短 prompt 88 tok | 1 | 探索各开关的单独效果。**单样本，只能当方向性证据** |
| `ab1` | 4 | 短 prompt 88 tok | 1 | baseline / best / best_64k / best_256k |
| `ab2` | 9 | 长 prompt 4,681 tok | 2 | 在长 prompt 下复核，并逐个否决伪优化项 |
| `dtab` | 2 | 短 prompt 88 tok | 6 | d3/d4 的 A/B/A/B 交替复核（3 轮 × 2 请求） |

`ab1-explore` 那 13 组当时只打了日志，JSON 没存下来 —— 参数从
`probes_20261127/ninfer_speed_ab_20261127.py` 的 `GROUPS` 定义补回，数据全部由日志解析。

## 本轮结论

### 采纳

| 项 | 数据 | 理由 |
|---|---|---|
| `--spec mtp --draft-tokens 3` | 86.7 → 141.3 t/s（+63%） | 提速全部来自 MTP。**反证**：`combo_nospec`（同配方去掉 spec）只有 87.4 t/s |
| `--kv-dtype rk8v4` | 速度持平（88.1 vs 86.7），容量 120,192 → 299,648 | rk8v4 的价值是**容量不是速度**。bf16 下开 spec 会把容量压到 100,800 |
| `--cuda-graph-allowance-mib 256` | 官方配方项 | 不给的话 KV sizing 只留 24 MiB 而图需要 ~50 MiB，引擎会 WARN 降级 |
| `--gdn-state-fp16` / `--fast-prefill-kernel` | 官方配方项 | 无独立 A/B（与其他项捆绑） |

### 否决

| 项 | 数据 |
|---|---|
| `--prefill-cublas --prefill-chunk 4096` | 长 prompt 下 139.52 vs 146.66（-4.9%），且 KV 容量掉到 244,544 |
| `--full-draft-head` | 139.37 vs 146.66（-5.0%），极差 6.3% |
| `--lm-head-draft` | 146.54 vs 146.66，持平无增益 |
| `--adaptive-mtp` | 145.13 vs 146.66，无增益 |
| `--gpu-clock-floor 2400` | 137.65 vs 146.66（-6.1%）；**对 baseline 也降速**（84.35 vs 82.96）—— 时钟不是瓶颈，2400 反而压制 boost |
| `draft-tokens 4` | 单轮 +2.6%，交替复核后中位更低（137.78 vs 144.03）且有偶发掉速 |
| `draft-tokens 5 / 6` | 接受率掉到 38.2% / 23.7%，比不开 spec 还慢 |
| `max-context 64k / 256k` | 145.7 / 145.3，容量不变，无额外收益 → 采纳 32k 默认 |

### 产品路径验证（live 表）

`live_records_2026-11-27.csv` 是掬水 API 端到端的真实记录，配置切换前后分得清清楚楚：

| 阶段 | 条数 | decode 中位 |
|---|---:|---:|
| 线上现状（无优化参数） | 9 | 86.9 t/s（80.7 ~ 99.4） |
| 已优化（全部参数生效） | 3 | 209.0 t/s（198.1 ~ 215.9） |

**2.41×**，与离线探针的 1.7× 差距来自产品路径的 prompt 更短（34 tok vs 88 tok），
prefill 占比更低。这张表的价值是**配置没生效会立刻暴露** —— 前 9 条的
`args_json` 里没有任何 `--spec`，一眼就能看出参数当时没传下去。

## 三个坑

1. **"显存占满导致慢"不成立**。峰值显存最高的那组（baseline 15,689 MiB）恰恰是最慢的
   （86.7 t/s），而优化后 15,376 MiB 反而快到 146.7 t/s。真正决定速度的是
   MTP 接受率，不是显存占用率。

2. **draft-tokens 必须交替复核**。单轮测 d4 比 d3 快 2.6%（150.51 vs 146.66），
   A/B/A/B 交替 6 样本后 d4 的中位反而更低（137.78 vs 144.03），且第 6 个样本
   偶发掉到 115.82 t/s（极差 16.9%）。d3 极差只有 0.4%。

3. **接受率随 draft 宽度单调下降**，这是速度天花板的直接决定因素：

   | draft | 1 | 2 | 3 | 4 | 5 | 6 |
   |---|---:|---:|---:|---:|---:|---:|
   | 接受率 | 76.8% | 60.9% | 52.9% | 44.1% | 38.2% | 23.7% |
   | decode t/s | 112.1 | 133.7 | 145.3 | 143.0 | 141.8 | 107.3 |

   接受率掉到 24% 时，投机解码的收益被验证开销吃掉，比不开 spec 还慢 20%。

## 重跑

```bash
py -3.12 _pydiag/make_speed_records_20261127.py --check
py -3.12 _pydiag/make_speed_records_20261127.py
```

`--check` 断言 18 个锚点（baseline 86.7 / best 141.3 / long_baseline 82.96 /
long_best 146.66 / d3 144.03 / d4 最低 115.82 / 接受率单调下降 / 反向对照
combo_nospec 必须慢于 combo / live 表配置切换前后必须分得开且优化后快 ≥1.5×），
抄数出错直接点名。

探针本身依赖本机路径（`D:\掬水\...`、`D:\ninfer_build\...`、端口 8097/8098/8099），
换机需改常量。

## 尚未覆盖

- `gdn-state-fp16` 与 `fast-prefill-kernel` 没有独立 A/B，是随官方配方捆绑采纳的。
- `ab1-explore` 那 13 组只有 1 个样本，定案靠 `ab2` 与 `dtab`。
- 冷启动探针（`ninfer_coldstart_20261127.py`）查的是 `/health` 200 是否等价于
  "模型真的加载完"，它的输出没进本数据集（是时序诊断不是性能测量）。
