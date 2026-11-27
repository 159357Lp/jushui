# LM Loader（掬水）

**桌面端本地 AI 模型加载器** — 平替 Ollama + LM Studio，多引擎自动路由（llama.cpp / vLLM / Decision 3.0 / NInfer / Strata）

> 版本：**v0.2.0**（单一版本源：`lmloader/__init__.py` 中的 `__version__`，GUI、API、包元数据均从此读取）

## 快速开始

### 1. 安装

```bash
git clone https://gitee.com/buyuhuayouluo/lmloader.git
cd lmloader
pip install -e .
```

要求 Python 3.10+；桌面 GUI 依赖 PySide6，随包一起安装。

### 2. 配置

```bash
cp config.yaml.example config.yaml
```

`config.yaml` 中引擎路径留空即可，首次启动后在**设置页**点「一键更新」自动下载引擎。
若要绑非回环地址（`0.0.0.0`），必须先设置 `server.api_token`——否则本机任何程序都能加载、删除模型或注册任意可执行文件为引擎。

### 3. 启动 GUI

```bash
lmloader-gui
```

Windows 也可双击仓库根目录的 `启动GUI.bat`。GUI 启动时会先探活本地后端，没有就自动拉起 `lmcli serve`。

### 4. 安装引擎

#### llama.cpp（primary / ternary）

打开 GUI → 设置 → 引擎区域 → 点「检查更新」→「一键更新」。
程序会自动检测 CUDA 运行时，缺失时一并下载 cudart 捆绑包。

#### NInfer（`.ninfer` 容器）

1. 安装 NInfer 服务端 `ninfer-serve.exe`，放到固定目录（例如 `engines/ninfer/`）。
2. 在 GUI「设置 → 可插拔引擎（其他格式）→ 添加自定义引擎」登记：名称 `ninfer`、类型 `ninfer`、二进制选择实际的 `ninfer-serve.exe`，保存后点「重新扫描」。
3. `config.yaml` 的 `engines.custom.ninfer` 可调 `spec`、`draft_tokens`、`kv_dtype` 等 NInfer 专属参数。

NInfer 不走 llama.cpp 的一键更新；`.ninfer` 模型仍需单独准备。

#### Strata

1. 安装 Strata Terminal 包，保留其中的 `python/python.exe` 与 `strata.py`。
2. 在 GUI「设置 → 可插拔引擎（其他格式）→ 添加自定义引擎」登记：名称例如 `strata-terminal`、类型 `strata`、二进制选择 Terminal 包里的 `python/python.exe`，保存后点「重新扫描」。
3. 在 `config.yaml` 增加架构钉选：
   ```yaml
   arch_engines:
     qwen4exp: strata-terminal
     qwen35moe: strata-terminal
   ```
4. 先在 Strata 里为模型运行一次 setup，生成指向该 GGUF 的 `strata-*.json`；掬水只负责用这份配置启动 `strata.py serve`。

Strata 只显式服务 `qwen4exp` / `qwen35moe`，未钉选的普通 GGUF 仍走 primary。

#### 其他引擎

vLLM、Decision 3.0、RWKV / ONNX / TensorRT 等按各自方式安装后，在「自定义引擎」或 `engine_scan_dirs` 中登记真实二进制路径。

#### 个人网盘备份

> **非官方稳定下载源，可能失效，仅供测试和临时下载。** 下载后解压到本地 `engines/` 目录，请勿直接从网盘运行。
>
> - 夸克网盘：https://pan.quark.cn/s/23992221056d?pwd=gruX
> - 提取码：`gruX`

> 引擎二进制和模型权重不随 Git 推送：`engines/`、`*.exe`、`*.dll`、`models/` 均在 `.gitignore` 中。仓库只保存引擎接入代码与文档。

### 5. 下载并加载模型

- GUI 下载中心搜索 HuggingFace GGUF 或 Ollama 模型，也可直接输入 `repo:tag`
- 模型管理页点「加载」即可开始对话；对话页下拉框选中未加载模型也会自动拉起

---

## 产品定位

LM Loader 是一个**独立的桌面模型管理工具**，不是任何外部服务的客户端或路由中转：

- **替代 Ollama**：模型下载、仓库管理、Ollama 兼容 API、守护进程常驻
- **替代 LM Studio**：图形化聊天工作台、模型下载中心、设置面板、资源监控、速度档案
- **集成多引擎**：内置 llama.cpp（含三进制）与 NInfer 容器引擎，可挂载 vLLM、Decision 3.0、Strata、RWKV 等引擎，在同一个工具内完成 模型下载 → 加载 → 对话 → 卸载 全流程，按模型格式自动路由
- **本地优先**：模型索引、会话、运行档案都在本机（SQLite + `config.yaml`），控制面默认只绑 `127.0.0.1`

## 核心特性

### 引擎与调度

- **多引擎注册表**：llama（标准/三进制 GGUF）+ NInfer（`.ninfer` 容器）+ Strata（`qwen4exp` / `qwen35moe` 架构钉选）+ vLLM（HF/safetensors）+ d3（Decision 3.0 包）+ d3-gguf（决策 GGUF）+ RWKV / ONNX / TensorRT（按格式发现或登记为自定义引擎）
- **NInfer 容器**：自动发现 `.ninfer` 模型并路由到 `ninfer-serve`；默认启用 MTP 投机解码与 `rk8v4` KV，监控页显示池占用/上下文缓存，聊天页读取 `/stats` 实时速度
- **Strata**：显式注册 Terminal 包的 `python/python.exe` 后，通过 `arch_engines` 将 `qwen4exp` / `qwen35moe` 钉到 Strata；使用 Strata setup 生成的 `strata-*.json` 启动，不认领普通 GGUF
- **双槽位**：primary / ternary，主槽缺失时自动回落到 ternary
- **自动路由**：按模型格式/量化类型/决策元数据选择引擎，路由结果在 GUI 与 CLI 中明确展示
- **自动分层**：按空闲显存、GGUF 实测张量与 KV 几何解算 `-ngl`；MoE 模型用 `--n-cpu-moe` 搬专家，而不是把整层搬下卡
- **多模型共存**：显存与内存联合账本，超预算时按分页上限联合求解；刚性模型不让步，无法满足时明确报出，而不是假装有余量
- **决策模型钉选**：决策模型强制 pin，批量切换与空闲看门狗都不会卸载它，只能显式卸载
- **JIT 加载与 keep-alive**：首次请求自动装载；支持 `30m`、`2h`、负数钉住等 keep-alive 语义
- **VRAM 仲裁器**：检测到 ComfyUI 绘图任务时让出显存，任务空闲后恢复
- **进程管理**：端口自动分配、孤儿进程回收、Job Object 兜底（进程死则显存必然释放）

### 模型管理

- **本地扫描**：自动发现目录中的 GGUF 与 `.ninfer` 模型，mtime+size 指纹缓存避免重复解析
- **外部根目录**：可把别的盘/目录登记成模型根目录，重扫仍记得
- **每模型运行配置**：上下文、GPU 层数（含自动分层）、线程、batch/ubatch、并行槽、Flash Attention、KV 类型、MTP 深度、`--n-cpu-moe`
- **视觉开关**：带 mmproj 的模型可热切换是否挂载视觉编码器
- **远程下载**：HuggingFace（支持镜像、断点续传）与 Ollama 模型库
- **一键操作**：加载/卸载/切换，实时显示引擎、端口、PID

### 聊天工作台

- **会话管理**：新建/切换/删除、整段导出 Markdown/TXT
- **流式输出**：停止后保留已生成内容；Markdown 子集渲染
- **思考过程**：推理内容折叠卡，可按请求开关
- **附件**：图片按 OpenAI 多模态发送；文本文件去重、截断提示
- **系统提示词**：会话级/全局双作用域，独立编辑面板
- **复读守卫**：流式 token 级检测退化复读并提示
- **实测脚注**：每条回复附带耗时、提示/生成 token、t/s、上下文占用
- **对话内模型切换**：输入框上方下拉框列出全部模型（已加载在前、带端口），选中未加载模型自动后台拉起

### 监控与档案

- **资源监控**：CPU / 内存 / 交换区 / GPU / 显存 / 磁盘六卡；显存与内存按 权重 / KV / 循环状态 / 计算缓冲 / 其他进程 / 引擎开销 / 系统其他 七类分账
- **NInfer 遥测**：池占用、KV 页数、上下文缓存、请求队列与压力计数；只展示非零压力项，不把 uptime 平均吞吐误当当前速度
- **本地服务页**：服务三态、端点清单、每模型实时 t/s 与 MTP 命中率、终端日志流
- **速度档案**：每模型高/中/低三档实测配置与最近 10 次明细；记录加载前后的机器空闲，decode 塌陷单独标记

### 外观

- **深色 / 浅色 / 自定义**：任选一张图片提取整套调色板（47 个令牌），自动做 WCAG 对比度回校
- **壁纸**：源图铺满整窗，底图浓度与面板不透明度两个滑块独立调节
- **热切换**：换肤即时生效，弹窗与菜单的 QPalette 同步更新
- **中英双语**：zh/en 两套完整文案

### API 兼容

- **OpenAI 兼容**：`/v1/models`、`/v1/chat/completions`、`/v1/completions`、`/v1/embeddings`、`/v1/responses`
- **Ollama 兼容**：`/api/tags`、`/api/ps`、`/api/chat`、`/api/generate`、`/api/pull`、`/api/delete`、`/api/show`
- **决策契约**：`/v1/systemone`（仅 d3 引擎）
- **流式支持**：所有聊天接口支持 SSE 流式输出

### 安全

- **Bearer token**：设置后所有控制面请求要求鉴权，`/health` 保持公开
- **安全响应头**：每个响应统一附加
- **自定义引擎路径夹紧**：二进制必须落在允许目录内，杜绝「加载任意可执行文件」
- **配置变更审批**：高危写操作进入 ConfigGuardian 队列，由 GUI 人工放行
- **日志隔离**：测试与探针通过 `LMLOADER_LOG_DIR` 落到独立目录，不污染用户日志

## 安装

```bash
cd lmloader
pip install -e .
```

## 配置

编辑 `config.yaml`（完整可选项见 `config.yaml.example`）：

```yaml
# 模型扫描目录
model_dirs:
  - ./models

# 引擎注册表（留空则使用内置引擎，或在 GUI 设置页一键更新）
engines:
  primary:
    binary_path: ""
    defaults:
      n_gpu_layers: 999
      ctx_size: 65536
      cache_type_k: q4_0
      cache_type_v: q4_0
      flash_attn: true
      threads: 8
  ternary:
    binary_path: ""
    defaults:
      n_gpu_layers: 999
      ctx_size: 32768

  # NInfer 容器引擎：名字与上面 custom_engines[].name 一致
  custom:
    ninfer:
      defaults:
        ctx_size: 32768      # 作为 NInfer 的 --max-context
      ninfer:
        spec: mtp
        draft_tokens: 3
        kv_dtype: rk8v4
        cuda_graph_allowance_mib: 256

# 自定义引擎登记（NInfer 需要可执行文件的实际路径）
custom_engines:
  - name: ninfer
    kind: ninfer
    binary_path: "D:/path/to/ninfer-serve.exe"

# CUDA 路径 (可选，留空自动检测)
cuda_path: ""

# 端口范围
port_range:
  start: 8100
  end: 8200

# 路由 / 卸载策略
router:
  idle_unload_minutes: 30
  max_concurrent_models: 1
  auto_unload_on_switch: true

# 下载配置
download:
  hf_mirror: https://hf-mirror.com
  chunk_size: 10485760  # 10MB
  max_retries: 3

# 服务配置
server:
  host: 127.0.0.1
  port: 8900
  # 非回环地址必设；留空只适合本机使用
  api_token: ""

# 自定义引擎允许的额外目录
engine_scan_dirs: []

# 数据库
database:
  path: ./lmloader.db

# 日志
logging:
  level: INFO
  file: ./lmloader.log
```

主题、语言、壁纸等界面状态由设置页写入 `ui:` 段，不需要手工编辑。

## 使用

### 启动守护服务

```bash
lmcli serve
```

服务常驻后台，默认监听 `http://localhost:8900`：
- `/docs` 是 API 文档
- `/` 是精简的静态管理页（列出/加载/卸载模型），**不是完整 Web 界面**
- 完整功能在桌面 GUI（`lmloader-gui`）中

### 命令行

```bash
# 扫描本地模型
lmcli scan

# 下载模型 (从 HuggingFace)
lmcli pull Qwen/Qwen3-4B-GGUF:Q4_K_M

# 列出模型库 / 已加载模型
lmcli list
lmcli ps

# 加载模型 (服务未运行时自动拉起)
lmcli load Qwen/Qwen3-4B-GGUF:Q4_K_M
lmcli run Qwen/Qwen3-4B-GGUF:Q4_K_M

# 切换 / 卸载模型
lmcli switch another-model:tag
lmcli unload model-name

# 查看状态与引擎信息
lmcli status
lmcli engine-info

# 停止守护服务
lmcli stop
```

### API 调用

**OpenAI 兼容：**

```bash
curl http://localhost:8900/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-4B-GGUF:Q4_K_M",
    "messages": [{"role": "user", "content": "你好"}],
    "stream": true
  }'
```

**Ollama 兼容：**

```bash
curl http://localhost:8900/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-4B-GGUF:Q4_K_M",
    "messages": [{"role": "user", "content": "你好"}],
    "stream": true
  }'
```

设置了 `server.api_token` 后，控制面请求需附带 `Authorization: Bearer <token>`。

## 架构

```
┌──────────────────────────────────────────────────────────┐
│ 客户端                                                    │
│  桌面 GUI (PySide6) · CLI (lmcli) · 精简 Web 页 (/)        │
├──────────────────────────────────────────────────────────┤
│ API 层 (双轨兼容)                                         │
│  OpenAI /v1/* · Ollama /api/* · 决策 /v1/systemone · 管理  │
├──────────────────────────────────────────────────────────┤
│ 应用服务层                                                │
│  模型注册表 (SQLite) · 会话 · 速度档案 · 配置审批 · 配置中心 │
├──────────────────────────────────────────────────────────┤
│ 引擎层 (多引擎注册表 + 自动路由 + 显存调度)                │
│ llama·ternary·NInfer·Strata·vLLM·d3·d3-gguf·RWKV/ONNX/TRT│
│  自动分层 · 共存账本 · 决策钉选 · VRAM 仲裁 · 进程管理      │
├──────────────────────────────────────────────────────────┤
│ 基础设施层                                                │
│  GGUF 解析 · 下载器 (HF/Ollama/镜像/断点续传) · 硬件探测    │
│  · 日志 · SQLite · 安全 (token/响应头/路径夹紧)            │
└──────────────────────────────────────────────────────────┘
```

## 引擎路由规则

| 模型类型 / 量化 | 引擎 |
|---------|------|
| Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ2_XXS, IQ3_XXS 等标准 GGUF | primary |
| PQ2_0_TERNARY, TL1_TERNARY, TL2_TERNARY, TQ1_0, TQ2_0, I2_S, TL1, TL2 | ternary |
| `.ninfer` 容器（如 Ternary-Bonsai PTQ1_0） | NInfer（需发现或登记 `ninfer-serve`） |
| `qwen4exp` / `qwen35moe` 且已在 `arch_engines` 钉选 | Strata（显式注册 Terminal 包，运行 `strata.py serve --config`） |
| GGUF 声明决策类型（`<arch>.decision.type`，如 `vllm-d3`） | d3-gguf（自定义引擎 d3-master） |
| Decision 3.0 safetensors 包目录（`MODEL_MANIFEST.json` + `d3_server.py`，System One 决策模型） | d3（venv 内 python.exe） |
| HuggingFace 目录（`config.json` + `*.safetensors`） | vLLM |
| `.bin` / `.onnx` / `.engine`（需先登记对应引擎） | RWKV / ONNX / TensorRT |

primary 与 ternary 是**槽位**，不是引擎种类；槽位缺失时自动回落到另一个。路由结果在前端和 CLI 中明确展示，用户随时知道模型跑在哪个引擎上。

## 开发

```bash
# 安装依赖
pip install -e ".[dev]"

# 运行测试（2026-11-27 NInfer / 聊天 / 路由相关子集：170 passed）
pytest -q

# 格式化代码
black lmloader/
```

完整功能盘点（146 条，逐文件取证）见 [`功能清单.md`](功能清单.md)。

## 测试验证

| 测试项 | 结果 |
|--------|------|
| GUI 启动（PySide6 + 自动拉起 API 服务） | 通过 |
| 双引擎槽检测（primary + ternary，CUDA 可用） | 通过 |
| 模型扫描（GGUF + mmproj） | 通过 |
| 模型加载 / 卸载（端口自动分配） | 通过 |
| 对话推理（OpenAI 兼容 API） | 通过 |
| 对话内模型切换（未加载模型自动拉起） | 通过 |
| 主题取色 / 热切换 / 壁纸（`test_theme_extract`、`test_chat_retheme`、`test_wallpaper`） | 通过 |
| 自动分层 / 多模型共存（`test_offload_planner`、`test_coexistence_planner`） | 通过 |
| 决策模型钉选（`test_pinned_decision_model`） | 通过 |
| 速度档案（`test_run_stats`） | 通过 |
| ConfigGuardian 配置审批（`test_download_config_guardian`） | 通过 |
| Bearer token / 安全响应头 / 引擎路径夹紧（`test_api_security`） | 通过 |
| 引擎一键更新 / 回退 / CUDA 运行时捆绑 | 通过 |
| NInfer / 聊天 / 路由相关子集 | 170 passed（2026-11-27） |

## 更新日志

**未发布（v0.2.0 之后）**

- **主题系统**：深/浅内置 + 自定义图片取色（47 个调色板令牌、WCAG 对比度回校）；壁纸铺满整窗，底图浓度与面板不透明度独立调节；热切换同步 QPalette
- **显存与调度**：自动分层解算 `-ngl`、多模型共存联合账本、MoE 三级存储分层（`--n-cpu-moe`）、`--cache-ram` 上限、按 GGUF 实测张量计价、显存/内存七类分账
- **决策模型**：钉选后切换与空闲看门狗都不卸载；新增 `/v1/systemone` 契约；`/v1/models` 与本地服务页标出决策模型
- **速度档案页**：每模型高/中/低三档与最近 10 次实测，记录加载前后机器空闲，塌陷行单独标记
- **模型库**：可登记外部根目录；运行配置回显改为真正会生效的那一份
- **设置页**：按引擎/版本/服务/外观/路径/下载重排；自定义引擎可换二进制并回退；新增下载代理与 Ollama 目录设置
- **安全**：Bearer token 控制面、安全响应头、自定义引擎二进制路径夹紧、配置变更审批（ConfigGuardian）、测试日志隔离
- **NInfer 引擎**：新增 `.ninfer` 容器扫描/格式识别/路由；MTP 投机解码 + `rk8v4` KV；监控页池与上下文缓存遥测；聊天实时速度与上下文分母修复。2026-11-27 本机 Bonsai 2.5 数据集：产品路径 decode 中位 86.9 → 209.0 t/s（2.41×，仅对特定模型/短提示负载成立，详见 [`性能数据集`](_pydiag/README_dataset_20261127.md)）
- **Strata 接入**：显式注册 Terminal 包后按架构钉选 `qwen4exp` / `qwen35moe`，使用 Strata 自己生成的 `strata-*.json` 启动；不认领普通 GGUF
- **修复**：更换主题后保存设置会卡住约 10 秒——下载配置在 UI 线程同步等待配置审批；现改为 worker 线程保存（超时覆盖审批窗口），服务端无实际变更时不再发起审批
- **测试**：NInfer / 聊天 / 路由相关子集 170 项通过（2026-11-27）；本次文档更新未重跑全量套件

**v0.2.0**
- 引擎从「双引擎」扩展为**多引擎自动路由**：新增 vLLM（HF/safetensors 目录）、d3（Decision 3.0 包，走 `/v1/systemone`）、d3-gguf（llama.cpp 决策 GGUF，自定义引擎），按模型格式/量化/决策类型自动选择
- 聊天输入框上方新增模型下拉切换器：列出全部模型，选中未加载模型自动后台拉起，无需切换页面
- GUI 冷启动优化：`infra` 包改为惰性导入，窗口 import 耗时 545ms → 297ms
- 空闲 CPU 占用修复：httpx 连接池复用，空闲时 CPU 35% → 0.4%
- 连接状态徽章自愈：2s 看门狗，后端掉线自动重连
- 版本号统一为单一来源（`lmloader/__init__.py`），GUI、API title、包元数据均从此读取

## License

MIT
