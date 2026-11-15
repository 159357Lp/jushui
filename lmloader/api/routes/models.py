"""Model management routes."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

from lmloader.infra.database import db
from lmloader.infra.scanner import scanner
from lmloader.infra.events import event_log
from lmloader.engine.lifecycle import lifecycle
from lmloader.engine.router import router as engine_router

router = APIRouter()


class LoadModelRequest(BaseModel):
    model_name: str
    keep_previous: bool = False


class SwitchModelRequest(BaseModel):
    model_name: str
    keep_previous: bool = False


class VisionRequest(BaseModel):
    model_name: str
    enabled: bool


class RegisterPathsRequest(BaseModel):
    paths: list[str]


class RunConfigBody(BaseModel):
    ctx_size: Optional[int] = None
    n_gpu_layers: Optional[int] = None
    threads: Optional[int] = None
    flash_attn: Optional[bool] = None
    cache_type_k: Optional[str] = None
    cache_type_v: Optional[str] = None
    parallel: Optional[int] = None
    batch_size: Optional[int] = None
    ubatch_size: Optional[int] = None
    mtp_enabled: Optional[bool] = None
    spec_draft_max: Optional[int] = None
    # 手填的 --n-cpu-moe：-1 跟着自动分层解算，N 直接把 N 层专家留在内存。
    # 共存让步要靠它才有可操作性——自动解只有"按预算退"一个方向。
    cpu_moe_layers: Optional[int] = None
    # --moe-cache-mib：把留在内存的 MoE 专家做一块 GPU 缓存。0 = 关闭（引擎默认）。
    # 引擎 b12405 起支持；实测 local_model（41 层全 MoE / 15.3GB 专家）上
    # 配合更大的 cpu_moe_layers 能把 decode 从 39 提到 136 t/s，是"把显存花在
    # 热点专家上"而不是"把层堆满 GPU"的那条路。上限交给 clamp 按 MoE 规模裁。
    moe_cache_mib: Optional[int] = None
    # --jinja：套 GGUF 内嵌聊天模板。路由/结构化小模型不开会退化成重复词。
    jinja: Optional[bool] = None
    repeat_penalty: Optional[float] = None
    dry_multiplier: Optional[float] = None
    # 常驻：这只模型是基础设施（路由/决策/任何每次都要用的），自动切换连坐与
    # 闲置看门狗都不卸它，共存账本里按不可让步的额度记账。显式卸载照常。
    resident: Optional[bool] = None


# Run-config clamping lives in the engine router so BOTH the save path (here)
# and the load path (router.build_launch_config) share one implementation and
# can never drift apart. Re-exported for backwards compatibility.
from lmloader.engine.router import (
    CACHE_TYPES,
    MAX_PARALLEL,
    MAX_SPEC_DRAFT,
    clamp_run_config,
    default_n_gpu_layers,
)
from lmloader.engine.offload_planner import ModelInfeasibleError


def _annotate_vision(d: dict, model) -> None:
    """Fill in the vision fields, from the right source for each engine.

    llama.cpp models get vision from a side-car ``mmproj*.gguf``. A Decision 3.0
    package has its vision tower inside its own weights and accepts media in the
    request body, so it has no mmproj and must be read off the checkpoint.
    """
    d["is_vision"] = engine_router.is_vision_encoder(model)
    decision = engine_router.is_d3_package(model)
    # A decision-type GGUF (``<arch>.decision.type``) is also not a chat model:
    # llama.cpp serves it on /v1/systemone only. Marked from the metadata the
    # parser already read, so nothing is guessed about its modalities.
    d["is_decision_model"] = engine_router.is_decision_model(model)
    if decision:
        d["modalities"] = engine_router.d3_modalities(model)
        d["has_vision"] = "image" in d["modalities"]
        return
    d["has_vision"] = not d["is_vision"] and engine_router.find_mmproj(model) is not None


def _defaults_for_engine_slot(model) -> dict:
    """Engine-slot defaults, used as the baseline when no run config is saved."""
    from lmloader.config import settings as cfg
    slot = "ternary" if engine_router.select_engine_slot(model) == "ternary" else "primary"
    d = getattr(cfg.engines, slot).defaults
    return {
        "ctx_size": d.ctx_size,
        "n_gpu_layers": d.n_gpu_layers,
        "threads": d.threads,
        "flash_attn": d.flash_attn,
        "cache_type_k": d.cache_type_k,
        "cache_type_v": d.cache_type_v,
        "parallel": d.parallel,
        "batch_size": d.batch_size,
        "ubatch_size": d.ubatch_size,
        "mtp_enabled": d.mtp_enabled,
        "spec_draft_max": d.spec_draft_max,
        "cpu_moe_layers": -1,
        "moe_cache_mib": 0,
        "jinja": False,
        "repeat_penalty": getattr(d, "repeat_penalty", 1.0),
        "dry_multiplier": getattr(d, "dry_multiplier", 0.0),
        "resident": False,
    }


@router.get("/models/{model_name}/config")
async def get_model_run_config(model_name: str):
    model = await db.get_model_by_name(model_name)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    saved = await db.get_run_config(model_name)
    defaults = _defaults_for_engine_slot(model)
    info = model.to_dict()
    # 存档里没填的键（NULL）必须显示成"实际会生效的那一份"：router 的 _pick 遇到
    # None 一律退回槽默认，而模型页的线程框在拿到 None 时退回 os.cpu_count()（逻辑核
    # 32）。两条默认不一致，于是"打开对话框看一眼再保存"就会把 8 写成 32——实测
    # 32/24 都比 8 慢。saved 标记仍按"有没有存档行"给，徽标语义不变。
    config = dict(defaults)
    if saved:
        config.update({k: v for k, v in saved.items() if v is not None})
    # n_gpu_layers 单独走 router 的那一条规则：没存过配置 = 没人选过，实际生效的
    # 是自动分层（-1），不是槽默认 999。这里若继续显示 999，对话框就会对着一只
    # 从没配置过的模型谎称"全量卸载"，而加载路径压根不会那么做。
    config["n_gpu_layers"] = default_n_gpu_layers(saved, defaults["n_gpu_layers"])
    return {"model_name": model_name, "saved": saved is not None,
            "config": config, "model": info}


@router.post("/models/{model_name}/config")
async def save_model_run_config(model_name: str, body: RunConfigBody):
    model = await db.get_model_by_name(model_name)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    saved = await db.get_run_config(model_name)
    defaults = _defaults_for_engine_slot(model)
    merged = dict(saved or defaults)
    for key in ("ctx_size", "n_gpu_layers", "threads", "flash_attn",
                "cache_type_k", "cache_type_v", "parallel",
                "batch_size", "ubatch_size", "mtp_enabled", "spec_draft_max",
                "cpu_moe_layers", "moe_cache_mib", "jinja", "repeat_penalty",
                "dry_multiplier", "resident"):
        val = getattr(body, key, None)
        if val is not None:
            merged[key] = val
    merged = clamp_run_config(model, merged)
    await db.save_run_config(model_name, merged)
    return {"model_name": model_name, "saved": True, "config": merged}


@router.delete("/models/{model_name}/config")
async def delete_model_run_config(model_name: str):
    # Without this check an unknown model name also answered 200
    # {"saved": false}, so the caller could not tell "removed" from
    # "there was nothing / no such model".
    model = await db.get_model_by_name(model_name)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    await db.delete_run_config(model_name)
    return {"model_name": model_name, "saved": False}


@router.get("/models")
async def list_models(status: Optional[str] = None):
    models = await db.list_models(status)
    saved_names = await db.list_run_config_names()
    resident_names = await db.list_run_config_resident_names()
    items = []
    for m in models:
        d = m.to_dict()
        _annotate_vision(d, m)
        d["has_run_config"] = m.name in saved_names
        d["resident"] = m.name in resident_names
        items.append(d)
    return {"models": items}


@router.get("/models/loaded")
async def get_loaded_models():
    loaded = await lifecycle.get_loaded_models()
    return {"loaded": loaded}


# These three must stay declared ABOVE GET /models/{model_id}: Starlette matches
# on the path regex first and validates afterwards, so a route declared later
# would answer 422 ("extra-roots" is not an int) instead of reaching this handler.
@router.post("/models/register-paths")
async def register_model_paths(request: RegisterPathsRequest):
    """Register models picked from any drive; directories are remembered as roots."""
    if not request.paths:
        raise HTTPException(status_code=400, detail="paths 不能为空")
    return await scanner.register_paths(request.paths)


@router.get("/models/extra-roots")
async def list_extra_model_roots():
    return {"roots": await db.list_extra_roots()}


@router.delete("/models/extra-roots")
async def remove_extra_model_root(path: str):
    removed = await scanner.remove_root(path)
    if removed is None:
        raise HTTPException(status_code=404, detail=f"这个目录不在已记住的模型路径里: {path}")
    return {"status": "removed", "path": removed}


@router.get("/models/run-stats")
async def list_run_stats(recent: int = 10):
    """每只模型一行：最高/中位/最低那三次运行的完整配置与速度，加最近 N 次。

    recent 只做上限保护（页面固定要 10 条，留人手动拉大时不许把整表拖回来）。
    当前正在跑的那次不在这里 —— 它还没生成完、没有可归档的配置，走 /models/loaded
    的 metrics 读，两边不重复计。
    """
    rows = await db.get_run_stats(recent=max(1, min(int(recent), 200)))
    return {"models": rows, "total": sum(r["count"] for r in rows)}


@router.get("/models/{model_id}")
async def get_model(model_id: int):
    model = await db.get_model(model_id)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")
    d = model.to_dict()
    _annotate_vision(d, model)
    return d


@router.post("/models/scan")
async def scan_models():
    result = await scanner.scan_and_register()
    return result


@router.post("/models/load")
async def load_model(request: LoadModelRequest):
    model = await db.get_model_by_name(request.model_name)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")

    if engine_router.is_vision_encoder(model):
        event_log.warning(
            "lifecycle",
            f"视觉模型 {model.name} 不能单独加载，请通过主模型的眼睛按钮挂载",
            model=model.name,
        )
        raise HTTPException(
            status_code=400,
            detail="Vision encoder (CLIP/mmproj) cannot be loaded standalone; it is mounted automatically when you load its paired text model",
        )

    try:
        success = await lifecycle.load_model(model, request.keep_previous)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ModelInfeasibleError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not success:
        raise HTTPException(status_code=500, detail="Failed to load model")

    return {"status": "loaded", "model": request.model_name}


@router.post("/models/unload")
async def unload_model(model_name: str):
    success = await lifecycle.unload_model(model_name)
    if not success:
        raise HTTPException(status_code=400, detail="Model not loaded or failed to unload")

    return {"status": "unloaded", "model": model_name}


@router.post("/models/switch")
async def switch_model(request: SwitchModelRequest):
    model = await db.get_model_by_name(request.model_name)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")

    if engine_router.is_vision_encoder(model):
        event_log.warning(
            "lifecycle",
            f"视觉模型 {model.name} 不能单独加载，请通过主模型的眼睛按钮挂载",
            model=model.name,
        )
        raise HTTPException(
            status_code=400,
            detail="Vision encoder (CLIP/mmproj) cannot be loaded standalone; it is mounted automatically when you load its paired text model",
        )

    try:
        success = await lifecycle.switch_model(model, request.keep_previous)
    except ModelInfeasibleError as e:
        raise HTTPException(status_code=400, detail=str(e))
    if not success:
        raise HTTPException(status_code=500, detail="Failed to switch model")

    return {"status": "switched", "model": request.model_name}


@router.post("/models/vision")
async def toggle_vision(request: VisionRequest):
    """Toggle the vision encoder on an already-loaded model (restarts it)."""
    try:
        success = await lifecycle.set_vision(request.model_name, request.enabled)
    except ModelInfeasibleError as e:
        # 开关眼睛会把模型重启一遍，重启同样要过自动分层：判"没有能跑的档位"时
        # 不能让它冒成一句没有 detail 的 500。
        raise HTTPException(status_code=400, detail=str(e))
    if not success:
        raise HTTPException(
            status_code=400,
            detail="Model not loaded, or vision toggle failed",
        )
    loaded = await lifecycle.get_loaded_models()
    return {"status": "ok", "model": request.model_name, "enabled": request.enabled, "loaded": loaded}


@router.delete("/models/{model_id}")
async def delete_model(model_id: int):
    model = await db.get_model(model_id)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")

    if model.status == "loaded":
        await lifecycle.unload_model(model.name)

    await db.delete_model(model_id)
    return {"status": "deleted"}
