"""模型几何：每 token 的 KV、循环状态、专家分层体量。纯函数，绝不探测硬件。

循环状态（RS）为什么必须单独计价，见 :func:`recurrent_state_mb` 里的实测锚点。
"""

from __future__ import annotations

from typing import Optional


def _cache_bytes(cache_type: str) -> float:
    # 与 router.CACHE_BYTES 同一张表；延迟导入避开模块环。
    from lmloader.engine.router import CACHE_BYTES
    return CACHE_BYTES.get(str(cache_type or "q4_0"), 0.6)


def kv_elements_per_token(meta: dict) -> Optional[float]:
    """KV cache elements per token per slot, or None when geometry is unknown.

    Callers multiply by the cache quant's bytes/element. The legacy estimate
    (2 × embedding_length × every layer) assumes MHA with a KV set as wide as
    the hidden vector: it over-counts GQA by head_count/head_count_kv and a
    hybrid model by full_attention_interval, which on a real 35B-A3B added up to
    16x — the planner then spent most of the card's budget on a cache llama.cpp
    measured at 128 MiB and refused to offload weights it could have kept.

    Only the trunk is counted; a missing field never invents a bound, and the
    draft layer plus the residual gap to llama.cpp's own printout stay inside
    vram_safety_fraction's cover.
    """
    heads = int(meta.get("attention_head_count_kv") or 0)
    k_len = int(meta.get("attention_key_length") or 0)
    v_len = int(meta.get("attention_value_length") or 0) or k_len
    layers = int(meta.get("block_count") or 0)
    if not (heads and k_len and v_len and layers):
        return None
    interval = int(meta.get("full_attention_interval") or 0)
    # llama.cpp marks layer i as full-attention when (i+1) % interval == 0.
    kv_layers = layers if interval <= 1 else max(layers // interval, 1)
    if meta.get("supports_mtp"):
        kv_layers += 1
    return float(kv_layers * heads * (k_len + v_len))


def recurrent_state_mb(meta: dict, draft_positions: int = 0,
                       parallel: int = 1) -> Optional[float]:
    """MiB of recurrent-state memory a hybrid model pins on the card.

    Returns 0.0 for a pure-attention model (no such buffer exists), None when the
    file is hybrid but its state geometry is unreadable — the caller must then
    leave the term unpriced rather than invent a bound — and the byte count
    otherwise. llama.cpp allocates it as f32, once per sequence slot, on every
    layer that is *not* one of the `full_attention_interval`-th KV layers.

    Anchored on the user's 27B NVFP4 flagship, whose engine printed the state
    sizes for four draft depths at ctx 16000 / parallel 1 (`-lv 4`, one line per
    buffer): 149.62 MiB with no draft, 299.25 at --spec-draft-n-max 1, 448.88 at
    2, 748.12 at 4. The formula reproduces all four exactly, including the
    R/S split the engine reports alongside (48 state layers x 30720 conv
    elements = 5.625 MiB and x 786432 ssm elements = 144.00 MiB).

    The (1 + draft_positions) multiplier is the measured part that matters most
    for planning: speculative decoding re-allocates the *whole stack's* state
    once per draft position, so a depth-2 MTP draft costs 299 MiB of VRAM that
    has nothing to do with ctx size. Parallel slots are multiplied the same way;
    only parallel=1 is anchored, and the direction of that guess is conservative.
    """
    trunk = int(meta.get("block_count") or 0)
    if meta.get("supports_mtp"):
        # block_count counts the draft group (n_layer_all); llama.cpp sizes the
        # recurrent memory over n_layer, which excludes it.
        trunk -= 1
    interval = int(meta.get("full_attention_interval") or 0)
    if trunk <= 0:
        return None
    if interval <= 1:
        return 0.0
    conv_kernel = int(meta.get("ssm_conv_kernel") or 0)
    state_size = int(meta.get("ssm_state_size") or 0)
    group_count = int(meta.get("ssm_group_count") or 0)
    inner_size = int(meta.get("ssm_inner_size") or 0)
    if not (conv_kernel and state_size and group_count and inner_size):
        return None
    state_layers = trunk - trunk // interval
    conv = max(conv_kernel - 1, 0) * (2 * group_count * state_size + inner_size)
    ssm = inner_size * state_size
    elements = state_layers * (conv + ssm)
    if elements <= 0:
        return None
    return elements * 4.0 / (1024 * 1024) * (1 + max(0, int(draft_positions))) * max(1, int(parallel))


def moe_dims(meta: dict, size_mb: float) -> Optional[dict]:
    """Expert tiering geometry, or None for a checkpoint without MoE weights.

    Public because the coexistence ledger needs the same dense/expert split to
    price a MoE model's floor; a second copy of this formula is exactly how the
    KV estimate once drifted 16.8x away from llama.cpp's own printout.
    """
    moe_layers = int(meta.get("moe_layer_count") or 0)
    expert_mb = float(meta.get("expert_bytes") or 0) / (1024 * 1024)
    if not moe_layers or expert_mb < 1 or expert_mb >= size_mb:
        return None
    return {
        "moe_layers": moe_layers,
        "per_layer_mb": expert_mb / moe_layers,
        "dense_mb": size_mb - expert_mb,
        "expert_mb": expert_mb,
        "expert_count": int(meta.get("expert_count") or 0),
        "expert_used": int(meta.get("expert_used") or 0),
    }


def _manual_cpu_moe(cfg: dict, moe: dict) -> Optional[int]:
    """run config 里手填的 --n-cpu-moe；缺省/负数表示跟自动解算走。

    共存让步需要这条路：自动解只会"按预算往下退"，人想主动让出更多显存
    （或反过来钉住某一档不让联合账本压）时，没有可写的地方。上限截到
    该模型的 MoE 层数，超过就等于全下 CPU，不制造假档。
    """
    raw = cfg.get("cpu_moe_layers", -1)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    if value < 0:
        return None
    return min(value, moe["moe_layers"])


def _moe_branch(meta: dict, size_mb: float, budget_mb: float,
                kv_full_mb: float):
    """Expert-weight tiering for MoE checkpoints, or None when not applicable.

    A llama.cpp MoE file packs every expert of a layer into one `_exps`
    tensor, so the smallest unit `-ncmoe` can move is a whole layer's experts —
    NInfer's per-expert residency has no GGUF equivalent. That granularity is
    worth having anyway: experts are ~95 % of the weights while a layer's
    attention is ~10 MB, so streaming experts from RAM keeps all attention (and
    all KV) resident instead of dropping whole layers like `-ngl` does.
    """
    moe = moe_dims(meta, size_mb)
    if not moe:
        return None
    per_layer = moe["per_layer_mb"]
    dense_mb = moe["dense_mb"]
    room = budget_mb - dense_mb - kv_full_mb
    if room < 0:
        # 连注意力+KV 都放不下，-ncmoe 救不了，交回按整层卸载的通用解。
        return None
    keep = min(max(int(room // per_layer), 0), moe["moe_layers"])
    return {
        "moe_layers": moe["moe_layers"],
        "per_layer_mb": per_layer,
        "dense_mb": dense_mb,
        "expert_mb": moe["expert_mb"],
        "cpu_moe_layers": moe["moe_layers"] - keep,
        "expert_count": moe["expert_count"],
        "expert_used": moe["expert_used"],
    }


def _meta_and_size(model) -> tuple[dict, float]:
    """Accept a ModelRecord or the GUI/API dict; return (metadata, size_mb)."""
    meta = getattr(model, "metadata", None)
    size = getattr(model, "size", None)
    if meta is None and isinstance(model, dict):
        meta = model.get("metadata") or {}
        size = model.get("size") or 0
    return (meta or {}), ((size or 0) / (1024 * 1024))
