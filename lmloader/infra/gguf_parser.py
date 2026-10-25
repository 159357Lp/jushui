"""GGUF file parser for extracting model metadata.

模块拆分后的分层（本模块是 façade，旧 import 路径全部保留）：
  * ``gguf/quant.py``     量化类型表 + Bonsai 三元类型的 import 期补注册
  * ``gguf/binary.py``    张量表行走（实测字节，不 mmap）
  * ``gguf/metadata.py``  ``GGUFMetadata`` 结构体
  * ``gguf/fields.py``    KV 字段读取
字段形状解算（``_read_expert_shape`` 等）留在本模块：测试 patch 的是
``gguf_parser._get_int``，被 patch 的名字必须和它的调用者同模块。
"""


import re
from pathlib import Path
from typing import Optional

import gguf

from lmloader.logger import logger

from lmloader.infra.gguf.binary import (  # noqa: F401
    _KV_FIXED_SIZE,
    _skip_gguf_value,
    _walk_tensor_sizes,
)
from lmloader.infra.gguf.fields import (  # noqa: F401
    _get_int,
    _get_string,
    _read_field_value,
)
from lmloader.infra.gguf.metadata import GGUFMetadata  # noqa: F401
from lmloader.infra.gguf.quant import (  # noqa: F401
    _BONSAI_QUANT_MAP,
    _BONSAI_QUANT_SIZES,
    _SPECIAL_TENSOR_TYPES,
    _TERNARY_TENSOR_TYPES,
    _file_type_to_quant,
    _format_parameters,
    _register_bonsai_types,
)


# Bump whenever parse_gguf gains a field an existing record cannot compute from
# what it already stores. scanner._fingerprint mixes this into its cache key, so
# a new field reaches already-registered models on the next scan instead of
# silently staying absent (the planner would then fall back forever).
PARSER_SCHEMA = 4

# Routed-expert tensor-name markers, and the shared-expert names that must not
# be mistaken for them. See _read_expert_shape.
_ROUTED_EXPERT_MARKERS = ("_exps", "expw")

_SHARED_EXPERT_MARKERS = ("shexp", "shared_exp")


def _read_int_alias(reader, architecture, *suffixes):
    """Read the first `{arch}.{suffix}` (or any `*.{suffix}`) int field that exists.

    Converters disagree twice over: on the arch prefix (a qwen3moe file may
    store its expert fields under a name that does not match
    general.architecture) and on the field name itself (qwen3moe ships
    `expert_used_count`, llama.cpp's own writer says `expert_used`, deepseek2
    says `n_routed_experts`). An exact-key miss is therefore not evidence that
    the model lacks the value, and neither is a suffix miss.
    """
    for suffix in suffixes:
        value = _get_int(reader, f"{architecture}.{suffix}") or 0
        if value:
            return value
        for key in reader.fields:
            if key.startswith("GGUF.") or not key.endswith(f".{suffix}"):
                continue
            value = _get_int(reader, key) or 0
            if value:
                return value
    return 0


def _read_expert_shape(reader: gguf.GGUFReader, architecture: str) -> dict:
    """Collect the routed-expert geometry the offload planner needs.

    Only *routed* experts count: they are the tensors `-ot`/`-ncmoe` can keep
    on CPU, while shared experts (`shexp`) fire on every token and must stay
    resident. Naming is converter-dependent (`_exps` for qwen3moe/deepseek2,
    `expw` for gpt-oss), so the census is by tensor name rather than one
    hardcoded pattern, and a layer count read from metadata wins over the
    number of layers that happened to carry expert tensors.
    """
    expert_count = _read_int_alias(reader, architecture,
                                   "expert_count", "n_routed_experts")
    expert_used = _read_int_alias(reader, architecture,
                                  "expert_used", "expert_used_count",
                                  "num_experts_per_tok", "experts_per_tok")

    expert_bytes = 0
    expert_layers = set()
    packed_experts = 0
    for tensor in reader.tensors:
        name = str(getattr(tensor, "name", ""))
        lowered = name.lower()
        if not any(marker in lowered for marker in _ROUTED_EXPERT_MARKERS):
            continue
        if any(marker in lowered for marker in _SHARED_EXPERT_MARKERS):
            continue
        try:
            expert_bytes += int(tensor.n_bytes)
        except (AttributeError, TypeError, ValueError):
            continue
        layer = re.search(r"(?:^|\.)blk\.(\d+)\.", name)
        if layer:
            expert_layers.add(int(layer.group(1)))
        # A 3-D `_exps` tensor is one whole layer's experts stored together
        # (llama.cpp's layout: expert count is the outermost axis). That is the
        # number the planner divides expert_bytes by, and converters that omit
        # the metadata field still cannot hide it here.
        shape = getattr(tensor, "shape", None)
        if shape is not None and len(shape) >= 3:
            packed_experts = max(packed_experts, int(shape[0]))

    if not expert_count:
        expert_count = packed_experts

    moe_layer_count = _read_int_alias(reader, architecture, "moe_layer_count")
    if not moe_layer_count:
        moe_layer_count = len(expert_layers)

    return {
        "expert_count": expert_count,
        "expert_used": expert_used,
        "moe_layer_count": moe_layer_count,
        "expert_bytes": expert_bytes,
    }


def _read_kv_shape(reader, architecture, embedding_length, head_count) -> dict:
    """Collect the per-token KV-cache geometry the memory budget needs.

    The budget used to assume 2*embedding_length elements per layer per token,
    i.e. one KV set as wide as the whole hidden vector on every layer. Real
    files are narrower on two axes at once: GQA stores `head_count_kv` far below
    `head_count`, and hybrid models (qwen35moe, qwen3next) keep a KV cache only
    on every `full_attention_interval`-th layer — the others are recurrent
    states that cost O(1) per slot, not O(ctx). On the user's 35B-A3B the old
    assumption was 16x too pessimistic: the planner reserved most of a 16GB card
    for a cache llama.cpp itself measured at 128 MiB, which is what starved the
    expert-offload decision it is supposed to feed.
    """
    kv_heads = _read_int_alias(reader, architecture, "attention.head_count_kv")
    k_len = _read_int_alias(reader, architecture, "attention.key_length")
    v_len = _read_int_alias(reader, architecture, "attention.value_length") or k_len
    interval = _read_int_alias(reader, architecture, "full_attention_interval")
    if not kv_heads:
        kv_heads = head_count
    if not (k_len or v_len):
        head_dim = embedding_length // head_count if head_count else 0
        k_len = v_len = head_dim
    return {
        "attention_head_count_kv": kv_heads,
        "attention_key_length": k_len,
        "attention_value_length": v_len,
        "full_attention_interval": interval,
    }


def _read_ssm_shape(reader, architecture) -> dict:
    """Collect the recurrent-state geometry a hybrid model's memory costs.

    A hybrid file (qwen35 / qwen3next / mamba) keeps no KV cache on most of its
    layers — those layers hold a fixed-size recurrent state per sequence slot
    instead. Nothing in the KV budget sees it: the cost does not scale with ctx,
    so a model can ask llama.cpp for a few hundred MiB of state that no existing
    term accounts for, and on the user's 27B NVFP4 flagship the speculative
    draft multiplier makes that 448.88 MiB (measured; see
    offload_planner.recurrent_state_mb for the arithmetic and the anchor).

    Only the llama.cpp-owned field names are accepted. A converter that stores
    the same shapes under other keys yields zeros, and the planner then declines
    to price the state rather than guess it from `embedding_length`.
    """
    return {
        "ssm_conv_kernel": _read_int_alias(reader, architecture,
                                           "ssm.conv_kernel", "mamba.conv_kernel"),
        "ssm_state_size": _read_int_alias(reader, architecture,
                                          "ssm.state_size", "mamba.state_size"),
        "ssm_group_count": _read_int_alias(reader, architecture,
                                           "ssm.group_count", "mamba.n_groups"),
        "ssm_inner_size": _read_int_alias(reader, architecture,
                                          "ssm.inner_size", "mamba.inner_size"),
    }


def _get_architecture(reader: gguf.GGUFReader) -> str:
    arch = _get_string(reader, "general.architecture")
    return arch if arch else "unknown"


def _get_quantization(reader: gguf.GGUFReader) -> str:
    file_type = _get_int(reader, "general.file_type")

    tensor_quant = _get_quantization_from_tensors(reader)  # FIXED: B4

    if file_type is not None:
        result = _file_type_to_quant(file_type)
        if tensor_quant and tensor_quant != result:
            # general.file_type is written by the converter and frequently
            # stale/approximate (Q4_K_M files are routinely tagged Q8_K, and
            # mixed-quant files only store their dominant type). The tensor
            # census is hard evidence of the actual stored layout, so it wins
            # for both special (NVFP4/MXFP4/ternary) and ordinary conflicts.
            logger.warning(f"general.file_type={result} conflicts with tensor type={tensor_quant}, using tensor type")
            return tensor_quant
        return result

    if tensor_quant:
        logger.info(f"general.file_type missing, using tensor type fallback: {tensor_quant}")
        return tensor_quant

    quant_ver = _get_int(reader, "general.quantization_version")
    if quant_ver is not None:
        return f"v{quant_ver}"

    return "unknown"


def _get_quantization_from_tensors(reader: gguf.GGUFReader) -> Optional[str]:
    """Scan tensors for the dominant special quantization type.

    Used as the authority for mixed-quant files (e.g. NVFP4-Q4_K_M) where
    ``general.file_type`` only stores an approximation like Q8_K, and as a
    fallback when that key is missing entirely. The most frequent special
    type wins (NVFP4 > MXFP4 > ternary), then plain Q8_K/Q4_K as a fallback.
    """
    counts: dict[str, int] = {}
    for tensor in reader.tensors:
        try:
            type_name = tensor.tensor_type if hasattr(tensor, 'tensor_type') else None
            # gguf's GGUFReader yields tensor_type as an int ID (GGML
            # quantization enum), not a string — normalize via the shared map.
            if isinstance(type_name, int):
                type_name = _file_type_to_quant(type_name)
            if type_name is None:
                type_val = int(tensor.type) if hasattr(tensor, 'type') else None
                if type_val is not None:
                    type_name = _file_type_to_quant(type_val)
            if type_name:
                counts[type_name] = counts.get(type_name, 0) + 1
        except Exception:
            continue
    if not counts:
        return None
    for special in ("NVFP4", "MXFP4", "PQ2_0_TERNARY", "TL1_TERNARY",
                    "TL2_TERNARY", "TQ1_0", "TQ2_0", "I2_S", "TL1", "TL2"):
        if counts.get(special):
            return special
    # No special type: use the most frequent tensor type as a hint.
    return max(counts, key=counts.get)


def _get_parameters(reader: gguf.GGUFReader, architecture: str = "") -> str:
    param_count = _get_int(reader, "general.parameter_count")
    if param_count:
        return _format_parameters(param_count)

    size_label = _get_string(reader, "general.size_label")
    if size_label:
        return size_label

    emb_key = f"{architecture}.embedding_length" if architecture else "llama.embedding_length"
    block_key = f"{architecture}.block_count" if architecture else "llama.block_count"
    embedding_length = _get_int(reader, emb_key) or 0
    block_count = _get_int(reader, block_key) or 0
    if embedding_length and block_count:
        estimated = embedding_length * block_count * 4
        return _format_parameters(estimated)

    return "unknown"


def parse_gguf(file_path: str, force: bool = False) -> Optional[GGUFMetadata]:
    path = Path(file_path)
    if not path.exists():
        logger.error(f"File not found: {file_path}")
        return None
    # Ollama stores blobs as extension-less files (sha256-<digest>); their
    # content is still GGUF. force=True parses by content/magic instead of
    # relying on the .gguf suffix (GGUFReader validates the magic itself).
    if not force and path.suffix.lower() != ".gguf":
        logger.error(f"Not a GGUF file: {file_path}")
        return None

    try:
        reader = gguf.GGUFReader(str(path))

        architecture = _get_architecture(reader)
        quantization = _get_quantization(reader)
        parameters = _get_parameters(reader, architecture)
        tensor_count = len(reader.tensors)
        kv_count = len(reader.fields)

        ctx_key = f"{architecture}.context_length"
        emb_key = f"{architecture}.embedding_length"
        ff_key = f"{architecture}.feed_forward_length"
        head_key = f"{architecture}.attention.head_count"
        block_key = f"{architecture}.block_count"

        context_length = _get_int(reader, ctx_key) or _get_int(reader, "llama.context_length") or 0
        embedding_length = _get_int(reader, emb_key) or _get_int(reader, "llama.embedding_length") or 0
        feed_forward_length = _get_int(reader, ff_key) or _get_int(reader, "llama.feed_forward_length") or 0
        attention_head_count = _get_int(reader, head_key) or _get_int(reader, "llama.attention.head_count") or 0
        block_count = _get_int(reader, block_key) or _get_int(reader, "llama.block_count") or 0

        # MTP (multi-token prediction) draft layers are embedded in the GGUF as
        # extra tensors. Naming varies by converter: "mtp.layers..." (DeepSeek /
        # official Qwen), "blk.N.nextn.*" (llama.cpp Qwen3-Next/3.5) or
        # "...draft...". Tensor-content detection is reliable; filename hints
        # remain only as a fallback in the engine router.
        mtp_markers = ("mtp", "nextn", "draft")
        supports_mtp = any(
            any(m in str(getattr(t, "name", "")).lower() for m in mtp_markers)
            for t in reader.tensors
        )

        raw_metadata = {}
        for field_name, field in reader.fields.items():
            if field_name.startswith("GGUF."):
                continue
            val = _read_field_value(field)
            if val is not None and isinstance(val, str) and len(val) < 1000:
                raw_metadata[field_name] = val

        # Vocab size feeds the offload planner's heavy-tail reserve (input
        # embedding + output table dwarf an average trunk layer on 150k+-vocab
        # models). It is an ARRAY field, so the element count is the value.
        vocab_size = 0
        tok_field = reader.fields.get("tokenizer.ggml.tokens")
        if tok_field is not None:
            try:
                n = len(tok_field.parts)
                if 0 < n < 10_000_000:
                    vocab_size = n
            except (TypeError, AttributeError):
                pass

        metadata = GGUFMetadata(
            architecture=architecture,
            quantization=quantization,
            parameters=parameters,
            tensor_count=tensor_count,
            kv_count=kv_count,
            context_length=context_length,
            embedding_length=embedding_length,
            feed_forward_length=feed_forward_length,
            attention_head_count=attention_head_count,
            block_count=block_count,
            supports_mtp=supports_mtp,
            raw_metadata=raw_metadata,
            decision_type=_get_string(reader, f"{architecture}.decision.type")
            or next((v for k, v in raw_metadata.items()
                     if k.endswith(".decision.type")), ""),
            vocab_size=vocab_size,
            **_read_expert_shape(reader, architecture),
            **_read_kv_shape(reader, architecture, embedding_length,
                             attention_head_count),
            **_read_ssm_shape(reader, architecture),
        )

        # 实测张量字节：分层解算器靠这两个数区分『块层』与『重尾』，比按
        # vocab×hidden×2 猜 f16 准得多（NVFP4/三元量化的表远小于 f16 猜测）。
        # 只有 blk 组数与层算术对得上才发布，对不上就留 0 让 planner 退回估算
        # ——宁可退回粗估，也不能把对不上号的字节当成每层均值拿去解 -ngl。
        # MTP 草稿的落法有两种：独立 blk.N 组（Qwen3.8-Coder 那种）或嵌在最后一
        # 组里（NVFP4-LOW 实测 blk.64.nextn.*，65 组而 block_count=65）。旧判据
        # 只认前者，把这只 flagship 的实测字节整个拦掉，planner 至今仍按 f16 猜
        # 重尾——两种都对上号才发布，组数照实发布给 planner 当层数。
        try:
            lb, tb, groups = _walk_tensor_sizes(path)
            allowed = {block_count} | ({block_count + 1} if supports_mtp else set())
            if groups and groups in allowed:
                metadata.layer_bytes, metadata.tail_bytes = lb, tb
                metadata.blk_groups = groups
            else:
                logger.warning(
                    f"Tensor walk skipped for {path.name}: {groups} blk groups "
                    f"not in {sorted(allowed)} (block_count={block_count}, "
                    f"mtp={int(supports_mtp)})")
        except Exception as e:
            logger.warning(f"Tensor size walk failed for {path.name}: {e}")

        logger.info(f"Parsed GGUF: {path.name} - {architecture} {quantization} {parameters}")
        return metadata

    except Exception as e:
        logger.error(f"Failed to parse GGUF {file_path}: {e}")
        return None
