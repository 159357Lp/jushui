"""Unified model name resolution across downloader, Ollama API, and CLI.

Naming convention:
- Downloaded models are registered with their full spec: "repo/tag" (e.g., "Qwen/Qwen3-4B-GGUF:Q4_K_M")
- The filename is stored separately in the model record's path field
- Resolution follows three levels: exact match → strip tag → filename match
"""

from pathlib import Path
from typing import Optional

from lmloader.infra.database import db


def normalize_spec(spec: str) -> str:
    """Normalize a model spec for consistent lookup.

    Examples:
        "Qwen/Qwen3-4B-GGUF:Q4_K_M" → "Qwen/Qwen3-4B-GGUF:Q4_K_M"
        "Qwen/Qwen3-4B-GGUF" → "Qwen/Qwen3-4B-GGUF:latest"
        "model.gguf" → "model.gguf" (filename, no normalization)
    """
    if spec.endswith(".gguf"):
        return spec
    if ":" not in spec:
        return f"{spec}:latest"
    return spec


def spec_to_display_name(spec: str) -> str:
    """Convert a spec to a display-friendly name for Ollama-compatible APIs.

    "Qwen/Qwen3-4B-GGUF:Q4_K_M" → "Qwen/Qwen3-4B-GGUF:Q4_K_M"
    """
    return spec


async def resolve_model(spec: str):
    """Resolve a model spec to a ModelRecord using three-level lookup.

    1. Exact match: name == spec
    2. Strip tag: name == spec without :tag part
    3. Filename match: path ends with spec's filename component

    Returns ModelRecord or None.
    """
    normalized = normalize_spec(spec)

    model = await db.get_model_by_name(normalized)
    if model:
        return model

    if ":" in normalized:
        base_name = normalized.split(":")[0]
        model = await db.get_model_by_name(base_name)
        if model:
            return model

    if "/" in normalized:
        repo_last = normalized.split("/")[-1]  # "Qwen3-4B-GGUF:Q4_K_M" or "Qwen3-4B-GGUF"
        base, _, tag = repo_last.partition(":")
        all_models = await db.list_models()
        for m in all_models:
            fname = Path(m.path).name
            if fname == repo_last or fname == f"{base}.gguf" or (tag and fname == f"{base}-{tag}.gguf"):
                return m
            if fname.startswith(base) and fname.endswith(".gguf"):
                return m

    model = await db.get_model_by_name(spec)
    if model:
        return model

    # 4. Client habits: Ollama/OpenAI clients send "qwen3-8b" or
    #    "qwen3-8b:latest" for a file registered as "qwen3-8b.gguf", and casing
    #    is not guaranteed. Without this, a perfectly loaded server answers 404
    #    "model not found" and the caller reports "连不上".
    probe = spec.strip()
    if probe.lower().endswith(":latest"):
        probe = probe[:-len(":latest")]
    lowered = {probe.lower(), f"{probe}.gguf".lower()}

    all_models = await db.list_models()
    for m in all_models:
        if m.name.lower() in lowered or Path(m.path).name.lower() in lowered:
            return m

    # 5. Unique filename-prefix match on the stem ("Qwen3.8-9B-distill-heretic"
    #    → "...distill-heretic_nvfp4_q4_k_m.gguf"). Ambiguous prefixes are
    #    deliberately rejected: guessing between two models is worse than a 404.
    stem = Path(probe).stem.lower()
    if stem:
        matches = [m for m in all_models if Path(m.path).stem.lower().startswith(stem)]
        if len(matches) == 1:
            return matches[0]

    return None


def spec_to_repo_tag(spec: str) -> tuple[str, str]:
    """Parse a spec into (repo, tag) tuple.

    "Qwen/Qwen3-4B-GGUF:Q4_K_M" → ("Qwen/Qwen3-4B-GGUF", "Q4_K_M")
    "Qwen/Qwen3-4B-GGUF" → ("Qwen/Qwen3-4B-GGUF", "latest")
    """
    if ":" in spec:
        parts = spec.split(":", 1)
        return parts[0], parts[1]
    return spec, "latest"


def spec_to_registration_name(spec: str, filename: str) -> str:
    """Determine the registration name for a downloaded model.

    Uses the spec (repo:tag) as the canonical name, not the filename.
    """
    if spec.endswith(".gguf"):
        return spec
    return normalize_spec(spec)
