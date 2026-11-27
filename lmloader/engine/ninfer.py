"""NInfer engine telemetry — flatten ``/v1/load`` + ``/stats`` for the GUI.

NInfer splits its runtime accounting across two endpoints:

``/v1/load``
    Request-level ledger: pool capacity, live occupancy, in-flight requests
    and the lifetime counters. Small, cheap, meant to be polled.
``/stats``
    Context-cache internals: block tree, host snapshots, backend KV moves and
    the pressure/degradation counters. Much bigger and mostly diagnostics.

The monitor page only asks "how full is the pool, who is running, how much
prompt did the cache save", so this module squeezes both bodies into one fixed
shape. Engine-side renames then cost one file instead of a GUI edit.

One field is deliberately dropped: ``throughput_tokens_per_second``. It is
computed against ``uptime_seconds`` (3500 tokens over 532 s reads 6.6 t/s on a
box that actually decodes at ~88 t/s), so labelling it "speed" anywhere in the
UI would contradict the per-request numbers in 速度档案. If a live rate is
wanted later it has to be a delta between two polls, not this average.
"""

from __future__ import annotations

import asyncio
from typing import Any

from lmloader.infra.http_pool import get_client

# The GUI polls this every 2s on the monitor page. A stalled engine must cost
# one short timeout, never the whole page: a 27B cold-start can hold the port
# without answering, and the resource cards above must keep updating.
TELEMETRY_TIMEOUT = 2.0


def _d(value: Any) -> dict:
    """Coerce a possibly-missing JSON object to a dict."""
    return value if isinstance(value, dict) else {}


def _i(value: Any) -> int:
    """Coerce to int, treating null/garbage as 0.

    Engine counters arrive as JSON numbers, but a partially-written or older
    build can omit a key entirely; ``None`` reaching a Qt label renders "None".
    """
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def flatten_stats(load: dict | None, stats: dict | None) -> dict:
    """Compose the GUI payload from the two raw endpoint bodies.

    Either side may be ``None`` when only one endpoint answered; fields that
    only exist in the missing body fall back to 0 rather than raising.
    """
    load = _d(load)
    stats = _d(stats)
    cap = _d(load.get("capacity")) or _d(stats.get("capacity"))
    occ = _d(load.get("occupancy")) or _d(stats.get("occupancy"))
    # ``peak_admitted`` only exists on /stats. Merging the two ``requests``
    # blocks wholesale would silently pin it to 0 whenever /v1/load answers —
    # and it always answers, so that field would never move.
    stats_req = _d(stats.get("requests"))
    req = _d(load.get("requests")) or stats_req
    counters = _d(load.get("counters")) or _d(stats.get("counters"))
    cache_ctx = _d(stats.get("context_cache"))
    hybrid = _d(cache_ctx.get("hybrid"))
    selections = _d(cache_ctx.get("selections"))
    pressure = _d(stats.get("pressure"))

    reused = _i(counters.get("reused_prompt_tokens")) or _i(
        selections.get("reused_prompt_tokens")
    )

    return {
        "model": load.get("model") or stats.get("model") or "",
        "uptime_seconds": float(load.get("uptime_seconds") or stats.get("uptime_seconds") or 0.0),
        "kv": {
            "used_tokens": _i(occ.get("device_main_kv_tokens")),
            "capacity_tokens": _i(cap.get("kv_capacity_tokens")),
            "used_pages": _i(occ.get("device_main_kv_pages")),
            "capacity_pages": _i(cap.get("kv_capacity_pages")),
            "page_tokens": _i(cap.get("kv_page_tokens")),
        },
        "slots": {
            "state_slots": _i(occ.get("device_state_slots")),
            "state_slots_total": _i(cap.get("device_state_slots")),
            "max_context": _i(cap.get("max_context")),
            "max_concurrency": _i(cap.get("max_concurrency")),
            "max_admitted": _i(cap.get("max_admitted_requests")),
            "max_pending": _i(cap.get("max_pending_requests")),
        },
        "requests": {
            "running": _i(req.get("running")),
            "waiting": _i(req.get("waiting")),
            "prefilling": _i(req.get("prefilling")),
            "decode_ready": _i(req.get("decode_ready")),
            "admitted": _i(req.get("admitted")),
            "peak_admitted": _i(stats_req.get("peak_admitted")) or _i(req.get("peak_admitted")),
            "queue_depth": _i(_d(stats.get("queue")).get("depth")),
        },
        "tokens": {
            "decode": _i(counters.get("committed_decode_tokens")) or _i(
                _d(stats.get("tokens")).get("committed_decode")
            ),
            "prefill": _i(counters.get("computed_prefill_tokens")) or _i(
                _d(stats.get("tokens")).get("computed_prefill")
            ),
            "reused": reused,
            "decode_rounds": _i(counters.get("decode_rounds")),
            "shared_prefill_requests": _i(counters.get("shared_prefill_requests")),
        },
        "cache": {
            "host_used_bytes": _i(hybrid.get("host_used_bytes")) or _i(occ.get("host_kv_bytes")),
            "host_capacity_bytes": _i(hybrid.get("host_capacity_bytes")),
            "device_blocks": _i(hybrid.get("device_blocks")),
            "evictable_blocks": _i(hybrid.get("evictable_blocks")),
            "evicted_blocks": _i(hybrid.get("evicted_blocks")),
            "host_writes": _i(hybrid.get("host_block_writes")),
            "host_restores": _i(hybrid.get("host_block_restores")),
            "snapshots": _i(hybrid.get("snapshots")),
            "snapshot_hits": _i(hybrid.get("snapshot_hits")),
            "reused_tokens": _i(hybrid.get("reused_tokens")),
        },
        # Only non-zero entries are interesting: the whole block exists to say
        # "the admission/search path had to degrade", and a page full of zeros
        # buries the one counter that moved.
        "pressure": {k: v for k, v in pressure.items() if v},
        "has_stats": bool(stats),
        "has_load": bool(load),
    }


async def fetch_telemetry(base_url: str, timeout: float = TELEMETRY_TIMEOUT) -> dict | None:
    """Read both telemetry endpoints; ``None`` when the engine won't answer.

    Never raises. This sits on the GUI's 2 s poll path, and turning "no numbers
    yet" into an exception would blank the whole monitor page instead of just
    the NInfer card.
    """
    client = get_client()

    async def one(path: str) -> dict | None:
        try:
            resp = await client.get(f"{base_url}{path}", timeout=timeout)
            if resp.status_code != 200:
                return None
            body = resp.json()
            # An empty object carries no field at all — treat it like a silent
            # endpoint rather than "answered with zeros", which would otherwise
            # paint a full stats card of 0/0 for an engine that never spoke.
            return body if isinstance(body, dict) and body else None
        except Exception:  # noqa: BLE001 — any failure means "no telemetry"
            return None

    load, stats = await asyncio.gather(one("/v1/load"), one("/stats"))
    if load is None and stats is None:
        return None
    return flatten_stats(load, stats)
