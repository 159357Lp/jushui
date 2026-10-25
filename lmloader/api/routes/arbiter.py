"""VRAM arbiter (ComfyUI ↔ LLM) introspection routes.

The arbiter itself runs as a background task started in ``api/app.py``; these
endpoints exist so a probe or the GUI can see *why* a model was unloaded,
instead of guessing from VRAM numbers.
"""

from fastapi import APIRouter

from lmloader.engine.vram_arbiter import arbiter

router = APIRouter()


@router.get("/vram-arbiter/status")
async def arbiter_status():
    return arbiter.status()


@router.post("/vram-arbiter/tick")
async def arbiter_tick():
    """Run one arbitration tick now — used by probes and the GUI's manual nudge."""
    return await arbiter.run_once()
