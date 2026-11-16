"""Database module for model registry."""

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import aiosqlite

from lmloader.config import settings
from lmloader.logger import logger


class ModelRecord:
    def __init__(
        self,
        id: int,
        name: str,
        path: str,
        size: int,
        architecture: str,
        quantization: str,
        parameters: str,
        metadata: dict,
        backend: Optional[str] = None,
        status: str = "unloaded",
        created_at: str = "",
        updated_at: str = "",
    ):
        self.id = id
        self.name = name
        self.path = path
        self.size = size
        self.architecture = architecture
        self.quantization = quantization
        self.parameters = parameters
        self.metadata = metadata
        self.backend = backend
        self.status = status
        self.created_at = created_at or datetime.now().isoformat()
        self.updated_at = updated_at or datetime.now().isoformat()

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "path": self.path,
            "size": self.size,
            "architecture": self.architecture,
            "quantization": self.quantization,
            "parameters": self.parameters,
            "metadata": self.metadata,
            "backend": self.backend,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


def _stat_view(row):
    """把一行运行记录转成页面直接渲染的形状：三个 JSON 字段解开。

    JSON 解不开时不返回空 dict——那会让一条坏记录看起来像"这次没配任何参数"。
    改成带 _parse_error 的标记，页面会把它显示成一整条原文。
    """
    if not row:
        return None

    def _load(key):
        raw = row.get(key)
        if raw in (None, ""):
            return None
        try:
            return json.loads(raw)
        except (TypeError, ValueError):
            return {"_parse_error": str(raw)}

    return {
        "ts": row.get("ts"),
        "source": row.get("source"),
        "slot": row.get("slot"),
        "decode_tps": row.get("decode_tps"),
        "prefill_tps": row.get("prefill_tps"),
        "prompt_tokens": row.get("prompt_tokens"),
        "cached_tokens": row.get("cached_tokens"),
        "gen_tokens": row.get("gen_tokens"),
        "engine_kind": row.get("engine_kind"),
        "build": row.get("build"),
        "args": _load("args_json"),
        "cfg": _load("cfg_json"),
        "env": _load("env_json"),
    }


class Database:
    def __init__(self):
        self.db_path = Path(settings.database.path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    async def init(self):
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("""
                CREATE TABLE IF NOT EXISTS models (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    path TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    architecture TEXT NOT NULL,
                    quantization TEXT NOT NULL,
                    parameters TEXT NOT NULL,
                    metadata TEXT NOT NULL,
                    backend TEXT,
                    status TEXT NOT NULL DEFAULT 'unloaded',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)
            await db.execute("""
                CREATE TABLE IF NOT EXISTS model_run_configs (
                    model_name TEXT PRIMARY KEY,
                    ctx_size INTEGER,
                    n_gpu_layers INTEGER,
                    threads INTEGER,
                    flash_attn INTEGER NOT NULL DEFAULT 1,
                    cache_type_k TEXT NOT NULL DEFAULT 'q4_0',
                    cache_type_v TEXT NOT NULL DEFAULT 'q4_0',
                    parallel INTEGER NOT NULL DEFAULT 1,
                    batch_size INTEGER NOT NULL DEFAULT 2048,
                    -- -1 = 按模型结构自适应（dense 512 / MoE 1024），见
                    -- engine/planner/ubatch.py。512 是"当时没人调过"的旧默认，
                    -- 它对 dense 恰好是最优，但对 MoE 明显偏小。
                    ubatch_size INTEGER NOT NULL DEFAULT -1,
                    mtp_enabled INTEGER NOT NULL DEFAULT 1,
                    spec_draft_max INTEGER NOT NULL DEFAULT 1,
                    cpu_moe_layers INTEGER NOT NULL DEFAULT -1,
                    moe_cache_mib INTEGER NOT NULL DEFAULT 0,
                    jinja INTEGER NOT NULL DEFAULT 0,
                    repeat_penalty REAL,
                    dry_multiplier REAL,
                    resident INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                )
            """)
            await db.execute("""
                CREATE TABLE IF NOT EXISTS model_extra_roots (
                    path TEXT PRIMARY KEY,
                    added_at TEXT NOT NULL
                )
            """)
            # 每次生成的"速度 + 当时怎么跑的"配成一行。args/cfg/env 三列存 JSON 原文，
            # 这样任何我没列进映射表的参数也留在 args 里，不会因为解析漏项而凭空消失。
            await db.execute("""
                CREATE TABLE IF NOT EXISTS model_run_stats (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'live',
                    slot INTEGER,
                    decode_tps REAL,
                    prefill_tps REAL,
                    prompt_tokens INTEGER,
                    cached_tokens INTEGER,
                    gen_tokens INTEGER,
                    engine_kind TEXT,
                    build TEXT,
                    args_json TEXT,
                    cfg_json TEXT,
                    env_json TEXT
                )
            """)
            await db.execute("""
                CREATE INDEX IF NOT EXISTS idx_run_stats_model_ts
                ON model_run_stats (model_name, ts)
            """)
            # Lightweight migration for databases created before new columns.
            cursor = await db.execute("PRAGMA table_info(model_run_configs)")
            existing_cols = {row[1] for row in await cursor.fetchall()}
            migrations = {
                "batch_size": "INTEGER NOT NULL DEFAULT 2048",
                "ubatch_size": "INTEGER NOT NULL DEFAULT -1",
                "mtp_enabled": "INTEGER NOT NULL DEFAULT 1",
                "spec_draft_max": "INTEGER NOT NULL DEFAULT 1",
                # -1 = 自动分层解出来的档；N >= 0 = 手填的 --n-cpu-moe。
                "cpu_moe_layers": "INTEGER NOT NULL DEFAULT -1",
                # 0 = 不做 MoE 专家 GPU 缓存（引擎默认）；N = 缓存 N MiB。
                "moe_cache_mib": "INTEGER NOT NULL DEFAULT 0",
                "jinja": "INTEGER NOT NULL DEFAULT 0",
                "repeat_penalty": "REAL",
                "dry_multiplier": "REAL",
                # 1 = 这只模型是常驻基础设施：自动切换连坐与闲置看门狗都不卸它，
                # 共存账本里它也按不可让步的额度记账（与决策模型同一条路）。
                "resident": "INTEGER NOT NULL DEFAULT 0",
            }
            for col, decl in migrations.items():
                if col not in existing_cols:
                    await db.execute(
                        f"ALTER TABLE model_run_configs ADD COLUMN {col} {decl}"
                    )
            await db.commit()
            logger.info(f"Database initialized at {self.db_path}")

    async def add_model(self, model: ModelRecord) -> ModelRecord:
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                INSERT OR REPLACE INTO models
                (name, path, size, architecture, quantization, parameters, metadata, backend, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model.name,
                    model.path,
                    model.size,
                    model.architecture,
                    model.quantization,
                    model.parameters,
                    json.dumps(model.metadata),
                    model.backend,
                    model.status,
                    model.created_at,
                    model.updated_at,
                ),
            )
            await db.commit()
            model.id = cursor.lastrowid
            return model

    async def get_model(self, model_id: int) -> Optional[ModelRecord]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM models WHERE id = ?", (model_id,)
            )
            row = await cursor.fetchone()
            if row:
                return self._row_to_model(row)
            return None

    async def get_model_by_name(self, name: str) -> Optional[ModelRecord]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM models WHERE name = ?", (name,)
            )
            row = await cursor.fetchone()
            if row:
                return self._row_to_model(row)
            return None

    async def list_models(self, status: Optional[str] = None) -> list[ModelRecord]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            if status:
                cursor = await db.execute(
                    "SELECT * FROM models WHERE status = ? ORDER BY name", (status,)
                )
            else:
                cursor = await db.execute("SELECT * FROM models ORDER BY name")
            rows = await cursor.fetchall()
            return [self._row_to_model(row) for row in rows]

    async def update_model_status(
        self, model_id: int, status: str, backend: Optional[str] = None
    ):
        # NOTE: `backend` records the model's ORIGIN/format (primary/ternary/
        # ollama/...) and is set once at scan time. The engine slot used for a
        # running model is runtime state held by the lifecycle manager — it must
        # never be written back here, or an ollama blob model gets relabelled
        # 'primary' after its first load and can no longer be routed afterwards.
        async with aiosqlite.connect(self.db_path) as db:
            now = datetime.now().isoformat()
            await db.execute(
                "UPDATE models SET status = ?, updated_at = ? WHERE id = ?",
                (status, now, model_id),
            )
            await db.commit()

    async def update_model_info(
        self,
        model_id: int,
        size: int,
        architecture: str,
        quantization: str,
        parameters: str,
        metadata: dict,
    ):
        """Refresh parsed model info on rescan.

        Only size/architecture/quantization/parameters/metadata are refreshed;
        name, path, backend (origin) and runtime status are preserved.
        """
        async with aiosqlite.connect(self.db_path) as db:
            now = datetime.now().isoformat()
            await db.execute(
                """
                UPDATE models SET size = ?, architecture = ?, quantization = ?,
                    parameters = ?, metadata = ?, updated_at = ? WHERE id = ?
                """,
                (size, architecture, quantization, parameters,
                 json.dumps(metadata), now, model_id),
            )
            await db.commit()

    async def update_model_path(self, model_id: int, path: str):
        """Re-point a record at a file that moved.

        Only the explicit user-pick path calls this: a same-name file found at a
        new location is ambiguous, so the caller must first confirm the recorded
        path no longer exists on disk.
        """
        async with aiosqlite.connect(self.db_path) as db:
            now = datetime.now().isoformat()
            await db.execute(
                "UPDATE models SET path = ?, updated_at = ? WHERE id = ?",
                (path, now, model_id),
            )
            await db.commit()

    async def delete_model(self, model_id: int):
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute("DELETE FROM models WHERE id = ?", (model_id,))
            await db.commit()

    # ---- per-model run config (LM Studio style) ----

    async def get_run_config(self, model_name: str) -> Optional[dict]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT * FROM model_run_configs WHERE model_name = ?", (model_name,)
            )
            row = await cursor.fetchone()
            if not row:
                return None
            return {
                "ctx_size": row["ctx_size"],
                "n_gpu_layers": row["n_gpu_layers"],
                "threads": row["threads"],
                "flash_attn": bool(row["flash_attn"]),
                "cache_type_k": row["cache_type_k"],
                "cache_type_v": row["cache_type_v"],
                "parallel": row["parallel"],
                "batch_size": row["batch_size"],
                "ubatch_size": row["ubatch_size"],
                "mtp_enabled": bool(row["mtp_enabled"]),
                "spec_draft_max": row["spec_draft_max"],
                "cpu_moe_layers": row["cpu_moe_layers"],
                "moe_cache_mib": row["moe_cache_mib"],
                "jinja": bool(row["jinja"]),
                "repeat_penalty": row["repeat_penalty"],
                "dry_multiplier": row["dry_multiplier"],
                "resident": bool(row["resident"]),
            }

    async def save_run_config(self, model_name: str, cfg: dict) -> dict:
        async with aiosqlite.connect(self.db_path) as db:
            now = datetime.now().isoformat()
            await db.execute(
                """
                INSERT OR REPLACE INTO model_run_configs
                (model_name, ctx_size, n_gpu_layers, threads, flash_attn,
                 cache_type_k, cache_type_v, parallel,
                 batch_size, ubatch_size, mtp_enabled, spec_draft_max,
                 cpu_moe_layers, moe_cache_mib, jinja, repeat_penalty, dry_multiplier,
                 resident, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model_name,
                    cfg.get("ctx_size"),
                    cfg.get("n_gpu_layers"),
                    cfg.get("threads"),
                    1 if cfg.get("flash_attn") else 0,
                    cfg.get("cache_type_k", "q4_0"),
                    cfg.get("cache_type_v", "q4_0"),
                    cfg.get("parallel", 1),
                    cfg.get("batch_size", 2048),
                    cfg.get("ubatch_size", -1),
                    1 if cfg.get("mtp_enabled", True) else 0,
                    cfg.get("spec_draft_max", 1),
                    cfg.get("cpu_moe_layers", -1),
                    cfg.get("moe_cache_mib", 0),
                    1 if cfg.get("jinja") else 0,
                    cfg.get("repeat_penalty"),
                    cfg.get("dry_multiplier"),
                    1 if cfg.get("resident") else 0,
                    now,
                ),
            )
            await db.commit()
        return cfg

    async def delete_run_config(self, model_name: str):
        async with aiosqlite.connect(self.db_path) as db:
            await db.execute(
                "DELETE FROM model_run_configs WHERE model_name = ?", (model_name,)
            )
            await db.commit()

    async def list_run_config_names(self) -> set[str]:
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute("SELECT model_name FROM model_run_configs")
            rows = await cursor.fetchall()
            return {row["model_name"] for row in rows}

    async def list_run_config_resident_names(self) -> set[str]:
        """勾了「常驻」的那几只：列表页一次查询标出来，不逐只读配置。"""
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            cursor = await db.execute(
                "SELECT model_name FROM model_run_configs WHERE resident = 1")
            rows = await cursor.fetchall()
            return {row["model_name"] for row in rows}

    # ---- extra model roots (directories picked outside config model_dirs) ----

    async def add_extra_root(self, path: str) -> bool:
        """Remember one model directory. Returns False if it was already known."""
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                INSERT OR IGNORE INTO model_extra_roots (path, added_at)
                VALUES (?, ?)
                """,
                (path, datetime.now().isoformat()),
            )
            await db.commit()
            return cursor.rowcount > 0

    async def list_extra_roots(self) -> list[str]:
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute("SELECT path FROM model_extra_roots ORDER BY path")
            rows = await cursor.fetchall()
            return [row[0] for row in rows]

    async def delete_extra_root(self, path: str) -> bool:
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                "DELETE FROM model_extra_roots WHERE path = ?", (path,)
            )
            await db.commit()
            return cursor.rowcount > 0

    async def add_run_stat(self, rec: dict, keep_per_model: int = 5000) -> int:
        """写一条运行记录，并把该模型超出上限的最旧记录裁掉。

        args_json/cfg_json 是两个互补字段：前者是引擎 argv 逐字原文（含 -m 的模型路径），
        后者是从 argv 解出来的生效配置。只存后者的话，任何我没预料到的 flag 都会静默丢失，
        所以两个都存，页面按 cfg 渲染已知项、把 args 里多出来的原样列进"其他参数"。
        注意 cfg 是 argv 里的值，不是 model_run_configs 那份请求值——夹取和自动分层
        解算会在加载时改写 n_gpu_layers，存请求值会让表和实际跑的不是一回事。
        """
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute(
                """
                INSERT INTO model_run_stats
                (model_name, ts, source, slot, decode_tps, prefill_tps, prompt_tokens,
                 cached_tokens, gen_tokens, engine_kind, build, args_json, cfg_json, env_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec["model_name"],
                    rec.get("ts") or datetime.now().isoformat(timespec="seconds"),
                    rec.get("source", "live"),
                    rec.get("slot"),
                    rec.get("decode_tps"),
                    rec.get("prefill_tps"),
                    rec.get("prompt_tokens"),
                    rec.get("cached_tokens"),
                    rec.get("gen_tokens"),
                    rec.get("engine_kind"),
                    rec.get("build"),
                    json.dumps(rec.get("args") or [], ensure_ascii=False),
                    json.dumps(rec.get("cfg") or {}, ensure_ascii=False),
                    json.dumps(rec.get("env") or {}, ensure_ascii=False),
                ),
            )
            await db.execute(
                """
                DELETE FROM model_run_stats
                WHERE model_name = ? AND id NOT IN (
                    SELECT id FROM model_run_stats WHERE model_name = ?
                    ORDER BY id DESC LIMIT ?)
                """,
                (rec["model_name"], rec["model_name"], int(keep_per_model)),
            )
            await db.commit()
            return cursor.lastrowid

    async def count_run_stats(self) -> int:
        async with aiosqlite.connect(self.db_path) as db:
            cursor = await db.execute("SELECT COUNT(*) FROM model_run_stats")
            row = await cursor.fetchone()
            return int(row[0])

    async def get_run_stats(self, recent: int = 10) -> list:
        """每个模型一行：条数、最高/最低/中位那条的完整记录、最近 N 条。

        排序只用 decode_tps 非空的记录（没有生成速度的行不参与排名，但仍计入最近列表）。
        中位取排序后的中间那条**真实记录**而不是插值——插出来的数没有对应配置，
        放进这张表就成了没法核对的假行。

        查询形态：以前是「先取模型名，再逐个模型 SELECT * 全表行」，把 6000+ 条
        记录（含每条几 KB 的配置 JSON）整表拖进 Python 排序再丢掉——表一长，页面就
        跟着线性变慢。现在固定 2 条查询：先只扫 (model_name, id, decode_tps) 三列
        算出排名，再用一条 id IN (...) 取回真正要展示的那几十行。窗口函数在这里
        反而更慢（它要把整行带过 CTE），所以排名放在 Python 里做。返回结构一个字没变。
        """
        out = []
        keep = max(0, int(recent))
        async with aiosqlite.connect(self.db_path) as db:
            db.row_factory = aiosqlite.Row
            # 只扫轻量列；ORDER BY id DESC 保住原来的取序语义。
            cursor = await db.execute(
                """
                SELECT model_name, id, decode_tps FROM model_run_stats
                ORDER BY model_name, id DESC
                """)
            light = [(r["model_name"], r["id"], r["decode_tps"])
                     for r in await cursor.fetchall()]
            if not light:
                return []

            # 按模型分组（light 已是 model_name 升序、id 降序）。
            groups: dict[str, list] = {}
            for name, row_id, tps in light:
                groups.setdefault(name, []).append((row_id, tps))

            wanted: set[int] = set()
            picked: list[dict] = []
            for name, rows in groups.items():
                ranked = [(rid, t) for rid, t in rows if t is not None]
                high = low = med = None
                if ranked:
                    # 稳定排序：ranked 本身按 id 降序，与原实现的取序完全一致。
                    srt = sorted(ranked, key=lambda x: float(x[1]))
                    low, high = srt[0][0], srt[-1][0]
                    med = srt[(len(srt) - 1) // 2][0]
                recent_ids = [rid for rid, _ in rows[:keep]]
                wanted.update(recent_ids)
                wanted.update(x for x in (high, med, low) if x is not None)
                picked.append({
                    "model_name": name,
                    "count": len(rows),
                    "ranked_count": len(ranked),
                    "high_id": high,
                    "median_id": med,
                    "low_id": low,
                    "recent_ids": recent_ids,
                })

            rows_by_id: dict[int, dict] = {}
            if wanted:
                placeholders = ",".join("?" * len(wanted))
                cursor = await db.execute(
                    f"SELECT * FROM model_run_stats WHERE id IN ({placeholders})",
                    tuple(wanted))
                rows_by_id = {r["id"]: dict(r) for r in await cursor.fetchall()}

            for g in picked:
                out.append({
                    "model_name": g["model_name"],
                    "count": g["count"],
                    "ranked_count": g["ranked_count"],
                    "high": _stat_view(rows_by_id.get(g["high_id"])),
                    "median": _stat_view(rows_by_id.get(g["median_id"])),
                    "low": _stat_view(rows_by_id.get(g["low_id"])),
                    "recent": [_stat_view(rows_by_id.get(rid)) for rid in g["recent_ids"]],
                })
        return out
        return out

    def _row_to_model(self, row) -> ModelRecord:
        return ModelRecord(
            id=row["id"],
            name=row["name"],
            path=row["path"],
            size=row["size"],
            architecture=row["architecture"],
            quantization=row["quantization"],
            parameters=row["parameters"],
            metadata=json.loads(row["metadata"]),
            backend=row["backend"],
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )


db = Database()
