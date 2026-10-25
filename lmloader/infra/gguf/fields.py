"""GGUF KV 字段 → Python 值。

façade 把 ``_get_int`` / ``_get_string`` / ``_read_field_value`` re-export 成自己的
全局：``_read_expert_shape`` 等调用者住在 façade 里，测试对
``gguf_parser._get_int`` 的 monkeypatch 才仍然有效。
"""

from typing import Optional

import gguf
from gguf.gguf_reader import GGUFValueType


def _read_field_value(field) -> Optional[object]:
    if not hasattr(field, 'parts') or not field.parts:
        return None
    if not hasattr(field, 'types') or not field.types:
        return None

    vtype = field.types[0]

    if vtype == GGUFValueType.STRING:
        if len(field.parts) >= 5:
            try:
                return bytes(field.parts[4]).decode("utf-8", errors="replace")
            except Exception:
                return None
        return None

    if vtype in (GGUFValueType.UINT32, GGUFValueType.INT32):
        if len(field.parts) >= 4:
            try:
                return int(field.parts[3][0])
            except Exception:
                return None
        return None

    if vtype in (GGUFValueType.UINT64, GGUFValueType.INT64):
        if len(field.parts) >= 4:
            try:
                return int(field.parts[3][0])
            except Exception:
                return None
        return None

    if vtype == GGUFValueType.FLOAT32:
        if len(field.parts) >= 4:
            try:
                return float(field.parts[3][0])
            except Exception:
                return None
        return None

    if vtype == GGUFValueType.BOOL:
        if len(field.parts) >= 4:
            try:
                return bool(field.parts[3][0])
            except Exception:
                return None
        return None

    return None


def _get_string(reader: gguf.GGUFReader, key: str) -> Optional[str]:
    field = reader.fields.get(key)
    if not field:
        return None
    val = _read_field_value(field)
    return val if isinstance(val, str) else None


def _get_int(reader: gguf.GGUFReader, key: str) -> Optional[int]:
    field = reader.fields.get(key)
    if not field:
        return None
    val = _read_field_value(field)
    return int(val) if isinstance(val, (int, float)) else None
