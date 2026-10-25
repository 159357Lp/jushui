"""GGUF 二进制的轻量行走：按长度跳过 KV 值、按相邻 offset 差算张量字节。

不走 mmap（20GB 级文件在 Windows 上会 WinError 1455），也不依赖 ggml 类型表
认不认识自定义量化。
"""

import struct
from pathlib import Path


_KV_FIXED_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                  10: 8, 11: 8, 12: 8}


def _skip_gguf_value(fh, vtype: int):
    """按 GGUF 类型跳过 KV 值。只读长度，不解释内容。"""
    if vtype == 8:                      # string
        fh.read(struct.unpack("<Q", fh.read(8))[0])
    elif vtype == 9:                    # array: 元素类型 + 个数
        et = struct.unpack("<I", fh.read(4))[0]
        n = struct.unpack("<Q", fh.read(8))[0]
        if et in _KV_FIXED_SIZE:
            fh.read(_KV_FIXED_SIZE[et] * n)
        else:
            for _ in range(n):          # 变长元素（字符串/嵌套数组）逐个走
                _skip_gguf_value(fh, et)
    elif vtype in _KV_FIXED_SIZE:
        fh.read(_KV_FIXED_SIZE[vtype])
    else:
        raise ValueError(f"未知 GGUF KV 类型 {vtype}")


def _walk_tensor_sizes(path: Path) -> tuple[int, int, int]:
    """返回 (blk.* 张量字节合计, 其余重尾字节合计, blk 层组数)。

    只走张量表，用相邻 offset 相减得到每个张量的真实字节：既不需要 mmap
    （20GB 级文件在 Windows 上会 WinError 1455 直接失败），也不依赖 ggml 类型
    表认不认识 NVFP4/PQ2_0_TERNARY 这些自定义量化——所以量化模型的重尾大小
    是文件里读出来的，而不是按 f16 猜的。
    """
    layer_bytes = tail_bytes = 0
    groups = set()
    with open(path, "rb") as fh:
        head = fh.read(24)
        if len(head) < 24 or head[:4] != b"GGUF":
            raise ValueError("不是 GGUF 文件头")
        n_tensors = struct.unpack_from("<Q", head, 8)[0]
        n_kv = struct.unpack_from("<Q", head, 16)[0]
        if not 0 < n_tensors < 1_000_000 or n_kv > 100_000:
            raise ValueError(f"张量/KV 数量不合理：{n_tensors}/{n_kv}")
        align = 32
        for _ in range(n_kv):
            klen = struct.unpack("<Q", fh.read(8))[0]
            key = fh.read(klen)
            vtype = struct.unpack("<I", fh.read(4))[0]
            if key == b"general.alignment" and vtype in (2, 3, 4, 5):
                raw = fh.read(_KV_FIXED_SIZE[vtype])
                align = abs(int.from_bytes(raw, "little",
                                           signed=vtype in (3, 5))) or 32
                continue
            _skip_gguf_value(fh, vtype)
        tensors = []
        for _ in range(n_tensors):
            nlen = struct.unpack("<Q", fh.read(8))[0]
            name = fh.read(nlen).decode("utf-8", "replace")
            nd = struct.unpack("<I", fh.read(4))[0]
            fh.read(8 * nd)                                  # dims
            fh.read(4)                                       # dtype
            tensors.append((name, struct.unpack("<Q", fh.read(8))[0]))
        pos = fh.tell()
        data_start = (pos + align - 1) // align * align
        total = path.stat().st_size
        tensors.sort(key=lambda t: t[1])
        for i, (name, off) in enumerate(tensors):
            nxt = tensors[i + 1][1] if i + 1 < len(tensors) else total - data_start
            size = max(0, nxt - off)
            if name.startswith("blk."):
                layer_bytes += size
                head = name.split(".", 2)
                if len(head) > 1 and head[1].isdigit():
                    groups.add(int(head[1]))
            else:
                tail_bytes += size
    if layer_bytes + tail_bytes > total:
        raise ValueError("张量字节合计超过文件大小：offset 推算法不成立")
    return layer_bytes, tail_bytes, len(groups)
