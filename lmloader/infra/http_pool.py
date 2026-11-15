"""进程级 httpx 客户端复用。

为什么要这个模块：``httpx.AsyncClient()`` 每次构造都会为「默认 transport +
代理 transport」各建一份 SSLContext，每份都要 ``ssl.load_verify_locations``
吃一遍 CA 证书库。Windows 上每次约 150ms，一个 client 三份 ≈ 450ms —— 而全部
托管引擎都是 ``http://127.0.0.1:<port>`` 明文，这些 SSL 上下文一次都用不上。
按请求新建 client，就等于每个请求白付 200~450ms 的握手前开销。

改成共享一个长活 client 后：构造只在首次发生，TCP 连接也留在池里复用，
单请求开销降到亚毫秒级。引擎端口在 URL 里是绝对地址，重载/切端口不需要换
client。

事件循环注意：httpx.AsyncClient 的连接池绑定创建它的 loop。测试与 uvicorn
各自有 loop，所以这里按 loop 记一份；loop 变了就重建，旧的自然随旧 loop 死掉。
"""

from __future__ import annotations

import asyncio

import httpx

# 连接池上限：本机引擎只有几个端口，64 条足够并发流式请求，
# 16 条 keep-alive 常驻避免每轮重新握手。
_LIMITS = httpx.Limits(
    max_connections=64,
    max_keepalive_connections=16,
    keepalive_expiry=90.0,
)

# 默认超时只做兜底；各调用点按需在单次请求上传自己的 timeout。
_DEFAULT_TIMEOUT = httpx.Timeout(300.0)

_client: httpx.AsyncClient | None = None
_loop: asyncio.AbstractEventLoop | None = None


def get_client() -> httpx.AsyncClient:
    """返回当前事件循环下共享的 AsyncClient（首次调用时创建）。"""
    global _client, _loop
    loop = asyncio.get_running_loop()
    if _client is None or _client.is_closed or _loop is not loop:
        _client = httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT, limits=_LIMITS)
        _loop = loop
    return _client


async def aclose() -> None:
    """关闭共享 client（服务停止时调用；可重复调用）。"""
    global _client, _loop
    client, _client, _loop = _client, None, None
    if client is not None and not client.is_closed:
        try:
            await client.aclose()
        except Exception:  # loop 已关时 aclose 会抛，退出路径上不该冒泡
            pass
