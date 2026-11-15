#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""复测 zhishu-router-0.5b-v3b-f16.gguf：定位 NO_CHAT_RECEIPT 是判据错误还是模型不生成。

三种请求各发一次，打印真实响应结构（timings / usage / content），并抓 server.log 新增 timing 行。
"""
import json
import os
import re
import time
import urllib.parse
import urllib.request

BASE = "http://127.0.0.1:8900"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
NAME = "zhishu-router-0.5b-v3b-f16.gguf"
SERVER_LOG = r"D:\掬水\lmloader\logs\server.log"
PROMPT = "写一段关于秋天的散文，意境优美一些，大约300字。"


def req(method, path, body=None, timeout=300):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, method=method,
                               headers={"Content-Type": "application/json"})
    with OPENER.open(r, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw.decode("utf-8", "ignore")) if raw else {}


def size():
    return os.path.getsize(SERVER_LOG) if os.path.exists(SERVER_LOG) else 0


def tail(off):
    with open(SERVER_LOG, "rb") as f:
        f.seek(off)
        return f.read().decode("utf-8", "ignore")


print("[load]", req("POST", "/api/models/load", {"model_name": NAME, "keep_previous": False}))
for i in range(60):
    d = req("GET", "/api/models/loaded")
    if any(x.get("model", {}).get("name") == NAME for x in d.get("loaded", [])):
        print("[load] instance present after", i * 2, "s")
        break
    time.sleep(2)

cases = [
    ("chat+kwargs", "/v1/chat/completions",
     {"model": NAME, "messages": [{"role": "user", "content": PROMPT}],
      "max_tokens": 256, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}),
    ("chat-plain", "/v1/chat/completions",
     {"model": NAME, "messages": [{"role": "user", "content": PROMPT}],
      "max_tokens": 256, "stream": False}),
    ("completions", "/v1/completions",
     {"model": NAME, "prompt": PROMPT, "max_tokens": 256, "stream": False}),
]
for tag, path, body in cases:
    off = size()
    try:
        d = req("POST", path, body)
        tm = d.get("timings") or {}
        try:
            content = d["choices"][0].get("message", {}).get("content") or d["choices"][0].get("text") or ""
        except Exception:
            content = ""
        print(f"\n=== {tag} ===")
        print("  top keys:", sorted(d))
        print("  timings:", json.dumps(tm, ensure_ascii=False)[:500])
        print("  usage:", json.dumps(d.get("usage"), ensure_ascii=False)[:200])
        print("  content chars:", len(content), "head:", repr(content[:80]))
        print("  raw head:", json.dumps(d, ensure_ascii=False)[:400])
    except Exception as e:
        print(f"\n=== {tag} === FAILED: {type(e).__name__}: {e}")
    new = tail(off)
    sp = re.findall(r"生成 (\d+) tokens，平均速度 ([\d.]+) t/s", new)
    pf = re.findall(r"提示词处理 (\d+) tokens @ ([\d.]+) t/s", new)
    print("  server.log timing lines:", sp[-3:], "prefill:", pf[-3:])

try:
    print("\n[unload]", req("POST", "/api/models/unload?model_name=" + urllib.parse.quote(NAME, safe="")))
except Exception as e:
    print("[unload] warn", e)
