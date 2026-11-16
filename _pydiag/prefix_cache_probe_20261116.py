"""首 token / 前缀缓存命中探针。

问题：DB 里 cached_tokens 7170 条全空，无法判断 --cache-ram 1024 到底命中没有。
做法：起一个小模型，发一串「前缀相同、尾部追加」的请求，直接读 llama-server 的
      timings.cache_n / prompt_n —— 这是引擎自报的真值，不靠 stderr 猜。

用法：
  py -3.12 _pydiag/prefix_cache_probe_20261116.py            # 默认 0.5b
  py -3.12 _pydiag/prefix_cache_probe_20261116.py LFM3-1.7B-SR-NVFP4.gguf
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request

MGMT = "http://127.0.0.1:8900"
ENGINE = "http://127.0.0.1:8100"


def post(url, body, timeout=600):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return time.time() - t, json.loads(r.read().decode())


def get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


# 一段足够长的中性前缀，让缓存命中/不命中都能看出差别
FILLER = "\n".join(
    f"第 {i} 条记录：这是一段用于撑长上下文的占位文本，内容本身没有意义，"
    f"只用来让 prompt 长度足够观察到缓存命中的差别。"
    for i in range(1, 121)
)


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "zhishu-router-0.5b-v3b-f16.gguf"

    print(f"[1] 加载 {model}")
    el, resp = post(f"{MGMT}/api/models/load", {"model_name": model}, timeout=600)
    print(f"    加载耗时 {el:.2f}s  {str(resp)[:80]}")
    time.sleep(2)

    try:
        props = get(f"{ENGINE}/props")
        print(f"    n_ctx={props.get('n_ctx')} slots={props.get('total_slots')} "
              f"default_gen={props.get('default_generation_settings', {}).get('params', {})}")
    except Exception as exc:  # noqa: BLE001
        print(f"    props 读取失败: {exc}")

    rows = []
    # 同一条对话连续三轮：第 2、3 轮完整复制前文，只追加一句 —— 前缀 100% 相同
    history = FILLER
    for i, ask in enumerate((
        "请只回答一个数字：1",
        "请只回答一个数字：2",
        "请只回答一个数字：3",
    ), 1):
        prompt = f"{history}\n\n用户：{ask}\n助手："
        el, d = post(f"{ENGINE}/completion", {
            "prompt": prompt,
            "n_predict": 8,
            "temperature": 0.0,
            "cache_prompt": True,
        })
        tm = d.get("timings") or {}
        rows.append({
            "轮次": i,
            "prompt_n": tm.get("prompt_n"),
            "cache_n": tm.get("cache_n"),
            "prompt_ms": tm.get("prompt_ms"),
            "prompt_tps": tm.get("prompt_per_second"),
            "墙钟s": el,
        })
        history = f"{prompt}{d.get('content', '')}"
        time.sleep(0.5)

    print("\n[2] /completion 自报（cache_prompt=True）")
    print(f"    {'轮次':>4} {'prompt_n':>9} {'cache_n':>8} {'prompt_ms':>10} {'prompt_tps':>11} {'墙钟s':>7}")
    for r in rows:
        print(f"    {r['轮次']:>4} {str(r['prompt_n']):>9} {str(r['cache_n']):>8} "
              f"{(r['prompt_ms'] or 0):10.1f} {(r['prompt_tps'] or 0):11.1f} {r['墙钟s']:7.2f}")

    if rows[0]["cache_n"] is not None:
        print(f"\n[3] 结论：第 1 轮 cache_n={rows[0]['cache_n']}，"
              f"第 2 轮 cache_n={rows[1]['cache_n']}，第 3 轮 cache_n={rows[2]['cache_n']}")
        reuse = (rows[1]["cache_n"] or 0) > 0
        print(f"    前缀复用：{'命中' if reuse else '未命中'}")
    else:
        print("\n[3] 引擎没在 timings 里返回 cache_n —— 需要看 stderr 的 print_timing 行")

    # 顺带看 /v1/chat/completions 路径（产品实际走的入口）
    print("\n[4] /v1/chat/completions 路径（产品入口）")
    msgs = [{"role": "user", "content": FILLER + "\n\n只回答：OK"}]
    for i in (1, 2):
        el, d = post(f"{ENGINE}/v1/chat/completions", {
            "messages": msgs, "max_tokens": 8, "temperature": 0.0,
        })
        u = d.get("usage") or {}
        tm = d.get("timings") or {}
        print(f"    第 {i} 次: usage.prompt_tokens={u.get('prompt_tokens')} "
              f"timings.prompt_n={tm.get('prompt_n')} cache_n={tm.get('cache_n')} "
              f"墙钟={el:.2f}s")

    print("\n[5] 卸载")
    req = urllib.request.Request(
        f"{MGMT}/api/models/unload?model_name={urllib.parse.quote(model)}",
        data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        print("   ", r.read().decode()[:80])


if __name__ == "__main__":
    main()
