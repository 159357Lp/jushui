"""GGUF 解析的实现分包：量化表、二进制行走、元数据结构体、KV 字段读取。

外部一律 import ``lmloader.infra.gguf_parser``（façade，旧名字全在）。
本包叫 ``gguf`` 不会遮蔽第三方 ``import gguf``：Python 3 只有相对 import
才在本包内查找，绝对 import 一律从 sys.path 顶层找。
"""
