#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
简单测试脚本：验证 nebula_qa_server 提供的 HTTP 接口是否可用于 opencode 框架的图库自由问答。

测试内容：
- GET  /health
- GET  /schema
- POST /query_natural  （单步自然语言问答，比如“黄哲负责哪些项目”）
- POST /query_steps    （多步问题，比如“黄哲所在部门的人员分别负责哪些项目”拆成 3 步）

用法（确保已在本项目目录下运行 `python nebula_qa_server.py`）：

  python test_opencode_nebula_http.py
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, List


BASE_URL = "http://127.0.0.1:8765"


def _http_get(path: str) -> str:
    url = BASE_URL + path
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return resp.read().decode("utf-8")


def _http_post(path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    url = BASE_URL + path
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        body = resp.read().decode("utf-8")
        try:
            return json.loads(body)
        except json.JSONDecodeError:
            return {"raw": body}


def test_health_and_schema() -> None:
    print("=== 测试 /health 与 /schema ===")
    health = _http_get("/health")
    print("GET /health =>", health)
    schema = _http_get("/schema")
    print("GET /schema => 前 400 字：")
    print(schema[:400])
    print()


def test_query_natural() -> None:
    print("=== 测试 /query_natural 单步自然语言问答 ===")
    q = "黄哲负责哪些项目？"
    out = _http_post("/query_natural", {"question": q})
    print("Q:", q)
    print("Result:\n", out.get("result") or out)
    print()


def test_query_steps() -> None:
    print("=== 测试 /query_steps 多步问题 ===")
    steps: List[str] = [
        "黄哲在哪个部门？",
        "该部门有哪些人？",
        "这些人分别负责哪些项目？",
    ]
    out = _http_post("/query_steps", {"steps": steps})
    print("Steps:")
    for i, s in enumerate(steps, 1):
        print(f"  {i}. {s}")
    print("\nSummary:\n", out.get("summary") or out)
    print()


def main() -> None:
    try:
        test_health_and_schema()
        test_query_natural()
        test_query_steps()
    except urllib.error.URLError as e:
        print("请求失败：可能 nebula_qa_server 未启动。")
        print("错误详情:", e, file=sys.stderr)


if __name__ == "__main__":
    main()

