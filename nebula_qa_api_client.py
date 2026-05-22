# -*- coding: utf-8 -*-
"""
NebulaGraph QA API Python 调用示例。

依赖：
  pip install requests

使用前请确保 nebula_qa_api.py 已经在目标机器上启动，例如：
  python nebula_qa_api.py
默认监听端口：5001，可通过环境变量 NEBULA_QA_API_PORT 修改。
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import requests


# 按需修改为你实际部署的地址
BASE_URL = "http://127.0.0.1:5001"


def call_chat(question: str, timeout: int = 60) -> str:
    """
    调用 /chat 接口，只获取最终自然语言回答。

    请求体:
      {"message": "你的问题"}
    响应体:
      {"response": "最终回答", "history": []}
    """
    url = f"{BASE_URL}/chat"
    resp = requests.post(url, json={"message": question}, timeout=timeout)
    resp.raise_for_status()
    data: Dict[str, Any] = resp.json()
    if "error" in data:
        raise RuntimeError(f"QA API /chat error: {data['error']}")
    return str(data.get("response", "")) or ""


def call_query(question: str, timeout: int = 120) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """
    调用 /query 接口，获取：
      - result: 最终自然语言回答
      - steps: 工具调用与结果（简化版）
      - answer_chain: 推理链路
      - timings: 耗时统计
    """
    url = f"{BASE_URL}/query"
    resp = requests.post(url, json={"query": question}, timeout=timeout)
    resp.raise_for_status()
    data: Dict[str, Any] = resp.json()
    if "error" in data:
        raise RuntimeError(f"QA API /query error: {data['error']}")
    result = str(data.get("result", "")) or ""
    steps = data.get("steps") or []
    answer_chain = data.get("answer_chain") or []
    timings = data.get("timings") or {}
    return result, steps, answer_chain, timings


def call_health(timeout: int = 10) -> Dict[str, Any]:
    """
    调用 /health 接口，检查服务与当前 Space 状态。
    """
    url = f"{BASE_URL}/health"
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


if __name__ == "__main__":
    # 简单自检与示例调用
    print("== 调用 /health ==")
    try:
        h = call_health()
        print(json.dumps(h, ensure_ascii=False, indent=2))
    except Exception as e:
        print(f"/health 调用失败: {e}")

    print("\n== 调用 /chat 示例 ==")
    try:
        q1 = "http://www.staryea.com/运维本体#undefined 和 http://www.staryea.com/dataproperty/运维本体#timestamp 之间有什么关系？"
        ans = call_chat(q1)
        print("问题:", q1)
        print("回答:", ans)
    except Exception as e:
        print(f"/chat 调用失败: {e}")

    print("\n== 调用 /query 示例（含步骤与推理链路） ==")
    try:
        q2 = "label为“服务”的owl_class有哪些？"
        result, steps, chain, timings = call_query(q2)
        print("问题:", q2)
        print("结果:", result)
        print("timings:", json.dumps(timings, ensure_ascii=False))
        print("steps 数量:", len(steps))
        if steps:
            print("steps[0] 示例:", json.dumps(steps[0], ensure_ascii=False, indent=2))
        if chain:
            print("answer_chain[0] 示例:", json.dumps(chain[0], ensure_ascii=False, indent=2))
    except Exception as e:
        print(f"/query 调用失败: {e}")

