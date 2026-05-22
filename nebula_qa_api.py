# -*- coding: utf-8 -*-
"""
NebulaGraph QA 纯 API 服务

参考原有 test_nebula_query_core.py，但去掉前端 HTML，只保留 JSON 接口，方便开发人员直接调用。
"""

from __future__ import annotations

import os
import logging
import json
import re
from typing import Any, Dict, List, Tuple

from flask import Flask, request, jsonify

try:
    # 可选：若需要跨域，在环境变量 NEBULA_QA_API_CORS=1 时启用
    from flask_cors import CORS  # type: ignore[import]
except Exception:  # pragma: no cover
    CORS = None  # type: ignore[assignment]

from nebula_qa_agent import get_nebula_agent, query_nebula_agent
from nebula_qa import get_nebula_graph


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 降低 NebulaGraph/LangChain 内部探测阶段的噪声告警，避免淹没客户端的 graph_traversal 输出。
logging.getLogger("langchain_community.graphs.nebula_graph").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.WARNING)

app = Flask(__name__)

if CORS is not None and os.environ.get("NEBULA_QA_API_CORS", "0") in ("1", "true", "TRUE", "True"):
    CORS(app)  # type: ignore[misc]

# 复用一个全局 Agent，避免每次请求重建
AGENT = get_nebula_agent()

# 超长工具结果截断（与 test_nebula_query_core 保持一致）
MAX_TOOL_RESULT_CHARS = int(os.environ.get("NEBULA_QA_MAX_TOOL_RESULT_CHARS", "6000"))


@app.route("/", methods=["GET"])
def index():
    """服务根路径：返回服务信息与可用接口。"""
    return jsonify(
        {
            "service": "NebulaGraph QA API",
            "version": "1.0",
            "endpoints": {
                "/query": "POST - 问答（可选 hint_nodes / hint_triples 注入向量召回）",
                "/chat": "POST - 对话（同上，可选 hints）",
                "/health": "GET - 健康检查",
            },
            "space": os.environ.get("NEBULA_SPACE", "unknown"),
        }
    )


@app.route("/health", methods=["GET"])
def health():
    """健康检查：简单测试图库连接与 Space。"""
    try:
        g = get_nebula_graph()
        # 简单跑一条管理语句，若有异常直接抛出
        g.query("SHOW SPACES")
        return jsonify(
            {
                "status": "healthy",
                "space": os.environ.get("NEBULA_SPACE", "unknown"),
            }
        )
    except Exception as e:
        logger.exception("health check failed")
        return jsonify({"status": "unhealthy", "error": str(e), "space": os.environ.get("NEBULA_SPACE", "unknown")}), 500


@app.route("/query", methods=["POST"])
def query():
    """
    自然语言问题问答接口（带步骤信息）。

    请求体:
      {
        "query": "你的问题",
        "hint_nodes": ["vid1", "vid2"],   # 可选：向量/检索得到的实体 VID
        "hint_triples": [                 # 可选：召回三元组（可能不全或有误）
          ["subject_vid", "predicate_edge", "object_vid"],
          {"subject": "...", "predicate": "has_domain", "object": "..."}
        ]
      }

    hint 约定：先验仅作探索起点；Agent 系统提示与用户消息前缀均要求用工具在图库中核实，
    若与图不一致以查询结果为准，并应对不完整先验主动补查。

    响应体:
      {
        "result": "最终回答",
        "steps": [...],
        "answer_chain": [...],
        "timings": {...},
        "graph_evidence": "...",
        "hints_used": { "nodes": [...], "triples": [[s,p,o], ...] }
      }
    """
    data: Dict[str, Any] = request.json or {}
    query_text = data.get("query")
    if not query_text:
        return jsonify({"error": "No query provided"}), 400

    augmented, hints_used = _augment_query_with_hints(str(query_text), data)

    try:
        resp = query_nebula_agent(augmented, agent=AGENT)
    except Exception as e:
        logger.exception("query_nebula_agent failed")
        return jsonify({"error": str(e)}), 500

    steps = _extract_steps(resp)
    graph_evidence = _extract_graph_evidence(steps)
    graph_traversal = _extract_graph_traversal(steps)
    return jsonify(
        {
            "result": resp.get("result"),
            "steps": steps,
            "answer_chain": resp.get("answer_chain"),
            "timings": resp.get("timings"),
            "graph_evidence": graph_evidence,
            "hints_used": hints_used,
            "graph_traversal": graph_traversal,
        }
    )


@app.route("/chat", methods=["POST"])
def chat():
    """
    OpenAI 风格 Chat 接口（与 /query 一致支持 hint_nodes / hint_triples）。

    请求体:
      {"message": "你的问题"}
      或 {"query": "你的问题"}
      可选：hint_nodes、hint_triples（含义同 /query）

    响应体:
      {
        "response": "最终回答",
        "history": [],
        "steps": [...],
        "answer_chain": [...],
        "timings": {...},
        "graph_evidence": "...",
        "hints_used": { "nodes": [...], "triples": [[s,p,o], ...] }
      }
    """
    data: Dict[str, Any] = request.json or {}
    query_text = data.get("message") or data.get("query")
    if not query_text:
        return jsonify({"error": "No message provided"}), 400

    augmented, hints_used = _augment_query_with_hints(str(query_text), data)

    try:
        resp = query_nebula_agent(augmented, agent=AGENT)
        steps = _extract_steps(resp)
        graph_evidence = _extract_graph_evidence(steps)
        graph_traversal = _extract_graph_traversal(steps)
        return jsonify(
            {
                "response": resp.get("result"),
                "history": [],
                "steps": steps,
                "answer_chain": resp.get("answer_chain"),
                "timings": resp.get("timings"),
                "graph_evidence": graph_evidence,
                "hints_used": hints_used,
                "graph_traversal": graph_traversal,
            }
        )
    except Exception as e:
        logger.exception("chat failed")
        return jsonify({"error": str(e)}), 500


def _extract_steps(response: Dict[str, Any]) -> List[Dict[str, Any]]:
    """从 Agent 响应中提取步骤信息（与前端展示逻辑类似，但只返回结构化 JSON）。"""
    steps: List[Dict[str, Any]] = []
    messages = response.get("messages", [])

    try:
        from langchain_core.messages import AIMessage, ToolMessage  # type: ignore[import]
    except Exception:  # pragma: no cover
        return steps

    for m in messages:
        # 工具调用
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                name = tc.get("name")
                args = tc.get("args")
                steps.append({"type": "tool_call", "name": name, "args": args})
        # 工具结果
        elif isinstance(m, ToolMessage):
            content = m.content
            if isinstance(content, str) and len(content) > MAX_TOOL_RESULT_CHARS:
                # 优先保留末尾的 graph_traversal 注释块，避免 API 层解析不到 UI 数据
                blocks = re.findall(r"<!--graph_traversal:.*?-->", content, flags=re.DOTALL)
                if blocks:
                    last_block = blocks[-1]
                    # 至少保留一点前缀，提升可读性
                    keep_prefix = max(0, MAX_TOOL_RESULT_CHARS - len(last_block) - 25)
                    prefix = content[:keep_prefix].rstrip()
                    content = prefix + "\n... [truncated]\n" + last_block
                else:
                    content = content[:MAX_TOOL_RESULT_CHARS] + "\n... [truncated]"
            steps.append({"type": "tool_result", "content": content})
    return steps


def _extract_graph_evidence(steps: List[Dict[str, Any]]) -> str:
    """
    从 steps 中提取“答案对应的图谱原始信息”（路径/子图/邻居三元组等）。

    策略：
    - 顺着 steps 遍历，记住最近一次与图查询相关的 tool_call：
      find_path_between / find_relation / execute_ngql / find_neighbors / explore_schema_triples
    - 把紧随其后的 tool_result.content 作为 graph_evidence 返回。
    - 若有多次，仅保留最后一次（通常是离最终答案最近的一次查询）。
    """
    graph_tools = {
        "find_path_between",
        "find_relation",
        "execute_ngql",
        "find_neighbors",
        "explore_schema_triples",
    }
    last_tool: str | None = None
    last_content: str | None = None

    for s in steps:
        t = s.get("type")
        if t == "tool_call":
            name = s.get("name")
            last_tool = str(name) if name else None
        elif t == "tool_result":
            content = s.get("content")
            if (
                last_tool
                and last_tool in graph_tools
                and isinstance(content, str)
                and content.strip()
            ):
                # 去掉用于前端渲染的 UI 注释块，让证据文本更干净
                cleaned = re.sub(r"<!--graph_traversal:.*?-->", "", content, flags=re.DOTALL).strip()
                last_content = cleaned

    return last_content or ""


def _extract_graph_traversal(steps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    从 steps 中提取工具结果里的 graph_traversal 注释块，组装为前端可视化用数组。
    粒度：以“tool_call -> tool_result”的执行顺序为一步（对应选项 1）。
    """
    pattern = re.compile(r"<!--graph_traversal:(.*?)-->", flags=re.DOTALL)
    tool_call_queue: List[Dict[str, Any]] = []
    step_no = 0
    out: List[Dict[str, Any]] = []

    for s in steps:
        if s.get("type") == "tool_call":
            tool_call_queue.append({"tool": s.get("name"), "args": s.get("args")})
        elif s.get("type") == "tool_result":
            content = s.get("content")
            if not isinstance(content, str):
                continue

            tool_call = tool_call_queue.pop(0) if tool_call_queue else {"tool": None, "args": None}
            matches = pattern.findall(content)
            for m in matches:
                m = m.strip()
                if not m:
                    continue
                try:
                    payload = json.loads(m)
                except Exception:
                    continue
                if not isinstance(payload, dict):
                    continue
                step_no += 1
                out.append(
                    {
                        "step": step_no,
                        "tool": tool_call.get("tool"),
                        "tool_args": tool_call.get("args"),
                        "nodes": payload.get("nodes") or [],
                        "edges": payload.get("edges") or [],
                    }
                )

    return out


def _normalize_hint_nodes(raw: Any) -> List[str]:
    if not raw:
        return []
    if not isinstance(raw, list):
        return []
    out: List[str] = []
    for x in raw:
        s = str(x).strip()
        if s and s not in out:
            out.append(s)
    return out[:50]


def _normalize_hint_triples(raw: Any) -> List[Tuple[str, str, str]]:
    """解析为 (subject, predicate, object) 字符串三元组列表。"""
    if not raw:
        return []
    if not isinstance(raw, list):
        return []
    out: List[Tuple[str, str, str]] = []
    for item in raw[:100]:
        if isinstance(item, (list, tuple)) and len(item) >= 3:
            s, p, o = str(item[0]).strip(), str(item[1]).strip(), str(item[2]).strip()
            if s and p and o:
                out.append((s, p, o))
        elif isinstance(item, dict):
            s = (
                item.get("subject")
                or item.get("s")
                or item.get("head")
                or item.get("src")
                or ""
            )
            p = (
                item.get("predicate")
                or item.get("p")
                or item.get("relation")
                or item.get("edge")
                or ""
            )
            o = (
                item.get("object")
                or item.get("o")
                or item.get("tail")
                or item.get("dst")
                or ""
            )
            s, p, o = str(s).strip(), str(p).strip(), str(o).strip()
            if s and p and o:
                out.append((s, p, o))
    return out


def _build_graph_hint_block(nodes: List[str], triples: List[Tuple[str, str, str]]) -> str:
    """
    拼成给 Agent 的前置说明块（中文）。

    设计原则：hint 仅为检索先验，可能不完整、有噪声或与图库不一致；
    必须在回答中体现「以图库工具结果为准」的校验逻辑，避免盲信。
    """
    if not nodes and not triples:
        return ""

    lines: List[str] = [
        "【图谱先验信息（由上游向量检索/规则召回注入；仅为线索，不是图库真值）】",
        "",
        "重要约束（请务必遵守）：",
        "- 下列 VID/三元组**可能不完整**：未列出但与问题相关的实体/边仍可能存在，必须用工具补查，不得仅凭 hints 断定「全图仅此」。",
        "- 下列内容**可能有误**：召回错位、边类型写错、端点颠倒、陈旧数据等；任何结论都须用 `find_neighbors` / `find_path_between` / `execute_ngql` 等在图库中**核实**后再写。",
        "- 若某条 hint 三元组在图中**查无此边或端点不存在**，应在回答中说明「先验与图库不一致，以查询结果为准」，并给出实际关系或说明无数据。",
        "- 使用策略：把 hints 当作**优先探索的起点**（缩小搜索、少走弯路），而非跳过 Schema/实体校验的理由。",
        "",
    ]
    if nodes:
        lines.append("已知相关实体 VID（可直接用于 find_neighbors / find_path_between 的 source_ids 或 target_ids）：")
        for i, vid in enumerate(nodes, 1):
            lines.append(f"  {i}. {vid}")
        lines.append("")
    if triples:
        lines.append("已知相关三元组 (subject, predicate, object)，语义上即 subject -[predicate]-> object ：")
        for i, (s, p, o) in enumerate(triples, 1):
            lines.append(f"  {i}. ({s}) -[{p}]-> ({o})")
        lines.append("")
    lines.append("【用户问题】")
    lines.append("")
    return "\n".join(lines)


def _augment_query_with_hints(user_query: str, data: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """
    将 hint_nodes / hint_triples 注入到发给 Agent 的完整问题文本中，
    并返回规范化后的 hints_used 供响应回显。

    注入文案明确：先验可能不完整、有噪声或与图库不一致，须工具校验后再作答。
    """
    nodes = _normalize_hint_nodes(data.get("hint_nodes"))
    triples = _normalize_hint_triples(data.get("hint_triples"))
    hints_used: Dict[str, Any] = {
        "nodes": nodes,
        "triples": [[s, p, o] for s, p, o in triples],
    }
    block = _build_graph_hint_block(nodes, triples)
    if not block:
        return user_query.strip(), hints_used
    full = block + user_query.strip()
    return full, hints_used


if __name__ == "__main__":
    # 生产环境建议用 gunicorn 等 WSGI 服务器，这里仅用于开发/调试。
    port = int(os.environ.get("NEBULA_QA_API_PORT", "5001"))
    app.run(host="0.0.0.0", port=port, debug=False)

