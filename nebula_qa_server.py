# -*- coding: utf-8 -*-
"""
Nebula 图库 HTTP 服务，供 opencode 工具调用。
启动后提供 GET /schema、POST /execute_ngql，以及通用 Skill 接口 find_entity / find_relation。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# 确保当前目录在 path 中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import nebula_config
from nebula_skill_utils import build_find_entity_ngql, build_find_relation_ngql

try:
    from http.server import HTTPServer, BaseHTTPRequestHandler
except ImportError:
    from BaseHTTPServer import HTTPServer, BaseHTTPRequestHandler  # type: ignore

HOST = "127.0.0.1"
DEFAULT_PORT = int(os.environ.get("NEBULA_QA_PORT", "8765"))

def _get_schema() -> str:
    """获取完整 Schema 文本摘要，优先复用 Web Demo 中的实现。"""
    # 优先使用新版 test_nebula_query_core 中的 get_graph_schema（支持 Tags/Edges/属性与示例关系）
    for mod_name in ("test_nebula_query_core", "test_nebula_query"):
        try:
            mod = __import__(mod_name, fromlist=["get_graph_schema"])
            get_graph_schema = getattr(mod, "get_graph_schema", None)
            if get_graph_schema is None:
                continue
            return get_graph_schema()
        except Exception:
            continue
    # 回退到直接从 NebulaGraph 连接对象上获取（若有）
    try:
        from nebula_qa import get_nebula_graph
        g = get_nebula_graph()
        return getattr(g, "get_schema", None) or getattr(g, "schema", "") or "Schema summary not available."
    except Exception as e2:
        return f"获取 Schema 失败: {e2}"

def _get_schema_summary() -> str:
    """获取 Schema 简要摘要：包含 Tag/Edge 名称及其关键属性列表。"""
    try:
        full = _get_schema()
        lines = full.split('\n')
        summary = []
        for line in lines:
            # 兼容 test_nebula_query_core 的输出格式：
            # - "Tags: apm_service, apm_service_traffic_metric, ..."
            # - "  - Tag `apm_service` properties: label, serviceCode, ..."
            # - "Edges: apm_service_generates_apm_service_traffic_metric, ..."
            # - "  - Edge `xxx` properties: ..."
            # 以及示例关系行 "(apm_service) -[:edge]-> (metric)"
            if (
                line.startswith("Tags:")
                or line.startswith("Edges:")
                or "Tag `" in line and "properties:" in line
                or "Edge `" in line and "properties:" in line
                or line.strip().startswith("(") and ") -[" in line
            ):
                summary.append(line)
        # 控制摘要长度，避免超过 LLM 上下文窗口
        return "\n".join(summary[:120]) if summary else full[:2000]
    except Exception:
        return "Schema summary not available."

def _format_result(result) -> str:
    try:
        from test_nebula_query import format_query_result
        return format_query_result(result)
    except Exception:
        if isinstance(result, dict):
            lines = [f"{k}: {', '.join(str(x) for x in v)}" for k, v in result.items() if isinstance(v, list)]
            return "\n".join(lines) if lines else str(result)
        return str(result)

def _execute_ngql(ngql: str) -> str:
    try:
        from nebula_qa import get_nebula_graph
        graph = get_nebula_graph()
        raw = graph.query(ngql)
        return _format_result(raw)
    except Exception as e:
        return f"执行失败: {e}"

def _find_entity(tag: str, filters: dict) -> str:
    ngql = build_find_entity_ngql(tag, filters)
    return _execute_ngql(ngql)

def _find_relation(source_ids: list, edge_type: str, direction: str, target_tag: str) -> str:
    ngql = build_find_relation_ngql(source_ids, edge_type, direction, target_tag)
    return _execute_ngql(ngql)

class NebulaQAHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, data: dict) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def _send_text(self, status: int, text: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(text.encode("utf-8"))

    def do_GET(self) -> None:
        if self.path == "/schema" or self.path == "/schema/":
            self._send_text(200, _get_schema())
            return
        if self.path == "/schema_summary":
            self._send_text(200, _get_schema_summary())
            return
        if self.path == "/" or self.path == "/health":
            self._send_json(200, {"status": "ok", "service": "nebula_qa_server"})
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length).decode("utf-8") if length else "{}"
        body = json.loads(raw) if raw.strip() else {}

        if self.path.startswith("/execute_ngql"):
            ngql = body.get("ngql") or body.get("query")
            if not ngql:
                self._send_json(400, {"error": "Missing ngql"})
                return
            self._send_json(200, {"result": _execute_ngql(ngql)})
            return

        if self.path.startswith("/find_entity"):
            tag = body.get("tag")
            filters = body.get("filters", {})
            if not tag:
                self._send_json(400, {"error": "Missing tag"})
                return
            self._send_json(200, {"result": _find_entity(tag, filters)})
            return

        if self.path.startswith("/find_relation"):
            source_ids = body.get("source_ids")
            edge_type = body.get("edge_type")
            if not source_ids or not edge_type:
                self._send_json(400, {"error": "Missing source_ids or edge_type"})
                return
            direction = body.get("direction", "BOTH")
            target_tag = body.get("target_tag")
            self._send_json(200, {"result": _find_relation(source_ids, edge_type, direction, target_tag)})
            return

        self._send_json(404, {"error": "Not found"})

def main() -> None:
    server = HTTPServer((HOST, DEFAULT_PORT), NebulaQAHandler)
    print(f"Nebula QA Server running at http://{HOST}:{DEFAULT_PORT}")
    print("Endpoints: /schema, /schema_summary, /execute_ngql, /find_entity, /find_relation")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()

if __name__ == "__main__":
    main()
