# -*- coding: utf-8 -*-
"""
基于 LangGraph ReAct 的多跳图库对话 Agent。
使用通用 Skill (find_entity, find_relation) 而非硬编码 nGQL。
"""

from __future__ import annotations

import json
import os
from typing import Any, Optional, Dict, List
import time
import hashlib
import re

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# 复用 nebula_qa 的图连接与配置
from nebula_qa import get_nebula_graph
from nebula_rs_convert import (
    normalize_dict_for_vis_to_traversal,
    resultset_to_primitive_columns,
)
from nebula_skill_utils import (
    build_find_entity_ngql,
    build_find_edge_instances_ngql,
    build_find_neighbors_param_query,
    build_find_path_between_param_query,
    build_find_relation_param_query,
    build_find_relation_ngql,
    build_find_path_between_ngql,
    build_get_neighbors_ngql,
    build_schema_triples_ngql,
    build_explore_paths_ngql,
    prune_graph_context_by_llm,
    select_entities_for_question as _select_entities_for_question,
)

# 与 nebula_qa 保持一致
from config import LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, ALLOWED_SPACES

# 可选：若希望 Agent 使用与 test_nebula_query 一致的增强 Schema，可在此处依赖
try:
    from test_nebula_query import get_graph_schema, format_query_result
except ImportError:
    get_graph_schema = None
    format_query_result = None


def _format_result(result: Any) -> str:
    """将 graph.query 的返回格式化为可读字符串。"""
    if format_query_result is not None:
        return format_query_result(result)
    if isinstance(result, dict):
        if not result:
            return "查询结果为空"
        lines = []
        for k, v in result.items():
            if isinstance(v, list):
                lines.append(f"{k}: {', '.join(str(x) for x in v if x is not None)}")
            else:
                lines.append(f"{k}: {v}")
        return "\n".join(lines)
    return str(result) if result else "查询结果为空"


def _truncate_props(props: Any, *, max_keys: int = 8, max_val_len: int = 60) -> Dict[str, Any]:
    """为可视化裁剪节点属性体积，避免工具结果过大导致前端解析困难。"""
    if not isinstance(props, dict):
        return {}
    out: Dict[str, Any] = {}
    for i, (k, v) in enumerate(props.items()):
        if i >= max_keys:
            break
        ks = str(k)
        if not ks:
            continue
        vs = v
        if isinstance(vs, (dict, list, tuple)):
            vs = str(v)[:max_val_len]
        else:
            vs = str(v)[:max_val_len]
        out[ks] = vs
    return out


def _first_label(labels: Any) -> Optional[str]:
    if labels is None:
        return None
    if isinstance(labels, list) and labels:
        return str(labels[0])
    if isinstance(labels, str) and labels:
        return labels
    return None


def _build_graph_traversal_payload(raw_result: Any) -> Optional[Dict[str, Any]]:
    """
    从 graph.query 的原始返回对象构建可视化用 nodes/edges。
    只覆盖我们已改造过的关键查询（find_entity/find_neighbors/find_relation/find_path_between）。
    """
    if not isinstance(raw_result, dict):
        return None

    max_nodes = int(os.environ.get("NEBULA_QA_GRAPH_TRAVERSAL_MAX_NODES", "40"))
    max_edges = int(os.environ.get("NEBULA_QA_GRAPH_TRAVERSAL_MAX_EDGES", "60"))

    # 通用边列表格式：from/to + edge_type（neighbors/relation/path）
    if {"from_id", "to_id", "edge_type"}.issubset(set(raw_result.keys())):
        from_ids = raw_result.get("from_id") or []
        to_ids = raw_result.get("to_id") or []
        edge_types = raw_result.get("edge_type") or []
        from_labels = raw_result.get("from_labels") or []
        to_labels = raw_result.get("to_labels") or []
        to_props_list = raw_result.get("to_props") or []

        mandatory_edge_keys = {
            "from_id",
            "to_id",
            "edge_type",
            "from_labels",
            "to_labels",
            "to_props",
        }
        extra_edge_keys = [k for k in raw_result.keys() if k not in mandatory_edge_keys]

        n = min(len(from_ids), len(to_ids), len(edge_types))
        nodes_by_id: Dict[str, Dict[str, Any]] = {}
        edges: List[Dict[str, Any]] = []

        for i in range(n):
            f_id = str(from_ids[i]).strip()
            t_id = str(to_ids[i]).strip()
            et = str(edge_types[i]).strip()
            if not f_id or not t_id or not et:
                continue

            if f_id not in nodes_by_id and len(nodes_by_id) < max_nodes:
                nodes_by_id[f_id] = {
                    "id": f_id,
                    "label": _first_label(from_labels[i] if i < len(from_labels) else None),
                    "properties": {},
                }
            if t_id not in nodes_by_id and len(nodes_by_id) < max_nodes:
                props = to_props_list[i] if i < len(to_props_list) else None
                nodes_by_id[t_id] = {
                    "id": t_id,
                    "label": _first_label(to_labels[i] if i < len(to_labels) else None),
                    "properties": _truncate_props(props),
                }

            if len(edges) < max_edges:
                edge_attrs: Dict[str, Any] = {}
                for k in extra_edge_keys:
                    col = raw_result.get(k)
                    if isinstance(col, list) and i < len(col):
                        v = col[i]
                        if v is not None:
                            edge_attrs[k] = v
                edges.append(
                    {
                        "from": f_id,
                        "to": t_id,
                        "type": et,
                        "direction": "OUT",
                        **({"attributes": edge_attrs} if edge_attrs else {}),
                    }
                )

        # values 可能与 edges 不严格一致，但用于可视化足够
        nodes = list(nodes_by_id.values())[:max_nodes]
        if not nodes and not edges:
            return None
        return {"nodes": nodes, "edges": edges}

    # 实体格式：vid/labels/props（find_entity）
    if "vid" in raw_result:
        vids = raw_result.get("vid") or []
        labels_list = raw_result.get("labels") or []
        props_list = raw_result.get("props") or []
        nodes: List[Dict[str, Any]] = []
        for i in range(min(len(vids), max_nodes)):
            v_id = str(vids[i]).strip() if i < len(vids) else ""
            if not v_id:
                continue
            lab = labels_list[i] if i < len(labels_list) else None
            props = props_list[i] if i < len(props_list) else None
            nodes.append(
                {
                    "id": v_id,
                    "label": _first_label(lab),
                    "properties": _truncate_props(props),
                }
            )
        if not nodes:
            return None
        return {"nodes": nodes, "edges": []}

    return None


_SCHEMA_SUMMARY_CACHE: Optional[str] = None
_VALID_TAGS_CACHE: Optional[set[str]] = None
_VALID_EDGES_CACHE: Optional[set[str]] = None

# 单次请求内的性能统计信息，由 query_nebula_agent 负责初始化与汇总。
# 结构示例：
# {
#   "llm_calls": 3,
#   "llm_ms_total": 1234.5,
#   "nGQL_calls": 10,
#   "nGQL_ms_total": 456.7,
#   "nGQL_business_calls": 2,
#   "nGQL_business_ms_total": 78.9,
#   "beam_embedding_calls": 2,
#   "beam_embedding_ms_total": 210.3,
# }
_PROFILE_STATS: dict[str, Any] | None = None


def _get_schema_summary() -> str:
    """获取 Schema 简要摘要，用于 Prompt 注入。优先 test_nebula_query，失败时回退 test_nebula_query_core。

    为避免每次请求都全量扫描 Schema，这里做一次简单的进程级缓存：
    - 首次调用时从后端获取并截断到较短摘要；
    - 后续调用直接返回缓存结果。
    如需强制刷新，可在重启进程或手动清空 _SCHEMA_SUMMARY_CACHE 后再调用。
    """
    global _SCHEMA_SUMMARY_CACHE
    if _SCHEMA_SUMMARY_CACHE is not None:
        return _SCHEMA_SUMMARY_CACHE

    for mod_name in ("test_nebula_query", "test_nebula_query_core"):
        try:
            mod = __import__(mod_name, fromlist=["get_graph_schema"])
            get_graph_schema = getattr(mod, "get_graph_schema", None)
            if get_graph_schema is None:
                continue
            full = get_graph_schema()
            if not full or "Error" in str(full)[:50]:
                continue
            lines = full.split("\n")
            summary = [
                line
                for line in lines
                if "Node properties" in line
                or "Edge properties" in line
                or "- " in line
                or line.startswith("Tags:")
                or line.startswith("Edges:")
            ]
            _SCHEMA_SUMMARY_CACHE = "\n".join(summary[:100]) if summary else full[:2000]
            return _SCHEMA_SUMMARY_CACHE
        except Exception:
            continue
    # 最后兜底：至少给出 Tag/Edge 列表，避免“Schema summary not available.”导致系统提示噪声
    try:
        graph = _get_graph()
        tags_res = graph.query("SHOW TAGS")
        edges_res = graph.query("SHOW EDGES")
        tags: list[str] = []
        edges: list[str] = []
        if isinstance(tags_res, dict):
            tags = tags_res.get("Name") or tags_res.get("name") or []
        if isinstance(edges_res, dict):
            edges = edges_res.get("Name") or edges_res.get("name") or []
        tags = [str(t).strip() for t in tags if str(t).strip()]
        edges = [str(e).strip() for e in edges if str(e).strip()]

        parts = [
            f"Tags: {', '.join(tags[:50])}" if tags else "Tags: (empty)",
            f"Edges: {', '.join(edges[:50])}" if edges else "Edges: (empty)",
        ]
        _SCHEMA_SUMMARY_CACHE = "\n".join(parts)
        return _SCHEMA_SUMMARY_CACHE
    except Exception:
        _SCHEMA_SUMMARY_CACHE = "Schema summary not available."
        return _SCHEMA_SUMMARY_CACHE


def _get_valid_tags() -> set[str]:
    """
    从 Schema 摘要中解析出可用的 Tag 名称集合，用于在构造 nGQL 前做一次白名单校验，
    避免 LLM 随机使用“服务”“超时”“*”等不存在的 Tag 造成 Nebula 报错。
    """
    global _VALID_TAGS_CACHE
    if _VALID_TAGS_CACHE is not None:
        return _VALID_TAGS_CACHE

    tags: set[str] = set()

    # 1) 优先直接问 NebulaGraph: SHOW TAGS（最权威，且结果可缓存）
    try:
        graph = _get_graph()
        res = graph.query("SHOW TAGS")
        names = None
        if isinstance(res, dict):
            names = res.get("Name") or res.get("name")
        if isinstance(names, list):
            for n in names:
                n_str = str(n).strip()
                if n_str:
                    tags.add(n_str)
    except Exception:
        tags = set()

    # 2) 回退：从 Schema 摘要中解析（摘要可能截断，仅做兜底）
    if not tags:
        summary = _get_schema_summary() or ""
        for line in summary.split("\n"):
            line = line.strip()
            if line.startswith("Tags:"):
                parts = line[len("Tags:") :].split(",")
                for p in parts:
                    name = p.strip()
                    if name:
                        tags.add(name)

    _VALID_TAGS_CACHE = tags
    return _VALID_TAGS_CACHE


def _get_valid_edges() -> set[str]:
    """获取当前 Space 中的 EdgeType 名称集合（用于白名单校验）。"""
    global _VALID_EDGES_CACHE
    if _VALID_EDGES_CACHE is not None:
        return _VALID_EDGES_CACHE

    edges: set[str] = set()
    try:
        graph = _get_graph()
        res = graph.query("SHOW EDGES")
        names = None
        if isinstance(res, dict):
            names = res.get("Name") or res.get("name")
        if isinstance(names, list):
            for n in names:
                n_str = str(n).strip()
                if n_str:
                    edges.add(n_str)
    except Exception:
        edges = set()

    if not edges:
        summary = _get_schema_summary() or ""
        for line in summary.split("\n"):
            line = line.strip()
            if line.startswith("Edges:"):
                parts = line[len("Edges:") :].split(",")
                for p in parts:
                    name = p.strip()
                    if name:
                        edges.add(name)

    _VALID_EDGES_CACHE = edges
    return _VALID_EDGES_CACHE


# 全局图实例，供工具内使用（避免每次建连接）
_graph: Optional[Any] = None


def _get_graph():
    global _graph
    if _graph is None:
        _graph = get_nebula_graph()
    return _graph


# 简单的 nGQL 结果短期缓存，减轻重复查询压力
_NGQL_CACHE: Dict[str, Dict[str, Any]] = {}
_NGQL_CACHE_TTL = 30  # 秒

# LLM 常写的边名别称映射到实际 Edge 名（可选）。
# 默认关闭以保持通用性；如需启用，设置环境变量 NEBULA_EDGE_ALIAS_ENABLE=1。
EDGE_ALIAS_MAP = {
    "calls": "apm_service_calls_apm_service",
    "has_metric": "apm_service_generates_apm_service_traffic_metric",
    "contains": "apm_service_contains_apm_service_instance",
    "runs_on": "apm_service_instance_runs_on_itim_host",
}


def _fix_edge_alias(ngql: str) -> str:
    """将 -[:calls]-> 之类的简写边名替换为实际 Edge 名。"""
    if os.environ.get("NEBULA_EDGE_ALIAS_ENABLE", "").strip().lower() not in ("1", "true", "yes"):
        return ngql
    try:
        for alias, real in EDGE_ALIAS_MAP.items():
            ngql = re.sub(
                r"-\[(?:[^:\]]*:)?`?" + re.escape(alias) + r"`?\]",
                f"-[:`{real}`]",
                ngql,
            )
    except Exception:
        return ngql
    return ngql


def _fix_order_by_alias(ngql: str) -> str:
    """修正 ORDER BY n.xxx 为 ORDER BY xxx，避免别名错误。"""
    try:
        ngql = re.sub(r"ORDER BY\s+n\.([a-zA-Z_][a-zA-Z0-9_]*)", r"ORDER BY \1", ngql)
    except Exception:
        return ngql
    return ngql


def _fix_where_single_eq(ngql: str) -> str:
    """
    将 WHERE 子句中的属性 = 值 自动修正为 ==，避免 LLM 生成 SQL 风格写法。
    尽量限制在 WHERE 子句内部，降低误伤风险。
    """
    # 更健壮的全局替换：
    # - 覆盖 AND/OR 多条件：n.x = "a" OR n.y = "b"
    # - 避免误改 <= >= != == 以及字符串内容
    try:
        # 仅替换“属性 = 值”模式，不要求必须在 WHERE 前缀里命中
        # 但会跳过 == / != / <= / >=
        pattern = re.compile(
            r"""(?ix)
            (\b[a-zA-Z_][a-zA-Z0-9_.]*\b)      # 左侧表达式（属性/变量/别名）
            \s*
            (?<![<>=!])=(?!=)                 # 单个等号：前面不是 < > = !，后面不是 =
            \s*
            (                                  # 右侧值
              "(?:[^"\\]|\\.)*"                # 双引号字符串
              |'(?:[^'\\]|\\.)*'               # 单引号字符串
              |\d+(?:\.\d+)?                   # 数字
            )
            """,
        )
        return pattern.sub(r"\1 == \2", ngql)
    except Exception:
        return ngql


def _quote_tags_edges(ngql: str) -> str:
    """为 MATCH (n:Tag) / [:Edge] 中的名称自动加反引号，降低特殊字符导致的语法错误。"""
    try:
        # :Tag -> :`Tag`
        ngql = re.sub(r":([a-zA-Z_][a-zA-Z0-9_]*)", r":`\1`", ngql)
    except Exception:
        return ngql
    return ngql


def _auto_fix_dataproperty_slash_access(ngql: str) -> str:
    """
    将 n.dataproperty/xxx 这类属性访问，自动改写为 n.`dataproperty/xxx`。

    这样可以避免触发当前环境下“必须加反引号”的硬拒绝，提升模型可用性。
    """
    try:
        if "DATAPROPERTY/" not in ngql.upper():
            return ngql
        if "`dataproperty/" in ngql:
            return ngql

        # 典型形态：<var>.dataproperty/<prop_name>
        fixed = re.sub(
            r"(\b\w+\b)\.dataproperty/([^\s\],\)\}]+)",
            r"\1.`dataproperty/\2`",
            ngql,
            flags=re.IGNORECASE,
        )
        return fixed
    except Exception:
        return ngql


def _execute_ngql(ngql: str, params: Optional[Dict[str, Any]] = None) -> str:
    """
    对所有 nGQL 执行做统一耗时统计，便于排查慢查询。
    通过在环境变量中打开 NEBULA_QA_PROFILE=1 来打印每条语句的耗时。
    :param params: 可选，传给 Nebula SessionPool.execute_parameter 的服务端参数（与 $name 占位符对应）。
    """
    start = time.time()
    # 统一规范和过滤 nGQL，限制 Space 与高风险语句
    raw = ngql.strip()
    upper = raw.upper()

    # 1) 禁止跨 Space：仅允许使用配置中的允许 Space，不允许 USE 其它 Space
    if upper.startswith("USE "):
        # 简单解析 USE <space>;
        parts = raw.split()
        if len(parts) >= 2:
            space = parts[1].strip("`\";")
            allowed = set(ALLOWED_SPACES or [])
            if allowed and space not in allowed:
                return f"执行被拒绝：当前仅允许在 Space {', '.join(sorted(allowed))} 中查询，禁止切换到 `{space}`。"

    # 2) 屏蔽明显无意义或 Nebula 不支持的探索/管理类语句，避免大量无效试探
    banned_prefixes = (
        "SHOW STATS",
        "SHOW INDEX",
        "SHOW SPACE ",
        "SHOW SPACES",
        "SHOW CURRENT SPACE",
        "SELECT ",
    )
    for bp in banned_prefixes:
        if upper.startswith(bp):
            return f"执行被拒绝：不支持执行 `{bp.strip()}` 这类管理/统计语句，请改用 DESCRIBE TAG/EDGE 或 SHOW TAGS/EDGES 获取 Schema 信息。"

    # 3) 禁止全图无条件扫描：MATCH (n) ... 且不带特定 Tag/WHERE，容易导致大范围遍历
    if upper.startswith("MATCH (N)"):
        # 允许少数明确用途的查询，如 MATCH (n) RETURN count(*) 这类整体统计
        # 如果语句中既没有 labels(n) 过滤，也没有显式 WHERE Tag 过滤，则拒绝
        if "LABELS(" not in upper and "WHERE" not in upper:
            return "执行被拒绝：不允许无条件的全图扫描 MATCH (n) 语句，请在 MATCH 中指定 Tag 或 WHERE 条件。"

    # 4) 过滤/修正部分常见但在当前 Nebula 版本中不支持的语法，避免频繁 SyntaxError

    # 4.0 参数占位符：仅当未传入服务端 params 时禁止（LLM 直接写的 $x 无法绑定会失败或注入风险）
    if params is None and re.search(r"\$[A-Za-z_][A-Za-z0-9_]*", raw):
        return (
            "执行被拒绝：execute_ngql 工具不支持在 nGQL 中使用参数占位符（如 $src、$vid）。\n"
            "请把参数替换为具体字面量，例如：\n"
            "  MATCH (n)-[r]->(m) WHERE id(n) == 'http://.../node' "
            "RETURN type(r) AS edge_type, id(m) AS target LIMIT 30。\n"
            "（内置工具 find_path_between / find_relation / find_neighbors 已在服务端使用参数绑定。）"
        )

    # 4.1 LOOKUP 语句必须显式带 YIELD 子句
    if upper.startswith("LOOKUP ON") and " YIELD " not in upper:
        return "执行被拒绝：NebulaGraph 的 LOOKUP 语句必须带 YIELD 子句，例如：LOOKUP ON tag WHERE ... YIELD vertex AS v。"

    # 4.1.b 拦截带 vertex 的 LOOKUP（日志里有 LOOKUP ... id(vertex), vertex.xxx）
    if upper.startswith("LOOKUP ON") and "VERTEX" in upper:
        return (
            "执行被拒绝：当前环境下不推荐使用 LOOKUP ... YIELD id(vertex)、vertex.xxx 这类写法。\n"
            "请改为使用 MATCH 语句，例如：\n"
            "  MATCH (n:`apm_service`) WHERE n.label == \"cast-query\""
            " RETURN id(n) AS vid, n.serviceCode, n.name。"
        )

    # 4.1.c FETCH PROP ON ... 缺少 YIELD 子句会导致 SemanticError: Missing yield clause
    if upper.startswith("FETCH PROP ON") and " YIELD " not in upper:
        return (
            "执行被拒绝：当前环境下 FETCH PROP ON 语句必须显式带 YIELD 子句，否则会报 Missing yield clause。\n"
            "请改为类似写法：\n"
            "  FETCH PROP ON apm_service \"<vid>\" "
            "YIELD properties(vertex) AS props 或列出具体属性。"
        )

    # 4.2 SHOW TAGS/EDGES 不支持直接加 LIMIT
    if (upper.startswith("SHOW TAGS") or upper.startswith("SHOW EDGES")) and " LIMIT " in upper:
        return "执行被拒绝：当前不支持在 SHOW TAGS/SHOW EDGES 语句中直接使用 LIMIT，请去掉 LIMIT。"

    # 4.3 FETCH PROP ON ... \"*\" 这类 SQL 风格写法不被支持
    if upper.startswith("FETCH PROP ON") and "\"*\"" in raw:
        return "执行被拒绝：FETCH PROP ON 语句不支持 \"*\" 这种写法，请显式列出需要的属性或使用 MATCH ... RETURN properties(n)。"

    # 4.4 含有 dataproperty/xxx 的属性访问：
    # 过去直接硬拒绝，现在先尝试自动修正为 n.`dataproperty/xxx`，减少“提醒噪声”。
    if "DATAPROPERTY/" in upper and "dataproperty/" in raw and "`dataproperty/" not in raw:
        ngql = _auto_fix_dataproperty_slash_access(ngql)
        raw = ngql.strip()
        upper = raw.upper()

    # 4.5 GROUP BY 支持（应用侧分组统计）
    # 当前 nGQL 环境不支持 GROUP BY；但为了“真正支持分组聚合语义”，
    # 针对常见的“按某列分组 + count(*)”模式，将其改写为：
    # 1) 拉取分组键的明细列（不做 GROUP BY）
    # 2) 在 Python 里 groupby/count，再按 ORDER BY / LIMIT 输出 TopN
    if " GROUP BY " in upper:
        try:
            # 仅支持 count(*) 聚合的常见写法：RETURN <group_expr> AS <group_alias>, count(*) AS <cnt_alias> ... GROUP BY <group_expr> ...
            m_ret = re.search(
                r"RETURN\s+(?P<group_expr>.+?)\s+AS\s+(?P<group_alias>[A-Za-z_][A-Za-z0-9_]*)\s*,\s*count\(\*\)\s+AS\s+(?P<cnt_alias>[A-Za-z_][A-Za-z0-9_]*)",
                ngql,
                flags=re.IGNORECASE | re.DOTALL,
            )
            if not m_ret:
                raise ValueError("unsupported group-by shape")

            group_expr = m_ret.group("group_expr").strip()
            group_alias = m_ret.group("group_alias").strip()
            cnt_alias = m_ret.group("cnt_alias").strip()

            # 解析 ORDER BY / LIMIT（用于 TopN 输出）
            m_order = re.search(
                r"ORDER\s+BY\s+(?P<col>[A-Za-z_][A-Za-z0-9_]*)\s+(?P<dir>ASC|DESC)",
                ngql,
                flags=re.IGNORECASE,
            )
            order_dir = (m_order.group("dir").upper() if m_order else "DESC")

            limits = [int(x) for x in re.findall(r"\bLIMIT\s+(\d+)\b", ngql, flags=re.IGNORECASE)]
            output_limit = limits[-1] if limits else 10

            # 取 RETURN 的起始位置作为“前缀部分”（通常是 MATCH/WHERE...）
            m_return_kw = re.search(r"\bRETURN\b", ngql, flags=re.IGNORECASE)
            if not m_return_kw:
                raise ValueError("RETURN not found")
            prefix_part = ngql[: m_return_kw.start()].strip()

            # 若 prefix_part 内已有 WHERE，则无需再额外补；否则尝试从 “WHERE ... GROUP BY” 抽取 WHERE 条件
            has_where_in_prefix = bool(re.search(r"\bWHERE\b", prefix_part, flags=re.IGNORECASE))
            where_clause = ""
            if not has_where_in_prefix:
                m_where = re.search(
                    r"\bWHERE\b(?P<where>.+?)\bGROUP\s+BY\b",
                    ngql,
                    flags=re.IGNORECASE | re.DOTALL,
                )
                if m_where:
                    where_clause = m_where.group("where").strip()

            # 拉取明细行用于分组计数
            fetch_limit = int(os.environ.get("NEBULA_QA_GROUPBY_FETCH_ROWS", "50000"))
            fetch_limit = max(1, fetch_limit)

            if has_where_in_prefix:
                raw_group_query = f"{prefix_part} RETURN {group_expr} AS {group_alias} LIMIT {fetch_limit}"
            else:
                if where_clause:
                    raw_group_query = f"{prefix_part} WHERE {where_clause} RETURN {group_expr} AS {group_alias} LIMIT {fetch_limit}"
                else:
                    raw_group_query = f"{prefix_part} RETURN {group_expr} AS {group_alias} LIMIT {fetch_limit}"

            graph = _get_graph()
            raw_group_result = graph.query(raw_group_query)

            group_vals: list[Any] = []
            if isinstance(raw_group_result, dict) and group_alias in raw_group_result:
                group_vals = raw_group_result.get(group_alias) or []

            # 统计 + 排序
            from collections import Counter

            counter = Counter(
                str(v).strip()
                for v in group_vals
                if v is not None and str(v).strip() not in ("", "__NULL__")
            )
            items = list(counter.items())
            reverse = order_dir != "ASC"
            items.sort(key=lambda x: x[1], reverse=reverse)

            top_items = items[: max(1, output_limit)]
            out_keys = [k for k, _ in top_items]
            out_counts = [v for _, v in top_items]

            truncated_note = ""
            if len(group_vals) >= fetch_limit and fetch_limit > 0:
                truncated_note = f"\n[注意] group-by 明细抓取已截断为 LIMIT={fetch_limit}，计数可能不完整。"

            res_dict = {group_alias: out_keys, cnt_alias: out_counts}
            result_text = _format_result(res_dict)
            if truncated_note:
                result_text += truncated_note
            return result_text
        except Exception:
            # 若无法稳定解析/改写，则回退到原始拒绝提示，避免把错误写进查询结果。
            return (
                "执行被拒绝：当前不支持在 nGQL 中直接使用 GROUP BY 进行聚合。\n"
                "已尝试应用侧分组统计，但该 GROUP BY 形态无法自动改写。\n"
                "建议改为：先用 MATCH/YIELD 得到需要的列，在应用侧（代码中）做分组统计，"
                "或让模型只用聚合函数（如 count(), sum()）但不要写 GROUP BY。"
            )

    # 4.6 避免使用保留字 tag 作为别名，简单替换为 tag_name
    if " AS TAG," in upper or " AS TAG " in upper:
        # 粗略替换别名，避免 SyntaxError near `tag`
        raw = raw.replace(" as tag,", " as tag_name,").replace(" AS tag,", " AS tag_name,")
        raw = raw.replace(" as tag ", " as tag_name ").replace(" AS tag ", " AS tag_name ")
        ngql = raw
        upper = ngql.upper()
    else:
        ngql = raw

    # 4.6.b ORDER BY 中不允许使用表达式（如 id(n) 或 n.prop），必须按返回列别名排序
    if " ORDER BY " in upper:
        # 简单检测是否包含点号或 id( 这类明显表达式
        order_clause = upper.split(" ORDER BY ", 1)[1]
        if "(" in order_clause or "." in order_clause:
            return (
                "执行被拒绝：当前环境下 ORDER BY 仅支持按返回列的别名排序，不支持使用 id(n)、n.prop 等表达式。\n"
                "请在 RETURN 中写出别名，例如 `RETURN id(n) AS vid`，然后使用 `ORDER BY vid`。"
            )

    # 4.7 修正 id(...) = "VID" → id(...) == "VID"（只修这一种）
    try:
        import re as _re_id
        ngql = _re_id.sub(
            r"(?i)(id\s*\([^)]*\))\s*=\s*([\"'][^\"']*[\"'])",
            r"\1 == \2",
            ngql,
        )
        upper = ngql.upper()
    except Exception:
        pass

    # NOTE:
    # nGQL 文档中提供了 OpenCypher 兼容的 labels()/keys() 等函数，
    # 同时 any(...) 也属于标准函数范畴。
    # 因此不再对 labels()/keys()/any() 进行“固定拒绝”拦截，
    # 而是交由 NebulaGraph 自身做语义/语法校验，减少误拦截导致的 tool_result 噪声。

    # 4.6.b ORDER BY id(n) 这类表达式在当前环境下不被允许，只能按列名排序
    if "ORDER BY ID(" in upper:
        return (
            "执行被拒绝：当前不支持在 ORDER BY 中直接使用表达式 id(n)，只能按返回列的别名排序。\n"
            "请改为：在 RETURN 中写 `id(n) AS vid`，然后使用 `ORDER BY vid`。"
        )

    # 4.8 进一步自动修正：边别名 / WHERE 单等号 / ORDER BY n.xxx / Tag & Edge 反引号
    try:
        ngql = _fix_edge_alias(ngql)
        ngql = _fix_where_single_eq(ngql)
        ngql = _fix_order_by_alias(ngql)
        ngql = _quote_tags_edges(ngql)
        # 修正可能触发语法错误的别名（例如：type(r) AS edge）
        ngql = re.sub(r"(?i)\bAS\s+`?edge`?\b", "AS edge_type", ngql)
        upper = ngql.upper()

        # 4.8.a 校验 Tag / Edge 是否存在于已知 Schema 中（分别校验，避免把 Edge 当成 Tag 误杀）
        used_tags = set(m.group(1) for m in re.finditer(r"\(\s*\w+\s*:\s*`([^`]+)`", ngql))
        # Edge type 可能出现在：
        #   - -[:`edge_type`]- / -[:`edge_type`]-> ...
        #   - -[e:`edge_type`]- / -[e:`edge_type`]-> ...
        used_edges = set(
            m.group(1)
            for m in re.finditer(r"\[\s*(?:[^\]:]+:)?\s*`([^`]+)`\s*\]", ngql)
        )

        valid_tags = _get_valid_tags()
        if valid_tags and used_tags:
            invalid_tags = [t for t in used_tags if t not in valid_tags]
            if invalid_tags:
                return (
                    "执行被拒绝：以下 Tag 名称不在当前 Schema 中，请先调用 get_schema_summary/SHOW TAGS 确认："
                    f" {', '.join(sorted(set(invalid_tags)))}"
                )

        valid_edges = _get_valid_edges()
        if valid_edges and used_edges:
            invalid_edges = [e for e in used_edges if e not in valid_edges]
            if invalid_edges:
                return (
                    "执行被拒绝：以下 EdgeType 名称不在当前 Schema 中，请先调用 get_schema_summary/SHOW EDGES 确认："
                    f" {', '.join(sorted(set(invalid_edges)))}"
                )
    except Exception:
        pass

    # 5) 简单结果缓存：相同 nGQL + 相同 params 在 30 秒内直接复用结果
    cache_key = hashlib.md5(
        (ngql + json.dumps(params or {}, ensure_ascii=False, sort_keys=True)).encode("utf-8")
    ).hexdigest()
    now = time.time()
    entry = _NGQL_CACHE.get(cache_key)
    if entry and now - entry.get("time", 0) < _NGQL_CACHE_TTL:
        return entry.get("result", "查询结果为空")

    try:
        graph = _get_graph()
        rs = graph.execute(ngql, params or {})
        if not rs.is_succeeded():
            return f"执行失败: {rs.error_msg()}"
        raw_result = resultset_to_primitive_columns(rs)
        result_text = _format_result(raw_result)
        # 可视化轨迹：GET SUBGRAPH 优先用 dict_for_vis；否则用列式规则；再退回 dict_for_vis（如 RETURN p）
        max_nodes = int(os.environ.get("NEBULA_QA_GRAPH_TRAVERSAL_MAX_NODES", "40"))
        max_edges = int(os.environ.get("NEBULA_QA_GRAPH_TRAVERSAL_MAX_EDGES", "60"))
        graph_payload: Optional[Dict[str, Any]] = None
        if "GET SUBGRAPH" in ngql.upper() and "VERTICES" in ngql.upper():
            try:
                vis = rs.dict_for_vis()
                if (vis.get("nodes_count") or 0) + (vis.get("edges_count") or 0) > 0:
                    graph_payload = normalize_dict_for_vis_to_traversal(
                        vis, max_nodes=max_nodes, max_edges=max_edges
                    )
            except Exception:
                graph_payload = None
        if graph_payload is None:
            graph_payload = _build_graph_traversal_payload(raw_result)
        if graph_payload is None or (
            not graph_payload.get("nodes") and not graph_payload.get("edges")
        ):
            try:
                vis = rs.dict_for_vis()
                if (vis.get("nodes_count") or 0) + (vis.get("edges_count") or 0) > 0:
                    graph_payload = normalize_dict_for_vis_to_traversal(
                        vis, max_nodes=max_nodes, max_edges=max_edges
                    )
            except Exception:
                pass
        if graph_payload and (graph_payload.get("nodes") or graph_payload.get("edges")):
            max_chars = int(os.environ.get("NEBULA_QA_GRAPH_TRAVERSAL_MAX_JSON_CHARS", "8000"))
            payload_json = json.dumps(graph_payload, ensure_ascii=False, separators=(",", ":"))
            if len(payload_json) <= max_chars:
                result_text = (
                    result_text
                    + "\n<!--graph_traversal:" + payload_json + "-->"
                )
        _NGQL_CACHE[cache_key] = {"time": now, "result": result_text}
        return result_text
    except Exception as e:
        return f"执行失败: {e}"
    finally:
        elapsed = (time.time() - start) * 1000
        # 统计到全局 PROFILE_STATS（若开启）
        global _PROFILE_STATS
        if _PROFILE_STATS is not None:
            _PROFILE_STATS["nGQL_calls"] = _PROFILE_STATS.get("nGQL_calls", 0) + 1
            _PROFILE_STATS["nGQL_ms_total"] = _PROFILE_STATS.get("nGQL_ms_total", 0.0) + elapsed
            # 粗略认为包含 ORDER BY 的为“业务查询”（结果排序类），方便你单独观察
            if "ORDER BY" in ngql.upper():
                _PROFILE_STATS["nGQL_business_calls"] = _PROFILE_STATS.get("nGQL_business_calls", 0) + 1
                _PROFILE_STATS["nGQL_business_ms_total"] = _PROFILE_STATS.get("nGQL_business_ms_total", 0.0) + elapsed

        if os.environ.get("NEBULA_QA_PROFILE") in ("1", "true", "TRUE", "True"):
            # 简单截断 ngql，避免日志过长
            snippet = ngql.replace("\n", " ")[:200]
            print(f"[PROFILE][nGQL] {elapsed:.1f} ms | {snippet}", file=__import__("sys").stderr)

            
def _make_tools():
    """构建 Agent 可调用的通用 Skill。"""

    @tool
    def find_entity(tag: str, filters: Dict[str, Any], limit: int = 20, match_mode: str = "and") -> str:
        """
        根据属性查找实体。
        :param tag: 实体类型 (Tag)，参考 Schema (如 person, project, department)。
        :param filters: 过滤条件字典，如 {"name": "黄哲"} 或 {"label": "业务协调单"}。为空则返回该 Tag 下前 limit 个实体。
        :param limit: 最多返回实体数，默认 20。多实体场景可适当增大以便后续用 select_entities_for_question 筛选。
        :return: 符合条件的实体列表（包含属性）。
        """
        try:
            # 先做一层 Tag 白名单校验，避免 LLM 乱造 Tag（如“服务”“超时”“*”等）
            valid_tags = _get_valid_tags()
            tag_norm = (tag or "").strip()
            if valid_tags and tag_norm not in valid_tags:
                return f"find_entity: Tag `{tag_norm}` 不在已知 Schema Tags 中（{', '.join(sorted(valid_tags))}）。请先调用 get_schema_summary 或改用其中列出的 Tag 名称。"

            ngql = build_find_entity_ngql(tag, filters, limit=limit, match_mode=match_mode)
            return _execute_ngql(ngql)
        except Exception as e:
            return f"查询失败: {e}"

    @tool
    def search_entities_by_name(name: str, limit: int = 20, fuzzy: bool = True) -> str:
        """
        【通用名称搜索】当不知道实体的 Tag，或名称可能落在多个常见字段（name/label/serviceCode/aliasName/instNameCn）时使用。
        返回包含 vid 与若干标识字段的结果，便于后续再用 find_entity / find_path_between 精确查询。
        """
        try:
            q = (name or "").strip()
            if not q:
                return "search_entities_by_name: name 不能为空"
            limit_int = int(limit) if isinstance(limit, int) or str(limit).isdigit() else 20
            limit_int = max(1, min(limit_int, 50))

            s = q.replace("'", "\\'")

            # 为避免“Column xxx not found”，这里按 Tag 逐个查询，并且只使用该 Tag 实际存在的属性
            # 先拿到所有 Tag，再用 DESCRIBE TAG 缓存属性清单。
            # 兼容运维业务图 + OWL/本体图：同时覆盖 name/label/uri/value 等常见字段
            common_props = ["uri", "label", "name", "serviceCode", "aliasName", "instNameCn", "comment", "value"]

            # 简单缓存：tag -> set(props)
            global _TAG_PROPS_CACHE
            try:
                _TAG_PROPS_CACHE  # type: ignore[name-defined]
            except Exception:
                _TAG_PROPS_CACHE = {}  # type: ignore[name-defined]

            def _get_tag_props(tag_name: str) -> set[str]:
                cache = _TAG_PROPS_CACHE  # type: ignore[name-defined]
                if tag_name in cache:
                    return cache[tag_name]
                props: set[str] = set()
                try:
                    g = _get_graph()
                    desc = g.query(f"DESCRIBE TAG `{tag_name}`")
                    if isinstance(desc, dict) and "Field" in desc and isinstance(desc["Field"], list):
                        for f in desc["Field"]:
                            fs = str(f).strip()
                            if fs:
                                props.add(fs)
                except Exception:
                    props = set()
                cache[tag_name] = props
                return props

            tags = sorted(_get_valid_tags() or [])
            if not tags:
                return "search_entities_by_name: 当前 Space 未能获取到任何 Tag（SHOW TAGS 为空或失败）。"

            results = []
            remaining = limit_int
            for tag_name in tags:
                if remaining <= 0:
                    break
                props = _get_tag_props(tag_name)
                usable = [p for p in common_props if p in props]
                if not usable:
                    continue

                if fuzzy:
                    conds = [f"n.`{tag_name}`.`{p}` CONTAINS '{s}'" for p in usable]
                else:
                    conds = [f"n.`{tag_name}`.`{p}` == '{s}'" for p in usable]
                where_clause = " OR ".join(conds)

                # 返回时也只取可用字段，避免 RETURN 报错
                ret_cols = ["id(n) AS vid", f"'{tag_name}' AS tag"]
                for p in usable:
                    ret_cols.append(f"n.`{tag_name}`.`{p}` AS `{p}`")
                ret = ", ".join(ret_cols)

                ngql = (
                    f"MATCH (n:`{tag_name}`) "
                    f"WHERE {where_clause} "
                    f"RETURN {ret} "
                    f"LIMIT {remaining}"
                )
                text = _execute_ngql(ngql)
                if text and "查询结果为空" not in text and "执行失败" not in text and "执行被拒绝" not in text:
                    results.append(text)
                    # 这里无法准确解析行数，粗略减少 remaining，避免无限扩张
                    remaining = max(0, remaining - 5)

            return "\n\n".join(results) if results else "search_entities_by_name: 未找到匹配的实体。"
        except Exception as e:
            return f"search_entities_by_name 失败: {e}"

    @tool
    def find_relation(source_ids: list[str], edge_type: str, target_tag: Optional[str] = None, direction: str = "BOTH") -> str:
        """
        查找实体的关联关系。
        :param source_ids: 起点实体的 ID 列表 (VID)。
        :param edge_type: 关系类型 (EdgeType)，参考 Schema (如 managed_by, works_for, participates_in)。
        :param target_tag: (可选) 目标实体的类型过滤。
        :param direction: 关系方向，"OUT" (出), "IN" (入), "BOTH" (双向，默认)。
        :return: 关联的目标实体列表。
        """
        try:
            # 回退到 v4 稳定路径：不走 execute_parameter(list)。
            # 线上实测在某些 nebula3 版本中，list 参数绑定会触发 `'list' object has no attribute 'write'`。
            ngql = build_find_relation_ngql(source_ids, edge_type, direction, target_tag)
            return _execute_ngql(ngql)
        except Exception as e:
            return f"查询失败: {e}"
            
    @tool
    def find_edge_instances(
        source_ids: list[str],
        edge_type: str,
        edge_property_filters: Optional[Dict[str, Any]] = None,
        direction: str = "BOTH",
        target_tag: Optional[str] = None,
        limit: int = 30,
    ) -> str:
        """
        通用边实例查询：通过边属性过滤（解决共享边 property_uri 区分语义的问题）。
        返回结果用于前端可视化抽取 nodes/edges。
        """
        try:
            ngql = build_find_edge_instances_ngql(
                source_ids=source_ids,
                edge_type=edge_type,
                edge_property_filters=edge_property_filters,
                direction=direction,
                target_tag=target_tag,
                limit=limit,
            )
            return _execute_ngql(ngql)
        except Exception as e:
            return f"边实例查询失败: {e}"

    @tool
    def explore_schema_triples(source_ids: list[str], steps: int = 2, query_for_pruning: str = "") -> str:
        """
        探查实体的周围语义结构（返回 Schema 三元组）。
        用于了解图谱结构，辅助生成最终 nGQL。
        :param source_ids: 起点实体 VID 列表。
        :param steps: 探查深度，默认 2。
        :param query_for_pruning: (可选) 用户当前的问题。如果提供，将使用 LLM 自动裁剪不相关的子图路径。
        :return: 结构描述 (SrcTag)-[Edge]->(DstTag)。
        """
        # 保护逻辑：起点实体列表为空时，直接返回提示，而不是拼接 id(n) IN [] 的非法 nGQL
        if not source_ids:
            return "探索失败：起点实体列表为空（source_ids = []）。可能是上一步 find_entity 没有查到任何节点，请先确认实体名称和 Tag 是否正确。"
        # 优先尝试 UNWIND 方式获取纯结构
        result_text = ""
        try:
            ngql = build_schema_triples_ngql(source_ids, steps)
            res = _execute_ngql(ngql)
            # 简单检查结果是否有效（非错误且非空）
            if "SyntaxError" not in str(res) and "SemanticError" not in str(res) and "execution failed" not in str(res).lower():
                result_text = f"语义结构 (Schema Triples):\n{res}"
        except:
            pass
        
        if not result_text:
            # 回退：获取路径
            try:
                ngql = build_explore_paths_ngql(source_ids, steps)
                res = _execute_ngql(ngql)
                result_text = f"子图路径:\n{res}"
            except Exception as e:
                return f"探查失败: {e}"
        
        # 自动裁剪（如果请求）
        if query_for_pruning and len(result_text) > 500:
            pruned = prune_graph_context_by_llm(result_text, query_for_pruning)
            if pruned and len(pruned) < len(result_text):
                return f"[已裁剪] {pruned}"
        
        return result_text



    @tool
    def execute_ngql(ngql: str) -> str:
        """
        执行任意 nGQL 语句并返回结果。
        请在探查结构后，使用此工具执行最终生成的查询。
        禁止执行 DROP/DELETE SPACE/CREATE SPACE 等写库、删库语句。
        """
        ngql_upper = ngql.strip().upper()
        for kw in ("DROP ", "DELETE SPACE", "CREATE SPACE", "RECOVER SPACE", "ALTER SPACE", "SUBMIT JOB"):
            if kw in ngql_upper:
                return f"执行被拒绝：不允许包含 {kw.strip()} 的写库/管理类操作，请仅使用查询类 nGQL（如 MATCH、GO、LOOKUP、RETURN 等）。"
        return _execute_ngql(ngql)

    @tool
    def aggregate_by_metric(tag: str, metric_property: str, order: str = "DESC", limit: int = 10) -> str:
        """
        对指定 Tag 的实体按某个数值型属性进行排序，返回 TopN 结果。
        适用于包含「top N」「最大/最小」「按…排序」等关键词的聚合类问题，例如：
        - “三秒超时率较大的服务 top10”
        - “按平均响应时长从大到小列出前 5 个接口”
        仅支持指标属性直接挂在该 Tag 上的场景；更复杂的“服务-指标”拆分建模时，请先用 get_schema_summary 理解 Tag/Edge 关系，再自行用 execute_ngql 编写 MATCH 语句。
        :param tag: 实体类型 (Tag)，如 "APMService"、"APMServiceTrafficMetric"。
        :param metric_property: 数值属性名，如 "threeSecondTimeoutRate"、"averageResponseDuration"。
        :param order: 排序方向，可选 "DESC"（从大到小）或 "ASC"（从小到大），默认 "DESC"。
        :param limit: 返回记录数，默认 10。
        """
        try:
            order_norm = (order or "DESC").strip().upper()
            if order_norm not in ("ASC", "DESC"):
                order_norm = "DESC"
            limit_int = int(limit) if isinstance(limit, int) or str(limit).isdigit() else 10
            # 简化假设：metric_property 直接属于该 Tag。
            # 注意：NebulaGraph 的 ORDER BY 只能按列别名排序，因此这里使用 value 别名。
            # 返回更直观的字段，便于直接阅读。
            # 注意：不同 Space/Schema 下字段可能不同，因此这里使用 n.`tag`.`prop` 访问，
            # 并在返回里尽量包含常见的标识字段（若不存在会在执行阶段报错，此时应先 DESCRIBE TAG 再调整）。
            ngql = (
                f"MATCH (n:`{tag}`) "
                f"WHERE n.`{tag}`.`{metric_property}` IS NOT NULL "
                f"RETURN id(n) AS vid, "
                f"       n.`{tag}`.`label` AS label, "
                f"       n.`{tag}`.`name` AS name, "
                f"       n.`{tag}`.`serviceCode` AS serviceCode, "
                f"       n.`{tag}`.`{metric_property}` AS value "
                f"ORDER BY value {order_norm} LIMIT {limit_int}"
            )
            return _execute_ngql(ngql)
        except Exception as e:
            return f"聚合查询失败: {e}"

    @tool
    def top_services_by_datatype_property(
        datatype_property: str,
        order: str = "DESC",
        limit: int = 10,
        fetch_metric_rows: int = 5000,
    ) -> str:
        """
        针对 OWL 的数据类型属性指标做服务 TopN（不限定具体指标名称）。

        适用数据形态：
        - 指标语义来自 `owl_datatype_property`（datatype_property.label / datatype_property.uri）
        - 数值通常通过 `data_property_value` 边承载（edge.property_uri 指向该 dataproperty）
        - 数值载体为 `literal_node.value`

        实现策略：
        1) 定位 dataproperty 的 uri
        2) 查询所有 metric（owl_instance）在该 dataproperty 下的 value，按 value 排序取前若干
        3) 将 metric 节点映射到上游服务（object_property_assertion 一跳）；若找不到则把 metric 视为服务
        4) 对同一服务取最大值并输出 TopN
        """
        try:
            dp = (datatype_property or "").strip()
            if not dp:
                return "top_services_by_datatype_property: datatype_property 不能为空。"

            order_norm = (order or "DESC").strip().upper()
            if order_norm not in ("ASC", "DESC"):
                order_norm = "DESC"

            limit_int = int(limit) if isinstance(limit, int) or str(limit).isdigit() else 10
            limit_int = max(1, limit_int)
            fetch_rows_int = int(fetch_metric_rows) if isinstance(fetch_metric_rows, int) or str(fetch_metric_rows).isdigit() else 5000
            fetch_rows_int = max(limit_int, fetch_rows_int)

            def _esc(s: str) -> str:
                return str(s).replace("'", "\\'")

            graph = _get_graph()

            # 1) 定位 dataproperty uri
            dp_uri = dp
            if not dp.startswith("http://") and not dp.startswith("https://"):
                dp_label_like = _esc(dp)
                dp_res = graph.query(
                    "MATCH (dp:owl_datatype_property) "
                    f"WHERE dp.label CONTAINS '{dp_label_like}' OR dp.uri CONTAINS '{dp_label_like}' "
                    "RETURN dp.uri AS dp_uri LIMIT 5"
                )
                if isinstance(dp_res, dict) and dp_res.get("dp_uri"):
                    dp_uri = str(dp_res["dp_uri"][0])
                else:
                    return f"未找到 dataproperty：{dp}"

            dp_uri_esc = _esc(dp_uri)

            # 2) 查询 metric -> dataproperty -> literal(value)
            metric_vids: list[str] = []
            metric_values: list[Any] = []

            # 优先尝试 toFloat 排序（保证数值 TopN）
            ngql_metric_float = (
                "MATCH (m:owl_instance)-[dv:data_property_value]->(lit:literal_node) "
                f"WHERE dv.property_uri == '{dp_uri_esc}' AND lit.value IS NOT NULL "
                "RETURN id(m) AS metric_vid, lit.value AS raw_value, toFloat(lit.value) AS value "
                f"ORDER BY value {order_norm} LIMIT {fetch_rows_int}"
            )
            try:
                res = graph.query(ngql_metric_float)
                if isinstance(res, dict) and res.get("metric_vid") is not None:
                    metric_vids = [str(x) for x in (res.get("metric_vid") or [])]
                    metric_values = list(res.get("value") or [])
            except Exception:
                metric_vids = []
                metric_values = []

            # 回退：如果 toFloat 不可用或结果空，改为拉取 raw_value 再 Python 排序
            if not metric_vids:
                ngql_metric_raw = (
                    "MATCH (m:owl_instance)-[dv:data_property_value]->(lit:literal_node) "
                    f"WHERE dv.property_uri == '{dp_uri_esc}' AND lit.value IS NOT NULL "
                    f"RETURN id(m) AS metric_vid, lit.value AS raw_value LIMIT {fetch_rows_int}"
                )
                res = graph.query(ngql_metric_raw)
                if isinstance(res, dict) and res.get("metric_vid") is not None:
                    metric_vids = [str(x) for x in (res.get("metric_vid") or [])]
                    metric_values = list(res.get("raw_value") or [])

            if not metric_vids:
                return f"未找到指标值：dataproperty={dp_uri}"

            # Python 排序（当 metric_values 可能是字符串时）
            def _to_float(x: Any) -> Optional[float]:
                try:
                    if x is None:
                        return None
                    return float(str(x).strip())
                except Exception:
                    return None

            scored: list[tuple[str, float]] = []
            for vid, val in zip(metric_vids, metric_values):
                f = _to_float(val)
                if f is None:
                    continue
                scored.append((vid, f))

            if not scored:
                return f"指标值无法解析为数值：dataproperty={dp_uri}"

            reverse = order_norm == "DESC"
            scored.sort(key=lambda x: x[1], reverse=reverse)
            top_scored = scored[: max(1, min(fetch_rows_int, 5 * limit_int))]

            top_metric_vids = [vid for vid, _ in top_scored]
            metric_value_map = {vid: v for vid, v in top_scored}

            # 3) 将 metric 映射到服务：object_property_assertion 一跳
            vids_clause = ", ".join(f"'{_esc(v)}'" for v in top_metric_vids)
            ngql_svc = (
                "MATCH (svc:owl_instance)-[op:object_property_assertion]-(m:owl_instance) "
                f"WHERE id(m) IN [{vids_clause}] "
                "RETURN id(m) AS metric_vid, svc.uri AS service_uri, svc.label AS service_label "
                f"LIMIT {max(50, 5 * limit_int)}"
            )
            svc_res = graph.query(ngql_svc)

            svc_rows: list[dict[str, Any]] = []
            if isinstance(svc_res, dict) and svc_res.get("metric_vid") is not None:
                metric_col = svc_res.get("metric_vid") or []
                su_uri_col = svc_res.get("service_uri") or []
                su_label_col = svc_res.get("service_label") or []
                for i in range(min(len(metric_col), len(su_uri_col), len(su_label_col))):
                    mvid = str(metric_col[i]).strip()
                    if not mvid or mvid not in metric_value_map:
                        continue
                    svc_rows.append(
                        {
                            "metric_vid": mvid,
                            "service_uri": su_uri_col[i],
                            "service_label": su_label_col[i],
                        }
                    )

            # 4) 若找不到上游服务，则退化：metric 自身当服务
            if not svc_rows:
                ngql_metric_as_service = (
                    "MATCH (m:owl_instance) "
                    f"WHERE id(m) IN [{vids_clause}] "
                    "RETURN id(m) AS metric_vid, m.uri AS service_uri, m.label AS service_label "
                    f"LIMIT {max(50, 5 * limit_int)}"
                )
                svc_res = graph.query(ngql_metric_as_service)
                if isinstance(svc_res, dict) and svc_res.get("metric_vid") is not None:
                    metric_col = svc_res.get("metric_vid") or []
                    su_uri_col = svc_res.get("service_uri") or []
                    su_label_col = svc_res.get("service_label") or []
                    for i in range(min(len(metric_col), len(su_uri_col), len(su_label_col))):
                        mvid = str(metric_col[i]).strip()
                        if not mvid or mvid not in metric_value_map:
                            continue
                        svc_rows.append(
                            {
                                "metric_vid": mvid,
                                "service_uri": su_uri_col[i],
                                "service_label": su_label_col[i],
                            }
                        )

            service_best: dict[str, tuple[str, float]] = {}
            for row in svc_rows:
                mvid = row["metric_vid"]
                val = metric_value_map.get(mvid)
                if val is None:
                    continue
                su_uri = str(row.get("service_uri") or "").strip()
                su_label = str(row.get("service_label") or "").strip()
                if not su_uri:
                    su_uri = f"__metric_service__:{mvid}"
                old = service_best.get(su_uri)
                if old is None:
                    service_best[su_uri] = (su_label, val)
                else:
                    _, old_val = old
                    if reverse and val > old_val:
                        service_best[su_uri] = (su_label, val)
                    if not reverse and val < old_val:
                        service_best[su_uri] = (su_label, val)

            if not service_best:
                return f"未能从 metric 映射到服务：dataproperty={dp_uri}"

            service_items = [(uri, lbl, v) for uri, (lbl, v) in service_best.items()]
            service_items.sort(key=lambda x: x[2], reverse=reverse)
            top_services = service_items[:limit_int]

            lines = [f"dataproperty={dp_uri}，order={order_norm}"]
            for i, (uri, lbl, v) in enumerate(top_services, start=1):
                lbl_show = lbl if lbl else uri
                lines.append(f"{i}. {lbl_show} | value={v} | uri={uri}")
            return "\n".join(lines)
        except Exception as e:
            return f"top_services_by_datatype_property 失败: {e}"

    @tool
    def get_schema_summary() -> str:
        """获取图谱的 Schema 摘要（包含哪些 Tag、Edge 及其核心属性）。当不确定 Tag/Edge 名称时调用。"""
        return _get_schema_summary()

    @tool
    def select_entities_for_question(entity_result: str, query: str) -> str:
        """
        当 find_entity 返回多个实体时，根据用户问题筛选出与问题相关的实体 VID 列表。
        :param entity_result: find_entity 的完整返回文本（可能包含多行、多个实体）。
        :param query: 用户当前的自然语言问题。
        :return: JSON 数组字符串，如 ["vid1", "vid2"]，可直接解析后作为后续路径/关系查询的 source_ids。
        """
        import json as _json
        try:
            vids = _select_entities_for_question(entity_result, query)
            return _json.dumps(vids, ensure_ascii=False)
        except Exception as e:
            # 工具约定必须返回“VID 数组 JSON”，避免下游解析失败
            return _json.dumps([], ensure_ascii=False)

    @tool
    def find_path_between(source_ids: list[str], target_ids: list[str], max_hops: int = 5) -> str:
        """
        查询「两组实体之间」的路径，适用于用户问“A 和 B 之间有什么关系/路径”“A 与 B 的合作项目”等。
        :param source_ids: 起点实体 VID 列表（如 A 的 VID）。
        :param target_ids: 终点实体 VID 列表（如 B 的 VID）。
        :param max_hops: 路径最大跳数，默认 5。
        :return: 路径查询结果（路径上的点与边）。
        """
        if not source_ids or not target_ids:
            return "find_path_between 需要 source_ids 与 target_ids 均非空。请先用 find_entity 分别定位两端实体。"
        try:
            # 回退到 v4 稳定路径：避免 list 参数绑定引发 nebula3 thrift 写流异常。
            ngql = build_find_path_between_ngql(source_ids, target_ids, max_hops=max_hops)
            return _execute_ngql(ngql)
        except Exception as e:
            return f"路径查询失败: {e}"

    @tool
    def find_neighbors(source_ids: list[str], edge_type: Optional[str] = None, limit: int = 30) -> str:
        """
        查询实体的一跳邻居，适合在“路径为空”或“想先看有哪些边可走”时使用。
        :param source_ids: 起点实体 VID 列表（至少 1 个）。
        :param edge_type: 可选，限制边类型（如 has_domain / type_of）。
        :param limit: 返回上限，默认 30。
        """
        if not source_ids:
            return "find_neighbors 需要非空 source_ids。"
        try:
            # 回退到 v4 稳定路径。
            ngql = build_get_neighbors_ngql(source_ids, limit=max(1, int(limit)))
            if edge_type:
                e = str(edge_type).replace("`", "").replace("'", "\\'")
                safe_ids = [str(v).replace("'", "\\'") for v in source_ids]
                ids_clause = ", ".join([f"'{v}'" for v in safe_ids])
                ngql = (
                    f"MATCH (n)-[e]-(m) WHERE id(n) IN ["
                    + ids_clause
                    + f"] AND type(e) == '{e}' "
                    + f"RETURN id(startNode(e)) AS from_id, "
                    + f"type(e) AS edge_type, "
                    + f"id(endNode(e)) AS to_id, "
                    + f"properties(endNode(e)) AS to_props "
                    + f"LIMIT {max(1, int(limit))}"
                )
            return _execute_ngql(ngql)
        except Exception as e:
            return f"邻居查询失败: {e}"

    @tool
    def count_edge_instances(edge_type: str, source_tag: Optional[str] = None) -> str:
        """
        统计某类边在当前 Space 的实例数量；可选按 source_tag 限制起点类型。
        用于先判断“这类边有没有数据”，避免走空路径。
        """
        et = (edge_type or "").strip()
        if not et:
            return "count_edge_instances: edge_type 不能为空。"
        try:
            if source_tag:
                st = str(source_tag).strip().replace("`", "")
                ngql = f"MATCH (a:`{st}`)-[e:`{et}`]-(b) RETURN count(*) AS cnt"
            else:
                ngql = f"MATCH (a)-[e:`{et}`]-(b) RETURN count(*) AS cnt"
            return _execute_ngql(ngql)
        except Exception as e:
            return f"边计数失败: {e}"

    @tool
    def top_degree_columns(limit: int = 10) -> str:
        """
        查看外键网络中度最高的字段（基于 DegreeStatic 结果）。
        仅在当前图空间已存在 algo_degree Tag 且已写入 degree/inDegree/outDegree 时有效。
        """
        try:
            limit_int = int(limit) if isinstance(limit, int) or str(limit).isdigit() else 10
            ngql = (
                "MATCH (c:Column) "
                "WHERE c.algo_degree.degree IS NOT NULL "
                "RETURN id(c) AS vid, "
                "       c.name AS name, "
                "       c.algo_degree.degree AS degree, "
                "       c.algo_degree.inDegree AS in_degree, "
                "       c.algo_degree.outDegree AS out_degree "
                f"ORDER BY degree DESC LIMIT {limit_int}"
            )
            return _execute_ngql(ngql)
        except Exception as e:
            return f"查询失败: {e}"

    @tool
    def top_degree_tables(limit: int = 10) -> str:
        """
        查看外键网络中度最高的表（基于 DegreeStatic 结果）。
        仅在当前图空间已存在 algo_degree Tag 且已写入 degree/inDegree/outDegree 时有效。
        """
        try:
            limit_int = int(limit) if isinstance(limit, int) or str(limit).isdigit() else 10
            ngql = (
                "MATCH (t:Table) "
                "WHERE t.algo_degree.degree IS NOT NULL "
                "RETURN id(t) AS vid, "
                "       t.name AS name, "
                "       t.algo_degree.degree AS degree, "
                "       t.algo_degree.inDegree AS in_degree, "
                "       t.algo_degree.outDegree AS out_degree "
                f"ORDER BY degree DESC LIMIT {limit_int}"
            )
            return _execute_ngql(ngql)
        except Exception as e:
            return f"查询失败: {e}"

    return [
        find_entity,
        search_entities_by_name,
        find_relation,
        find_edge_instances,
        find_neighbors,
        count_edge_instances,
        explore_schema_triples,
        aggregate_by_metric,
        top_services_by_datatype_property,
        execute_ngql,
        get_schema_summary,
        select_entities_for_question,
        find_path_between,
    ]


SYSTEM_PROMPT = """你是 NebulaGraph 图库问答助手。
你的目标是：先用工具理解当前 Space 的 Schema 与实体，再生成并执行正确的 nGQL，最后用自然语言回答。

重要：工具返回内容里可能包含用于前端可视化的注释块 `<!--graph_traversal: ...-->`。
这只是 UI 数据，不参与推理；忽略该注释块本身，只基于正常查询结果回答问题。

当前 Space 的 Schema 摘要：
{schema_summary}

## 核心策略：分步探查与生成（尽量 6 步内完成）

### 1) 理解 Schema（必做）
- 在编写任何 nGQL 之前，**必须**先调用 `get_schema_summary`，确认当前 Space 存在的 Tag、Edge 以及常用属性名。
- 如需更细的属性列表，可用 `execute_ngql` 执行：
  - `SHOW TAGS` / `SHOW EDGES`
  - `DESCRIBE TAG `TagName`` / `DESCRIBE EDGE `EdgeName``

### 2) 定位实体（拿到 VID）
- **实体查找必须优先使用工具**：先用 `find_entity(tag, filters, limit, match_mode)` 定位实体并获得 VID，避免手写包含多个 OR 条件的 WHERE。
- 当不确定 Tag，或名称可能分散在多个常见字段时，优先使用 `search_entities_by_name(name, limit, fuzzy)`。
- 如果返回多个实体且问题指向其中某些，可调用 `select_entities_for_question(entity_result, query)` 得到 VID 列表（JSON 数组）。

### 3) 关系与路径
- 问题明确是 “A 与 B 之间有什么关系/路径”：分别定位 A、B 的 VID，然后用 `find_path_between(source_ids, target_ids, max_hops)` 直接查路径。
- 若需要先了解某个实体周围有哪些连接类型/方向：用 `explore_schema_triples(source_ids, steps)` 获取结构三元组，再据此编写 MATCH 查询。
- 如果路径为空，先用 `find_neighbors` 看一跳边类型，再用 `count_edge_instances` 判断候选 EdgeType 是否有实例，再重新走路径。

### 3.1) OWL/本体场景补充策略（重要）
- 优先把用户提到的“中文名/术语”映射到 `label`，把“完整 URI”映射到 `uri`。
- 当用户问“X 与 Y 的关系/路径”时，先定位两端 URI/VID，再查路径；若路径为空，先验证边是否有数据（`count_edge_instances`）。
- 若用户只给一个实体，先用 `find_neighbors` 展示其一跳邻居，再决定是否扩展到多跳。

### 3.2) 用户消息开头的「图谱先验信息」块（向量/规则召回注入）
- 若用户消息以 `【图谱先验信息` 开头，其中列出的 VID 与三元组是**上游召回线索**，**不是**权威真值。
- **不得盲信**：必须用工具在 Nebula 中验证；若与图库不一致，以图库查询结果为准，并在自然语言回答中简要说明（例如先验某边存在但查询无实例）。
- **可能不完整**：问题涉及的其它实体/关系仍要通过 `search_entities_by_name` / `find_entity` / `find_neighbors` 等补全。
- **仍要遵守 Schema**：先验里的 EdgeType/属性名若与当前 Space 不符，先 `get_schema_summary` 或 `SHOW EDGES` 校正后再查。

### 4) 聚合 / 排序 / TopN
- 如果问题包含 TopN/排序/最大最小等关键词：优先用 `aggregate_by_metric(tag, metric_property, order, limit)`（指标在节点属性上）。
- 若指标是 OWL 数据类型属性指标，其数值通过 `data_property_value` 边关联 `literal_node.value`，则优先用 `top_services_by_datatype_property(datatype_property, order, limit)`（先取指标数值，再映射到服务节点）。
- 若工具无法覆盖（例如指标在关联节点上），则在理解 Schema 后手写 MATCH + ORDER BY，并用 `execute_ngql` 执行。

### 5) 执行与回答
- 用 `execute_ngql` 执行最终 nGQL。
- 输出结果后，用自然语言给出结论（除非用户要求返回 nGQL）。

## nGQL 编写指南（通用模板）

- **匹配节点**：`MATCH (n:`TagName`) WHERE n.`prop` == "value" RETURN id(n) AS vid LIMIT 20`
- **匹配关系**：`MATCH (a:`TagA`)-[:`EdgeType`]->(b:`TagB`) WHERE ... RETURN id(a) AS a_vid, id(b) AS b_vid LIMIT 50`
- **路径查询**：`MATCH p=(a)-[*1..K]-(b) WHERE id(a) IN ["vidA"] AND id(b) IN ["vidB"] RETURN p LIMIT 20`
- **聚合排序**：`MATCH (n:`Tag`) WHERE n.`metric` IS NOT NULL RETURN n.`metric` AS value ORDER BY value DESC LIMIT N`

### 常见语法注意
- **等值比较**：用 `==`，不要用 `=`
- **参数占位符**：不要使用 `$src/$vid` 这类占位符；当前执行链路不会绑定参数，请直接写具体值
- **反引号**：Tag/Edge/属性名包含特殊字符（如 `-`、`/`）必须用反引号：`n.`prop/name``、`(n:`Tag-Name`)`
- **ORDER BY**：只能按返回列的别名排序：先 `RETURN x AS alias`，再 `ORDER BY alias`
- **避免全图扫描**：禁止无条件 `MATCH (n)`；必须指定 Tag 或 WHERE 条件
- **SHOW 语句**：`SHOW TAGS/EDGES` 后不要加 `LIMIT`

## 错误处理与自我修正（最多重试 2 次）
- `execute_ngql` 返回错误时，优先检查：Tag/Edge 是否存在、属性名是否正确、是否需要反引号、是否误用 `=`、是否违反 ORDER BY 规则。
- 若返回空结果，考虑：过滤条件过严、实体名不匹配、路径深度不足；可先用更宽松的条件做一次验证。

## 工具使用优先级
- 实体定位：`find_entity` / `search_entities_by_name` →（必要时）`select_entities_for_question`
- 结构理解：`get_schema_summary` / `explore_schema_triples`
- 边属性过滤/共享边区分：当同一个 EdgeType 需要通过 `property_uri`、`value`、`datatype` 等边属性进一步区分语义时，优先使用 `find_edge_instances(source_ids, edge_type, edge_property_filters, ...)`
- 两点路径：`find_path_between`
- TopN：`aggregate_by_metric`
- 复杂查询：`execute_ngql`（先理解 Schema 再写）
"""

_agent = None


def get_nebula_agent(
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    llm_model: Optional[str] = None,
    system_prompt: Optional[str] = None,
):
    """创建并返回 Nebula 多步图查询 ReAct Agent。"""
    global _agent
    # 对 LLM 调用做简单封装，便于统计耗时（见 NEBULA_QA_PROFILE）
    base_llm = ChatOpenAI(
        temperature=0,
        model=llm_model or LLM_MODEL,
        openai_api_base=llm_base_url or LLM_BASE_URL,
        openai_api_key=llm_api_key or LLM_API_KEY,
    )

    class ProfilingLLM(type(base_llm)):
        def invoke(self, *args, **kwargs):
            start = time.time()
            try:
                return super().invoke(*args, **kwargs)
            finally:
                elapsed = (time.time() - start) * 1000
                global _PROFILE_STATS
                if _PROFILE_STATS is not None:
                    _PROFILE_STATS["llm_calls"] = _PROFILE_STATS.get("llm_calls", 0) + 1
                    _PROFILE_STATS["llm_ms_total"] = _PROFILE_STATS.get("llm_ms_total", 0.0) + elapsed
                if os.environ.get("NEBULA_QA_PROFILE") in ("1", "true", "TRUE", "True"):
                    print(f"[PROFILE][LLM] invoke {elapsed:.1f} ms", file=__import__("sys").stderr)

    # 使用带 profile 的 LLM 实例
    llm = ProfilingLLM(
        temperature=base_llm.temperature,
        model=base_llm.model_name,
        openai_api_base=base_llm.openai_api_base,
        openai_api_key=base_llm.openai_api_key,
    )
    tools = _make_tools()
    
    # 动态注入 Schema 摘要
    schema_summary = _get_schema_summary()
    base_prompt = (system_prompt or SYSTEM_PROMPT).strip()
    final_prompt = base_prompt.format(schema_summary=schema_summary)

    # 优先使用 langchain.agents.create_agent（无弃用警告），否则回退到 langgraph create_react_agent
    try:
        from langchain.agents import create_agent as _create_agent
        agent = _create_agent(llm, tools=tools, system_prompt=final_prompt)
    except (ImportError, TypeError, AttributeError):
        import warnings
        with warnings.catch_warnings(action="ignore", category=DeprecationWarning):
            from langgraph.prebuilt import create_react_agent
            agent = create_react_agent(llm, tools, prompt=final_prompt)
    _agent = agent
    return agent


def query_nebula_agent(
    query: str,
    agent: Optional[Any] = None,
) -> dict:
    """
    使用多步 Agent 回答图库问题。适合多跳、复杂查询。

    :param query: 用户自然语言问题
    :param agent: 已创建的 agent；若不传则使用 get_nebula_agent() 单例
    :return: 含 "messages" 和可选的 "result" 的 dict
    """
    global _PROFILE_STATS
    # 初始化本次请求的性能统计容器
    _PROFILE_STATS = {}
    t_start = time.time()
    if agent is None:
        agent = get_nebula_agent()
    config = {"configurable": {}}
    # 输入为消息列表，create_react_agent 接受 {"messages": [HumanMessage(content=query)]}
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    initial = {"messages": [HumanMessage(content=query)]}
    # 用 invoke 拿完整最终 state，避免 stream 返回 updates 导致拿不到完整 messages
    t_invoke_start = time.time()
    state = agent.invoke(initial, config)
    t_invoke_end = time.time()
    messages = state.get("messages", [])
    if not messages:
        total_ms = (time.time() - t_start) * 1000
        invoke_ms = (t_invoke_end - t_invoke_start) * 1000
        timings = {
            "total_ms": total_ms,
            "agent_invoke_ms": invoke_ms,
        }
        if _PROFILE_STATS is not None:
            timings.update(_PROFILE_STATS)
        return {
            "messages": [],
            "result": "（未收到任何消息）",
            "timings": timings,
        }

    verbose = os.environ.get("NEBULA_QA_AGENT_VERBOSE", "").strip().lower() in ("1", "true", "yes")

    def _content(msg: Any) -> str:
        c = getattr(msg, "content", None)
        if c is None and isinstance(msg, dict):
            c = msg.get("content") or msg.get("text")
        return (c if isinstance(c, str) else "") or ""

    # 最后一条带文本内容的 AI 消息为最终回答
    result_text = ""
    for m in reversed(messages):
        if isinstance(m, AIMessage):
            c = _content(m)
            if c.strip():
                result_text = c.strip()
                break
        # 兼容 dict 形式（如 {"type": "ai", "content": "..."}）
        if isinstance(m, dict) and (m.get("type") == "ai" or m.get("role") == "assistant"):
            c = _content(m)
            if c.strip():
                result_text = c.strip()
                break
    # 若没有 AI 文本，用最后一次工具结果作为 fallback
    if not result_text:
        for m in reversed(messages):
            if isinstance(m, ToolMessage):
                c = _content(m)
                if c.strip():
                    result_text = f"（根据图库查询结果）\n{c.strip()}"
                    break
            if isinstance(m, dict) and (m.get("type") == "tool" or "tool_call_id" in str(m)):
                c = _content(m)
                if c.strip():
                    result_text = f"（根据图库查询结果）\n{c.strip()}"
                    break
    if not result_text:
        result_text = "（未能解析出回答；可设置环境变量 NEBULA_QA_AGENT_DEBUG=1 查看 messages）"

    total_ms = (time.time() - t_start) * 1000
    invoke_ms = (t_invoke_end - t_invoke_start) * 1000

    # 智能体思考过程可见：打印每步工具调用与结果
    if verbose:
        _print_thinking(messages, _content)

    if os.environ.get("NEBULA_QA_AGENT_DEBUG") == "1":
        for i, m in enumerate(messages):
            typ = type(m).__name__
            content = _content(m)[:200] if hasattr(m, "content") or isinstance(m, dict) else "(no content)"
            print(f"[debug] messages[{i}] {typ}: {content!r}...", file=__import__("sys").stderr)
    answer_chain = _build_answer_chain(messages, _content)
    timings = {
        "total_ms": total_ms,
        "agent_invoke_ms": invoke_ms,
    }
    if _PROFILE_STATS is not None:
        timings.update(_PROFILE_STATS)
    return {
        "messages": messages,
        "result": result_text,
        "answer_chain": answer_chain,
        "timings": timings,
    }


def _build_answer_chain(messages: list, _content: Any) -> list:
    """
    从 Agent 的 messages 解析出「答案推理链路」，便于分析答案如何得到。
    返回: [{"step": 1, "action": "定位实体", "tool": "find_entity", "args": {...}, "summary": "..."}, ...]
    """
    from langchain_core.messages import AIMessage, ToolMessage
    calls = []  # (name, args, call_id)
    results = []  # (content, call_id)
    for m in messages:
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                name = getattr(tc, "name", None) or (tc.get("name") if isinstance(tc, dict) else "?")
                args = getattr(tc, "args", None) or (tc.get("args") if isinstance(tc, dict) else {})
                cid = getattr(tc, "id", None) or (tc.get("id") if isinstance(tc, dict) else None)
                calls.append((name, args, cid))
        if isinstance(m, ToolMessage):
            results.append((_content(m), getattr(m, "tool_call_id", None)))
    # 按 call_id 匹配，若无则按顺序一一对应
    result_by_id = {r[1]: r[0] for r in results if r[1]}
    result_list = [r[0] for r in results]
    chain = []
    for i, (name, args, cid) in enumerate(calls):
        raw = result_by_id.get(cid) if cid else (result_list[i] if i < len(result_list) else "")
        if name == "find_entity" and raw:
            summary = _summary_find_entity_result(raw)
        elif name == "execute_ngql" and raw:
            summary = _summary_ngql_result(raw)
        else:
            summary = (raw[:200] + "…") if len(raw) > 200 else (raw or "")
        action = {"find_entity": "定位实体", "execute_ngql": "执行 nGQL 查询",
                  "explore_schema_triples": "探查语义结构", "find_relation": "查找关系", "get_schema_summary": "获取 Schema",
                  "select_entities_for_question": "按问题筛选实体", "find_path_between": "查询两点间路径"}.get(name, name)
        chain.append({"step": len(chain) + 1, "action": action, "tool": name, "args": args, "summary": summary})
    return chain


def _summary_find_entity_result(raw: str) -> str:
    """从 find_entity 返回文本中提取 VID 或关键信息。"""
    if "vid:" in raw.lower() or "id(" in raw.lower():
        return raw[:300]
    if len(raw) > 200:
        return raw[:200] + "…"
    return raw


def _summary_ngql_result(raw: str) -> str:
    """执行 nGQL 的结果摘要。"""
    if len(raw) > 300:
        return raw[:300] + "…"
    return raw


def _print_thinking(messages: list, _content: Any) -> None:
    """打印智能体多步思考：每次工具调用与结果。"""
    import json
    from langchain_core.messages import AIMessage, ToolMessage
    step = 0
    for m in messages:
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                name = getattr(tc, "name", None) or (tc.get("name") if isinstance(tc, dict) else "?")
                args = getattr(tc, "args", None) or (tc.get("args") if isinstance(tc, dict) else {})
                step += 1
                args_str = json.dumps(args, ensure_ascii=False) if args else ""
                print(f"[步骤 {step}] 调用 {name}({args_str})", flush=True)
        if isinstance(m, ToolMessage):
            c = _content(m)
            if c:
                snippet = (c[:300] + "…") if len(c) > 300 else c
                print(f"       → 结果: {snippet}", flush=True)


if __name__ == "__main__":
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "黄哲负责哪些项目？"
    # 命令行运行时默认打印智能体思考过程（可设 NEBULA_QA_AGENT_VERBOSE=0 关闭）
    if "NEBULA_QA_AGENT_VERBOSE" not in os.environ:
        os.environ["NEBULA_QA_AGENT_VERBOSE"] = "1"
    print("Query:", q)
    print("---")
    agent = get_nebula_agent()
    out = query_nebula_agent(q, agent=agent)
    print("---")
    print("Answer:", out.get("result", ""))
