# -*- coding: utf-8 -*-
from flask import Flask, request, jsonify, render_template_string
import os
import json
import logging
import re
from typing import List, Tuple
from nebula_qa_agent import get_nebula_agent, query_nebula_agent
from nebula_qa import get_nebula_graph

app = Flask(__name__)

# 为了避免每次请求都重新构建 LLM Agent（包括扫描 Schema、初始化 LangGraph 等开销），
# 在模块加载时就创建一个全局 Agent 实例，所有请求共用这一份。
# 如需变更 Prompt / 模型配置，重启服务即可生效。
AGENT = get_nebula_agent()
logging.basicConfig(level=logging.INFO)

# 避免超长路径/大结果把页面和接口响应撑爆
MAX_TOOL_RESULT_CHARS = int(os.environ.get("NEBULA_QA_MAX_TOOL_RESULT_CHARS", "6000"))


def _escape(s: str) -> str:
    """简单转义，避免在构造 nGQL 时引入单引号问题。"""
    s = str(s)
    return s.replace("'", "\\'")


def _extract_graph_traversal_from_raw_steps(raw_steps: list[dict]) -> list[dict]:
    """
    从 raw_steps 中提取工具结果里的 graph_traversal 注释块。

    raw_steps 结构约定：
      - {"type": "tool_call", "name": str, "args": {...}}
      - {"type": "tool_result", "content": "<text with <!--graph_traversal:...-->"}}
    """
    pattern = re.compile(r"<!--graph_traversal:(.*?)-->", flags=re.DOTALL)
    tool_call_queue: list[dict] = []
    step_no = 0
    out: list[dict] = []

    for s in raw_steps:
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


def extract_entity_names(query: str) -> List[str]:
    """从自然语言问题中提取实体名称列表，支持中文逗号、顿号、英文逗号分隔。"""
    if not query:
        return []
    parts = re.split(r"[、，,\s]+", query)
    stopwords = {"之间", "关联", "关系", "是否", "有", "吗", "？", "?", "和"}
    names: List[str] = []
    for p in parts:
        p = p.strip()
        if not p or p in stopwords:
            continue
        # 过滤掉过于短的词（如“的”“在”等），通常不是实体名
        if len(p) <= 1:
            continue
        names.append(p)
    return names


def extract_two_entities(query: str) -> Tuple[str, str]:
    """提取“两点关系”问题中的两个实体名，示例：“A和B之间是否有关联”"""
    if not query:
        return "", ""
    m = re.search(r"([^和]+?)和([^和]+?)(?:之间|关系|关联)", query)
    if m:
        a = m.group(1).strip()
        b = m.group(2).strip()
        return a, b
    return "", ""


def classify_query(query: str) -> str:
    """简单分类：用于在进入 Agent 前做路由，减少 ReAct 步数。"""
    if not query:
        return "other"
    ql = query.lower()
    # 聚合 / TopN 类
    if any(kw in ql for kw in ["top", "前", "最大", "最小", "最高", "最低", "排序", "排名"]):
        return "aggregation"
    # 多点关系（列举多个实体名，且问“之间/关系/关联”）
    if (("、" in ql) or ("," in ql)) and any(w in ql for w in ["之间", "关联", "关系"]):
        return "multi_entity_connections"
    # 两点之间路径
    if "和" in ql and ("之间" in ql or "关系" in ql or "关联" in ql):
        return "two_entity_path"
    # 单个实体查询（常见运维问法）
    if "有哪些" in ql or "是什么" in ql or "谁" in ql or "哪个" in ql:
        return "single_entity"
    return "other"


def _find_entities_by_name(names: List[str]) -> dict:
    """
    直接在图中按 name / label / serviceCode 精确匹配一批实体，返回 name -> VID 列表。

    这里为了性能只做非常保守的简单 MATCH，不走 Agent，也不做模糊召回，
    仅用于 multi_entity_connections / two_entity_path 的快速 VID 定位。
    """
    g = get_nebula_graph()
    results: dict = {}
    if not names:
        return results
    for name in names:
        name_esc = _escape(name)
        # 优先尝试通用属性 name / label / serviceCode，限制返回条数避免全图扫描
        ngql = (
            "MATCH (n) "
            f"WHERE n.name == '{name_esc}' OR n.label == '{name_esc}' OR n.serviceCode == '{name_esc}' "
            "RETURN id(n) AS vid LIMIT 20"
        )
        try:
            res = g.query(ngql)
            vids: List[str] = []
            if isinstance(res, dict) and "vid" in res:
                for v in res["vid"]:
                    if v is None:
                        continue
                    vids.append(str(v))
            results[name] = vids
        except Exception as e:
            logging.warning("find_entities_by_name failed for %s: %s", name, e)
            results[name] = []
    return results


def _find_path_between_vids(source_vids: List[str], target_vids: List[str]) -> str:
    """直接用 MATCH p=(a)-[*]-(b) 查询两组 VID 之间的路径，用于 two_entity_path 快速回答。"""
    if not source_vids or not target_vids:
        return "未找到相关实体"
    g = get_nebula_graph()
    src_str = ", ".join(f"'{_escape(v)}'" for v in source_vids)
    tgt_str = ", ".join(f"'{_escape(v)}'" for v in target_vids)
    ngql = (
        "MATCH p = (a)-[*1..5]-(b) "
        f"WHERE id(a) IN [{src_str}] AND id(b) IN [{tgt_str}] AND id(a) != id(b) "
        "RETURN p LIMIT 20"
    )
    try:
        res = g.query(ngql)
        return str(res) if res else "未找到路径"
    except Exception as e:
        logging.warning("find_path_between_vids failed: %s", e)
        return f"路径查询失败: {e}"

def get_graph_schema():
    """
    获取 NebulaGraph 的 Schema 摘要。
    包括 Tags, Edges 及其属性。
    """
    try:
        g = get_nebula_graph()
        schema_lines = []
        
        # 1. Tags
        tags_res = g.query("SHOW TAGS")
        # tags_res 是 dict: {'Name': ['tag1', 'tag2']}
        if isinstance(tags_res, dict) and 'Name' in tags_res:
            tag_names = tags_res['Name']
            schema_lines.append(f"Tags: {', '.join(tag_names)}")
            
            # 简单列出 Tag 属性
            for tag in tag_names:
                desc = g.query(f"DESCRIBE TAG `{tag}`")
                # desc 是 dict: {'Field': [...], 'Type': [...], ...}
                if isinstance(desc, dict) and 'Field' in desc:
                    props = desc['Field']
                    schema_lines.append(f"  - Tag `{tag}` properties: {', '.join(props)}")
        
        # 2. Edges
        edges_res = g.query("SHOW EDGES")
        if isinstance(edges_res, dict) and 'Name' in edges_res:
            edge_names = edges_res['Name']
            schema_lines.append(f"Edges: {', '.join(edge_names)}")
            
            # 简单列出 Edge 属性
            for edge in edge_names:
                desc = g.query(f"DESCRIBE EDGE `{edge}`")
                if isinstance(desc, dict) and 'Field' in desc:
                    props = desc['Field']
                    schema_lines.append(f"  - Edge `{edge}` properties: {', '.join(props)}")
        
        # 3. 采样一些关系以了解连接 (Schema 增强)
        schema_lines.append("Relationships (Sampled):")
        
        # 针对关键 Tag 采样出边
        key_tags = ["person", "project", "department", "claim", "reimbursement"] 
        
        for tag in key_tags:
            # 检查 tag 是否存在
            if f"Tag `{tag}`" not in "\n".join(schema_lines) and tag not in str(schema_lines):
                continue
                
            sample_ngql = f"MATCH (n:`{tag}`)-[e]->(m) RETURN DISTINCT labels(n)[0] AS src, type(e) AS edge_type, labels(m)[0] AS dst LIMIT 5"
            try:
                res = g.query(sample_ngql)
                # res: {'src': [...], 'edge_type': [...], 'dst': [...]}
                if isinstance(res, dict) and 'src' in res:
                    count = len(res['src'])
                    for i in range(count):
                        src = res['src'][i]
                        edge = res['edge_type'][i]
                        dst = res['dst'][i]
                        line = f"  ({src}) -[:{edge}]-> ({dst})"
                        if line not in schema_lines:
                            schema_lines.append(line)
            except:
                pass

        return "\n".join(schema_lines)
    except Exception as e:
        return f"Error fetching schema: {e}"

def format_query_result(result):
    if not result:
        return "Empty Result"
    return str(result)

def _fix_ngql_runtime_syntax(query: str) -> str:
    """
    仅用于“直接输入 nGQL（非 Agent）”的运行期兜底修复，尽量覆盖：
    1) MATCH ... YIELD ... 语法（nGQL 中通常应为 RETURN）
    2) 避免 alias 使用 prop（可能触发关键字/解析歧义）
    3) 关系属性访问时对 property_uri 加反引号
    """
    if not query:
        return query

    fixed = query

    # 1) MATCH ... YIELD ... -> MATCH ... RETURN ...
    # 只在没有 RETURN 时替换，避免把原本正确的 RETURN 改坏。
    if re.search(r"\bMATCH\b", fixed, flags=re.IGNORECASE) and re.search(
        r"\bYIELD\b", fixed, flags=re.IGNORECASE
    ):
        if not re.search(r"\bRETURN\b", fixed, flags=re.IGNORECASE):
            fixed = re.sub(r"\bYIELD\b", "RETURN", fixed, flags=re.IGNORECASE, count=1)

    # 2) AS prop -> AS property_uri（避免别名 prop 触发解析歧义）
    fixed = re.sub(
        r"\bAS\s+`?prop`?\b", "AS property_uri", fixed, flags=re.IGNORECASE
    )

    # 3) x.property_uri -> x.`property_uri`（避免特殊字符/保留字段时的解析问题）
    fixed = re.sub(
        r"(\b\w+\b)\s*\.\s*property_uri\b",
        r"\1.`property_uri`",
        fixed,
        flags=re.IGNORECASE,
    )

    return fixed

def query_nebula(query, use_agent=False):
    g = get_nebula_graph()
    try:
        query_fixed = _fix_ngql_runtime_syntax(query)
        res = g.query(query_fixed)
        return str(res), []
    except Exception as e:
        return f"Error: {e}", []

# HTML 模板
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>NebulaGraph QA Agent</title>
    <style>
        body { font-family: sans-serif; max-width: 1000px; margin: 0 auto; padding: 20px; }
        .box { border: 1px solid #ccc; padding: 15px; margin-bottom: 20px; border-radius: 5px; }
        .user-msg { background-color: #e3f2fd; padding: 10px; border-radius: 5px; margin: 5px 0; }
        .ai-msg { 
            background-color: #f5f5f5; 
            padding: 10px; 
            border-radius: 5px; 
            margin: 5px 0;
            white-space: pre-wrap;
            word-break: break-word;
        }
        .tool-call { background-color: #fff3e0; border-left: 4px solid #ff9800; padding: 10px; margin: 5px 0; font-family: monospace; }
        .tool-result { background-color: #e8f5e9; border-left: 4px solid #4caf50; padding: 10px; margin: 5px 0; white-space: pre-wrap; font-size: 0.9em; }
        
        /* 思考过程中的子图可视化区域 */
        .graph-viz-container {
            display: flex;
            gap: 20px;
            margin-top: 10px;
        }
        .graph-panel {
            flex: 1;
            border: 1px solid #ddd;
            border-radius: 4px;
            padding: 10px;
            background: #fff;
            min-height: 200px;
        }
        .graph-panel h4 { margin-top: 0; color: #333; border-bottom: 1px solid #eee; padding-bottom: 5px; }
        .path-item {
            padding: 4px 8px;
            margin: 4px 0;
            background: #f8f9fa;
            border: 1px solid #eee;
            border-radius: 3px;
            font-size: 12px;
            font-family: monospace;
            cursor: pointer;
        }
        .path-item:hover { background: #e9ecef; }
        .path-item.pruned { color: #999; text-decoration: line-through; opacity: 0.6; }
        .path-item.selected { border-left: 3px solid #28a745; background: #f0fff4; }

        .answer-chain-box { background: #f0f7ff; border-left: 4px solid #2196f3; }
        .answer-chain { margin: 8px 0 0 0; padding-left: 20px; }
        .answer-chain li { margin-bottom: 10px; font-size: 13px; }
        .chain-args { color: #555; font-family: monospace; font-size: 12px; }
        .chain-summary { color: #333; white-space: pre-wrap; word-break: break-all; }

        .paths-summary-box { background: #f8f9fa; border-left: 4px solid #17a2b8; }
        .paths-summary-box h3 { margin-top: 0; }
        .middle-result { white-space: pre-wrap; font-size: 13px; margin-bottom: 10px; padding: 8px; background: #fff; border: 1px solid #dee2e6; border-radius: 4px; color: #333; }
        .exploration-info { color: #555; font-size: 13px; margin-bottom: 10px; }
        .paths-table { width: 100%; border-collapse: collapse; font-size: 12px; }
        .paths-table th, .paths-table td { border: 1px solid #dee2e6; padding: 6px 8px; text-align: left; }
        .paths-table th { background: #e9ecef; }
        .path-cell { font-family: monospace; word-break: break-all; max-width: 400px; }

        input[type="text"] { width: 80%; padding: 10px; font-size: 16px; }
        button { padding: 10px 20px; font-size: 16px; cursor: pointer; background-color: #007bff; color: white; border: none; border-radius: 5px; }
        button:hover { background-color: #0056b3; }
        #loading { display: none; color: #666; font-style: italic; }
    </style>
</head>
<body>
    <h1>NebulaGraph QA Agent</h1>
    <p id="scriptStatus" style="color:#888;font-size:12px;">等待脚本加载... (v20260326-1)</p>
    <div class="box">
        <input type="text" id="queryInput" placeholder="请输入您的问题，例如：黄哲负责哪些项目？">
        <button type="button" id="btnQuery">提问</button>
        <div id="loading">思考中... (可能需要几秒钟进行图谱探查)</div>
    </div>

    <div id="chatHistory"></div>

    <script>
    // 最早的“脚本存活探针”：确保用户能看到脚本是否执行/是否报错
    try {
        var __st = document.getElementById('scriptStatus');
        if (__st) __st.textContent = '前端脚本开始执行...';
    } catch (e) {}

    try {
    (function(){
        function shortId(id) {
            if (!id) return '';
            var s = String(id);
            // 优先取 # 后片段
            var p = s.lastIndexOf('#');
            if (p >= 0 && p < s.length - 1) return s.slice(p + 1);
            // 再取最后一个 / 后片段
            p = s.lastIndexOf('/');
            if (p >= 0 && p < s.length - 1) return s.slice(p + 1);
            // 太长就截断
            if (s.length > 60) return s.slice(0, 25) + '...' + s.slice(-20);
            return s;
        }
        function nodeTitle(n) {
            if (!n) return '';
            var props = n.properties || {};
            var lbl = props.label || props.name || props.serviceCode || '';
            var id = n.id || n.vid || '';
            if (lbl) return String(lbl) + ' (' + shortId(id) + ')';
            return shortId(id);
        }
        function esc(s) {
            if (s == null || s === undefined) return '';
            var div = document.createElement('div');
            div.textContent = String(s);
            return div.innerHTML;
        }
        function renderGraphFromTraversal(step) {
            if (!step) return '';
            var nodes = step.nodes || [];
            var edges = step.edges || [];
            if (!nodes.length && !edges.length) return '';

            // 建一个 node map，尽量把 label/属性带上
            var nodeMap = {};
            for (var i = 0; i < nodes.length; i++) {
                var n = nodes[i];
                if (!n) continue;
                var nid = n.id || n.vid;
                if (!nid) continue;
                nodeMap[String(nid)] = n;
            }

            var html = '';
            html += '<div class="box paths-summary-box"><h3>🕸️ 图谱答案子图（可读版）</h3>';
            html += '<div class="exploration-info">nodes=' + esc(nodes.length) + ' | edges=' + esc(edges.length) + '</div>';

            if (edges.length) {
                html += '<div class="middle-result">';
                for (var j = 0; j < edges.length; j++) {
                    var e = edges[j] || {};
                    var fromId = String(e.from || e.src || '');
                    var toId = String(e.to || e.dst || '');
                    var et = String(e.type || e.name || e.edge_type || '');
                    if (!fromId || !toId || !et) continue;
                    var fromNode = nodeMap[fromId] || { id: fromId, properties: {} };
                    var toNode = nodeMap[toId] || { id: toId, properties: {} };
                    // 用 <br> 表示换行，避免模板转义导致脚本解析失败
                    html += esc(nodeTitle(fromNode)) + ' -[' + esc(et) + ']-> ' + esc(nodeTitle(toNode)) + '<br>';
                }
                html += '</div>';
            } else {
                html += '<div class="middle-result">（无边；仅节点）</div>';
            }

            // 原始 JSON 放折叠里
            html += '<details><summary>查看原始 JSON</summary><pre style="white-space:pre-wrap;margin:0;">' + esc(JSON.stringify(step, null, 2)) + '</pre></details>';
            html += '</div>';
            return html;
        }
        function buildFullHtml(d, chatPrev) {
            var resultText = (d.result != null && d.result !== '') ? String(d.result) : '（无回答内容）';
            var aiHtml = '<div class="ai-msg">&#x1F4A1; <strong>最终回答</strong><br>' + esc(resultText) + '</div>';

            var timingsHtml = '';
            if (d.timings && typeof d.timings === 'object') {
                var t = d.timings;
                var parts = [];
                if (t.total_ms != null) parts.push('total_ms=' + t.total_ms.toFixed(1));
                if (t.total_ms != null) parts.push('total_s=' + (t.total_ms / 1000).toFixed(2) + 's');
                if (t.agent_invoke_ms != null) parts.push('agent_invoke_ms=' + t.agent_invoke_ms.toFixed(1));
                if (t.llm_calls != null) parts.push('llm_calls=' + t.llm_calls);
                if (t.nGQL_calls != null) parts.push('nGQL_calls=' + t.nGQL_calls);
                if (t.nGQL_ms_total != null) parts.push('nGQL_ms_total=' + t.nGQL_ms_total.toFixed(1));
                if (parts.length) {
                    timingsHtml = '<div class="box" style="background:#fff;border-left:4px solid #6c757d;"><h3>⏱️ 性能统计</h3><div style="font-family:monospace;font-size:12px;white-space:pre-wrap;">' + esc(parts.join(' | ')) + '</div></div>';
                }
            }

            var chainHtml = '';
            if (d.answer_chain && d.answer_chain.length > 0) {
                chainHtml = '<div class="box answer-chain-box"><h3>📎 答案推理链路</h3><ol class="answer-chain">';
                for (var i = 0; i < d.answer_chain.length; i++) {
                    var item = d.answer_chain[i];
                    var argsStr = (item && typeof item.args === 'object') ? JSON.stringify(item.args) : (item.args || '');
                    chainHtml += '<li><strong>' + esc(item.step || '') + '. ' + esc(item.action || '') + '</strong> (' + esc(item.tool || '') + ')<br>';
                    if (argsStr) chainHtml += '<span class="chain-args">参数: ' + esc(argsStr) + '</span><br>';
                    if (item.summary) chainHtml += '<span class="chain-summary">→ ' + esc(item.summary) + '</span>';
                    chainHtml += '</li>';
                }
                chainHtml += '</ol></div>';
            }

            var stepsHtml = '';
            if (d.steps && d.steps.length > 0) {
                stepsHtml = '<div class="box"><h3>🧩 思考过程（工具调用与返回）</h3>';
                for (var j = 0; j < d.steps.length; j++) {
                    var step = d.steps[j];
                    if (step.type === 'tool_call') {
                        stepsHtml += '<div class="tool-call">🛠️ 调用工具: <strong>' + esc(step.name) + '</strong><br>参数: ' + esc(JSON.stringify(step.args || {})) + '</div>';
                    } else if (step.type === 'tool_result') {
                        var content = step.content || '';
                        stepsHtml += '<div class="tool-result">✅ 工具返回<br><pre style="white-space:pre-wrap;margin:0;">' + esc(content) + '</pre></div>';
                    }
                }
                stepsHtml += '</div>';
            }

            // 答案子图：优先展示“路径查询/图查询”的工具返回片段（文本形式）
            var subgraphHtml = '';
            try {
                // 1) 结构化 graph_traversal（最友好）
                if (d.graph_traversal && d.graph_traversal.length > 0) {
                    var lastStep = d.graph_traversal[d.graph_traversal.length - 1];
                    subgraphHtml = renderGraphFromTraversal(lastStep) || '';
                }
                // 2) 兜底：还是展示最近一次路径/图查询的 tool_result，但做截断避免刷屏
                if (!subgraphHtml && d.steps && d.steps.length > 0) {
                    var lastCall = null;
                    var lastResult = null;
                    for (var k = 0; k < d.steps.length; k++) {
                        var s = d.steps[k];
                        if (s.type === 'tool_call') lastCall = s;
                        if (s.type === 'tool_result' && lastCall && (lastCall.name === 'find_path_between' || lastCall.name === 'execute_ngql' || lastCall.name === 'find_relation')) {
                            lastResult = s.content || '';
                        }
                    }
                    if (lastResult) {
                        var txt = String(lastResult);
                        if (txt.length > 1500) txt = txt.slice(0, 1500) + '\\n...（已截断，建议看 graph_traversal）';
                        subgraphHtml = '<div class="box paths-summary-box"><h3>🕸️ 图谱答案子图（文本兜底）</h3>'
                                     + '<div class="middle-result">' + esc(txt) + '</div></div>';
                    }
                }
            } catch (e) {}

            // 图遍历轨迹（结构化数据，可视化用）
            var traversalHtml = '';
            try {
                if (d.graph_traversal && d.graph_traversal.length > 0) {
                    traversalHtml = '<div class="box paths-summary-box"><h3>🧭 图遍历轨迹 graph_traversal</h3>';
                    for (var x = 0; x < d.graph_traversal.length; x++) {
                        var st = d.graph_traversal[x];
                        traversalHtml += '<div class="path-item"><strong>' + esc(st.tool || '') + '</strong> step=' + esc(st.step || '') + ' nodes=' + esc((st.nodes || []).length) + ' edges=' + esc((st.edges || []).length) + '</div>';
                        // 默认折叠，避免刷屏；需要再展开
                        traversalHtml += '<details style="margin-left:12px;"><summary>详细 JSON</summary><pre style="white-space:pre-wrap;margin:0;">' + esc(JSON.stringify(st, null, 2)) + '</pre></details>';
                    }
                    traversalHtml += '</div>';
                }
            } catch (e) {}

            return aiHtml + subgraphHtml + chainHtml + stepsHtml + traversalHtml + timingsHtml + chatPrev;
        }
        var h = document.querySelector('h1');
        if (h) h.textContent = (h.textContent || '') + ' [JS已加载]';
        var st = document.getElementById('scriptStatus');
        if (st) st.textContent = '前端脚本已加载，可点击提问';
        window.doAsk = function() {
            var inp = document.getElementById('queryInput');
            var q = (inp && inp.value) ? inp.value.trim() : '';
            if (!q) { if (inp) inp.focus(); return; }
            var btn = document.getElementById('btnQuery');
            var chat = document.getElementById('chatHistory');
            var loading = document.getElementById('loading');
            if (btn) { btn.disabled = true; btn.textContent = '请求中...'; }
            if (loading) loading.style.display = 'block';
            var userBlock = '<div class="user-msg"><strong>User:</strong> ' + esc(q) + '</div>';
            if (chat) chat.innerHTML = userBlock + chat.innerHTML;
            if (inp) inp.value = '';
            fetch('/query', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ query: q }) })
            .then(function(r) {
                var ct = r.headers.get('content-type') || '';
                if (ct.indexOf('application/json') !== -1) return r.json();
                return r.text().then(function(t) { throw new Error('服务返回非 JSON: ' + (t ? t.slice(0, 150) : '')); });
            })
            .then(function(d) {
                if (d.error) throw new Error(d.error);
                if (chat) chat.innerHTML = buildFullHtml(d, chat.innerHTML);
            })
            .catch(function(e) {
                if (chat) chat.innerHTML = '<div class="ai-msg" style="color:red">Error: ' + esc(e && e.message ? e.message : String(e)) + '</div>' + chat.innerHTML;
            })
            .finally(function() {
                if (loading) loading.style.display = 'none';
                if (btn) { btn.disabled = false; btn.textContent = '提问'; }
            });
        };
        var el = document.getElementById('btnQuery');
        if (el) el.addEventListener('click', window.doAsk);
        var qinp = document.getElementById('queryInput');
        if (qinp) qinp.addEventListener('keydown', function(ev) { if (ev.keyCode === 13) window.doAsk(); });
    })();
    } catch (e) {
        try {
            var st2 = document.getElementById('scriptStatus');
            if (st2) st2.textContent = '前端脚本错误：' + (e && e.message ? e.message : String(e));
        } catch (ee) {}
        throw e;
    }
    </script>
</body>
</html>
"""

@app.route('/')
def home():
    resp = render_template_string(HTML_TEMPLATE)
    # 禁用缓存，避免浏览器/代理缓存旧版内联脚本导致“点击无反应”
    from flask import make_response
    r = make_response(resp)
    r.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    r.headers["Pragma"] = "no-cache"
    r.headers["Expires"] = "0"
    return r

@app.route("/health", methods=["GET"])
def health():
    """健康检查：返回连接信息与 SHOW TAGS/EDGES 结果摘要，便于排查 Space/连接问题。"""
    health_version = "v20260326-2"
    try:
        # 同时返回 env 与 nebula_config 解析后的值，便于定位“space 读取/转义”问题
        try:
            from nebula_config import (  # type: ignore
                NEBULA_HOST as CFG_HOST,
                NEBULA_PORT as CFG_PORT,
                NEBULA_USER as CFG_USER,
                NEBULA_SPACE as CFG_SPACE,
                NEBULA_SPACE_RAW as CFG_SPACE_RAW,
            )
        except Exception:
            CFG_HOST = CFG_PORT = CFG_USER = CFG_SPACE = CFG_SPACE_RAW = None  # type: ignore

        g = get_nebula_graph()
        tags = g.query("SHOW TAGS")
        edges = g.query("SHOW EDGES")
        return jsonify(
            {
                "status": "healthy",
                "health_version": health_version,
                "env": {
                    "NEBULA_HOST": os.environ.get("NEBULA_HOST"),
                    "NEBULA_PORT": os.environ.get("NEBULA_PORT"),
                    "NEBULA_USER": os.environ.get("NEBULA_USER"),
                    "NEBULA_SPACE": os.environ.get("NEBULA_SPACE", "unknown"),
                    "NEBULA_ALLOWED_SPACES": os.environ.get("NEBULA_ALLOWED_SPACES", ""),
                },
                "resolved": {
                    "host": CFG_HOST,
                    "port": CFG_PORT,
                    "user": CFG_USER,
                    "space": CFG_SPACE,
                    "space_raw": CFG_SPACE_RAW,
                },
                "tags": tags.get("Name") if isinstance(tags, dict) else tags,
                "edges": edges.get("Name") if isinstance(edges, dict) else edges,
            }
        )
    except Exception as e:
        logging.exception("health check failed")
        return (
            jsonify(
                {
                    "status": "unhealthy",
                    "health_version": health_version,
                    "error": str(e),
                    "env": {
                        "NEBULA_HOST": os.environ.get("NEBULA_HOST"),
                        "NEBULA_PORT": os.environ.get("NEBULA_PORT"),
                        "NEBULA_USER": os.environ.get("NEBULA_USER"),
                        "NEBULA_SPACE": os.environ.get("NEBULA_SPACE", "unknown"),
                        "NEBULA_ALLOWED_SPACES": os.environ.get("NEBULA_ALLOWED_SPACES", ""),
                    },
                    "resolved": {
                        "host": (CFG_HOST if "CFG_HOST" in locals() else None),
                        "port": (CFG_PORT if "CFG_PORT" in locals() else None),
                        "user": (CFG_USER if "CFG_USER" in locals() else None),
                        "space": (CFG_SPACE if "CFG_SPACE" in locals() else None),
                        "space_raw": (CFG_SPACE_RAW if "CFG_SPACE_RAW" in locals() else None),
                    },
                }
            ),
            500,
        )

@app.route('/query', methods=['POST'])
def query():
    data = request.json or {}
    query_text = data.get('query')
    if not query_text:
        return jsonify({"error": "No query provided"}), 400

    # 保守策略：目前统一交给 ReAct Agent 处理。
    # 上面的 classify_query / _find_entities_by_name / _find_path_between_vids 保留作为后续优化的基础，
    # 但暂不在生产路径中启用，以避免错误路由带来额外耗时或错误结论。
    try:
        # 使用全局复用的 Agent，避免每次请求重新初始化
        response = query_nebula_agent(query_text, agent=AGENT)
    except Exception as e:
        logging.exception("query_nebula_agent failed")
        err_msg = str(e)
        # 连接被关闭、超时等常见网络错误，给用户更明确的提示
        if "Connection error" in err_msg or "10054" in err_msg or "远程主机" in err_msg or "ReadError" in err_msg:
            err_msg = "LLM 服务连接异常（可能被远端关闭或超时）。请检查 config.py 中 LLM_BASE_URL 是否可达、服务是否稳定，或稍后重试。"
        return jsonify({
            "error": err_msg,
            "result": None,
            "steps": []
        }), 200  # 仍返回 200，body 里带 error，方便前端统一用 data.error 显示

    # 解析 steps 以供前端结构化展示：
    # - ui_steps：用于页面展示（去掉 graph_traversal 注释块，避免刷屏）
    # - raw_steps：用于解析 graph_traversal（包含注释块）
    ui_steps = []
    raw_steps = []
    messages = response.get("messages", [])

    from langchain_core.messages import AIMessage, ToolMessage

    for m in messages:
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            for tc in m.tool_calls:
                ui_steps.append({
                    "type": "tool_call",
                    "name": tc.get("name"),
                    "args": tc.get("args")
                })
                raw_steps.append({
                    "type": "tool_call",
                    "name": tc.get("name"),
                    "args": tc.get("args")
                })
        elif isinstance(m, ToolMessage):
            content = m.content
            raw_content = content
            if isinstance(raw_content, str) and len(raw_content) > MAX_TOOL_RESULT_CHARS:
                # 优先保留末尾的 graph_traversal 注释块，保证后续可视化解析成功
                blocks = re.findall(r"<!--graph_traversal:.*?-->", raw_content, flags=re.DOTALL)
                if blocks:
                    last_block = blocks[-1]
                    keep_prefix = max(0, MAX_TOOL_RESULT_CHARS - len(last_block) - 25)
                    prefix = raw_content[:keep_prefix].rstrip()
                    raw_content = prefix + "\n... [truncated]\n" + last_block
                else:
                    raw_content = raw_content[:MAX_TOOL_RESULT_CHARS] + "\n... [truncated]"

            # 页面展示：去掉注释块，只留可读文本
            display_content = raw_content
            if isinstance(display_content, str):
                display_content = re.sub(
                    r"<!--graph_traversal:.*?-->",
                    "",
                    display_content,
                    flags=re.DOTALL,
                ).strip()

            raw_steps.append({
                "type": "tool_result",
                "content": raw_content,
            })
            ui_steps.append({
                "type": "tool_result",
                "content": display_content,
            })

    # 答案推理链路：便于分析答案如何得到（定位实体 -> 探查路径 -> 执行查询 -> 答案）
    answer_chain = response.get("answer_chain") or []

    graph_traversal = _extract_graph_traversal_from_raw_steps(raw_steps)

    return jsonify({
        "result": response.get("result"),
        "steps": ui_steps,
        "answer_chain": answer_chain,
        # 将 Agent 内部统计的耗时信息一并透传给前端
        "timings": response.get("timings"),
        "graph_traversal": graph_traversal,
    })

@app.route('/chat', methods=['POST'])
def chat_api():
    """
    OpenAI 风格的 Chat API 接口，用于外部集成或测试。
    请求体: {"message": "你的问题"}
    """
    data = request.json
    query_text = data.get('message') or data.get('query')
    if not query_text:
        return jsonify({"error": "No message provided"}), 400

    try:
        # 复用全局 Agent
        response = query_nebula_agent(query_text, agent=AGENT)
        return jsonify({
            "response": response.get("result"),
            "history": [] # 暂不返回完整历史
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # 注入 Schema 摘要到 System Prompt (如果在 Agent 内部没做的话，这里是双重保险)
    # 实际逻辑在 get_nebula_agent 中已经处理
    app.run(host='0.0.0.0', port=5001, debug=True)
