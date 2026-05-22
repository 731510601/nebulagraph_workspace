# -*- coding: utf-8 -*-
"""
通用动态 Skill 的 Python 实现：
- find_entity(tag, filters) -> 根据属性查节点
- find_relation(source_id, edge_type, target_tag, direction) -> 查关系
"""

from typing import Any, Dict, List, Optional, Tuple
import os
import re

# 静态 Schema 映射表：补充边的中文含义，辅助 Beam Search 理解
# 在实际生产中，这应该从配置或数据库 Comment 加载
EDGE_DESCRIPTIONS = {
    "has_claim": "拥有报销单/申请单 (has reimbursement claim)",
    "managed_by": "被...管理/负责 (managed by manager)",
    "manages_project": "管理/负责项目 (manages project)",
    "participates_in_project": "参与项目 (participates in project)",
    "works_for": "就职于/工作于 (works for company/dept)",
    "has_role": "担任角色 (has role)",
    "has_member": "拥有成员 (has member)",
    "assertionProperty": "属性断言 (assertion property)",
    "domain": "定义域 (domain)",
    "range": "值域 (range)",
    "inverseOf": "互为逆关系 (inverse of)",
    "sourceIndividual": "源个体 (source individual)"
}

def _escape(s: str) -> str:
    """简单防注入：转义单引号；对非字符串输入做安全兜底。"""
    s = str(s)
    return s.replace("'", "\\'")

def build_find_entity_ngql(
    tag: str,
    filters: Dict[str, Any],
    limit: int = 5,
    match_mode: str = "and",
) -> str:
    """
    构造查找实体的 nGQL (MATCH (n:tag) WHERE ... RETURN n)
    filters: {"name": "黄哲", "age": 30} -> n.`tag`.`name` == '黄哲' AND ...
    """
    if not filters:
        # 无条件查询，仅限制数量
        return (
            f"MATCH (n:`{tag}`) "
            f"RETURN id(n) AS vid, '{tag}' AS labels, properties(n) AS props "
            f"LIMIT {limit}"
        )
    
    conds = []
    for k, v in filters.items():
        # 简单处理：字符串加引号，数字直接用
        val = f"'{_escape(str(v))}'" if isinstance(v, str) else str(v)
        # NebulaGraph 属性访问语法通常需要带 Tag 前缀：n.`tag`.`prop`
        #（尤其是同一 VID 可能存在多个 Tag 的场景；不带 tag 容易触发 Column not found）
        conds.append(f"n.`{tag}`.`{k}` == {val}")
    
    mode = (match_mode or "and").strip().lower()
    joiner = " OR " if mode == "or" else " AND "
    where_clause = joiner.join(conds)
    return (
        f"MATCH (n:`{tag}`) WHERE {where_clause} "
        f"RETURN id(n) AS vid, '{tag}' AS labels, properties(n) AS props "
        f"LIMIT {limit}"
    )

def build_find_relation_ngql(
    source_ids: List[str], 
    edge_type: str, 
    direction: str = "BOTH", # OUT, IN, BOTH
    target_tag: Optional[str] = None,
    limit: int = 20
) -> str:
    """
    构造查找关系的 nGQL。
    支持双向探测，或指定方向。
    source_ids: 起点 VID 列表
    """
    if not source_ids:
        raise ValueError("build_find_relation_ngql: source_ids 不能为空")
    vids_str = ", ".join([f"'{_escape(vid)}'" for vid in source_ids])
    
    # 方向符号
    # OUT: (n)-[:edge]->(m)
    # IN:  (n)<-[:edge]-(m)
    # BOTH: (n)-[:edge]-(m)
    m_node = "(m)"
    if target_tag:
        m_node = f"(m:`{target_tag}`)"

    et = edge_type
    d = (direction or "BOTH").upper()

    # 为了可视化：统一返回边的起点/终点（按 NebulaGraph 内部边方向），以及端点 label/props（到_props 控制体积）
    if d == "OUT":
        # (n)-[e]->(m)
        return (
            f"MATCH (n)-[e:`{et}`]->{m_node} "
            f"WHERE id(n) IN [{vids_str}] "
            f"RETURN id(startNode(e)) AS from_id, "
            f"type(e) AS edge_type, "
            f"id(endNode(e)) AS to_id, "
            f"properties(endNode(e)) AS to_props "
            f"LIMIT {limit}"
        )
    if d == "IN":
        # (n)<-[e]-(m) 代表 e 的方向是 m -> n
        return (
            f"MATCH (n)<-[e:`{et}`]-{m_node} "
            f"WHERE id(n) IN [{vids_str}] "
            f"RETURN id(startNode(e)) AS from_id, "
            f"type(e) AS edge_type, "
            f"id(endNode(e)) AS to_id, "
            f"properties(endNode(e)) AS to_props "
            f"LIMIT {limit}"
        )

    # BOTH: (n)-[e]-(m)
    return (
        f"MATCH (n)-[e:`{et}`]-{m_node} "
        f"WHERE id(n) IN [{vids_str}] "
        f"RETURN id(startNode(e)) AS from_id, "
        f"type(e) AS edge_type, "
        f"id(endNode(e)) AS to_id, "
        f"properties(endNode(e)) AS to_props "
        f"LIMIT {limit}"
    )


def build_find_edge_instances_ngql(
    source_ids: List[str],
    edge_type: str,
    edge_property_filters: Optional[Dict[str, Any]] = None,
    direction: str = "BOTH",
    target_tag: Optional[str] = None,
    limit: int = 30,
    include_target_props: bool = True,
) -> str:
    """
    通用边实例查询：通过 edge_property_filters 精确筛选边属性。

    设计目标：让前端可视化能稳定抽取 nodes/edges。
    """
    if not source_ids:
        raise ValueError("build_find_edge_instances_ngql: source_ids 不能为空")
    if not edge_type:
        raise ValueError("build_find_edge_instances_ngql: edge_type 不能为空")

    vids_str = ", ".join([f"'{_escape(vid)}'" for vid in source_ids])

    d = (direction or "BOTH").upper().strip()
    if d == "OUT":
        arrow = f"-[e:`{edge_type}`]->"
    elif d == "IN":
        arrow = f"<-[e:`{edge_type}`]-"
    else:
        arrow = f"-[e:`{edge_type}`]-"

    m_node = "(m)"
    if target_tag:
        m_node = f"(m:`{target_tag}`)"

    where_parts: List[str] = [f"id(n) IN [{vids_str}]"]
    extra_selects: List[str] = []

    if edge_property_filters:
        for k, v in edge_property_filters.items():
            if k is None:
                continue
            prop = str(k).strip()
            if not prop:
                continue
            # 边属性过滤字段名用反引号包裹，避免特殊字符导致语法错误
            if v is None:
                where_parts.append(f"e.`{prop}` IS NULL")
            else:
                val = f"'{_escape(str(v))}'" if isinstance(v, str) else str(v)
                where_parts.append(f"e.`{prop}` == {val}")

            # 同时把该属性返回给前端（用于边的区分）
            alias = "edge_" + re.sub(r"[^0-9a-zA-Z_]+", "_", prop)
            extra_selects.append(f"e.`{prop}` AS `{alias}`")

    select_cols: List[str] = [
        "id(startNode(e)) AS from_id",
        "id(endNode(e)) AS to_id",
        "type(e) AS edge_type",
    ]
    if include_target_props:
        select_cols.append("properties(endNode(e)) AS to_props")
    select_cols.extend(extra_selects)

    where_clause = " AND ".join(where_parts)
    ngql = (
        f"MATCH (n){arrow}{m_node} "
        f"WHERE {where_clause} "
        f"RETURN {', '.join(select_cols)} "
        f"LIMIT {int(limit)}"
    )
    return ngql

def build_explore_paths_ngql(
    source_ids: List[str],
    steps: int = 2,
    limit: int = 20
) -> str:
    """
    构造语义探查 nGQL (获取子图路径)。
    MATCH p=(n)-[*1..steps]-(m) WHERE id(n) IN [...] RETURN p
    """
    if not source_ids:
        raise ValueError("build_explore_paths_ngql: source_ids 不能为空")
    vids_str = ", ".join([f"'{_escape(vid)}'" for vid in source_ids])
    # 限制最大步数，防止过深
    if steps > 3: steps = 3
    if steps < 1: steps = 1
    
    return f"MATCH p=(n)-[*1..{steps}]-(m) WHERE id(n) IN [{vids_str}] RETURN p LIMIT {limit}"

def build_schema_triples_ngql(
    source_ids: List[str],
    steps: int = 2,
    limit: int = 50
) -> str:
    """
    尝试构造返回 (SrcTag, EdgeType, DstTag) 三元组的 nGQL。
    使用 UNWIND 语法。
    """
    if not source_ids:
        raise ValueError("build_schema_triples_ngql: source_ids 不能为空")
    vids_str = ", ".join([f"'{_escape(vid)}'" for vid in source_ids])
    if steps > 3: steps = 3
    if steps < 1: steps = 1
    
    # UNWIND relationships(p) 需要 NebulaGraph 2.6+
    return (
        f"MATCH p=(n)-[*1..{steps}]-(m) "
        f"WHERE id(n) IN [{vids_str}] "
        f"UNWIND relationships(p) AS e "
        f"RETURN DISTINCT labels(startNode(e)) AS src_tags, type(e) AS edge_type, labels(endNode(e)) AS dst_tags "
        f"LIMIT {limit}"
    )

def prune_graph_context_by_llm(
    context_text: str,
    query: str,
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> str:
    """
    使用 LLM 对图上下文（子图数据）进行相关性裁剪。
    """
    if not context_text or len(context_text) < 50:
        return context_text

    # 简单的 token 估算，如果太短就不裁剪
    if len(context_text) < 500:
        return context_text

    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import HumanMessage, SystemMessage
        from config import (
            LLM_BASE_URL as CONFIG_BASE_URL,
            LLM_API_KEY as CONFIG_API_KEY,
            LLM_MODEL as CONFIG_MODEL,
            LLM_REQUEST_TIMEOUT,
            LLM_MAX_RETRIES,
        )
        llm = ChatOpenAI(
            temperature=0,
            model=llm_model or CONFIG_MODEL,
            openai_api_base=llm_base_url or CONFIG_BASE_URL,
            openai_api_key=llm_api_key or CONFIG_API_KEY,
            request_timeout=LLM_REQUEST_TIMEOUT,
            max_retries=LLM_MAX_RETRIES,
        )
        
        system_prompt = """你是一个图数据过滤器。你的任务是从给定的图谱路径数据中，筛选出与用户问题最相关的部分。
请直接输出筛选后的路径数据，保持原始格式，不要添加任何解释。如果所有数据都不相关，请输出空。
只保留包含答案线索的路径。"""
        
        user_prompt = f"""用户问题: {query}

待筛选的图谱数据:
{context_text}

请筛选相关路径:"""

        resp = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
        return resp.content.strip()
    except Exception as e:
        print(f"Pruning failed: {e}")
        return context_text  # 回退到原始数据

def build_find_path_between_ngql(
    source_ids: List[str],
    target_ids: List[str],
    max_hops: int = 5,
    limit: int = 20,
) -> str:
    """
    构造「两点集之间」的路径查询 nGQL，用于“A 与 B 之间有什么关系/路径”。
    MATCH p = (a)-[*1..max_hops]-(b) WHERE id(a) IN [...] AND id(b) IN [...] RETURN p
    """
    if not source_ids or not target_ids:
        raise ValueError("build_find_path_between_ngql: source_ids 与 target_ids 均不能为空")
    src_str = ", ".join([f"'{_escape(v)}'" for v in source_ids])
    tgt_str = ", ".join([f"'{_escape(v)}'" for v in target_ids])
    # 排除同一顶点，避免 a=b 的 0 跳/自环干扰
    return (
        f"MATCH p = (a)-[*1..{max_hops}]-(b) "
        f"WHERE id(a) IN [{src_str}] AND id(b) IN [{tgt_str}] AND id(a) != id(b) "
        # 为了可视化：把 Path 展开成边列表（每条边返回 from/to id 与 edge_type）
        f"UNWIND relationships(p) AS e "
        f"RETURN id(startNode(e)) AS from_id, "
        f"type(e) AS edge_type, "
        f"id(endNode(e)) AS to_id, "
        f"properties(endNode(e)) AS to_props "
        f"LIMIT {limit}"
    )


def build_find_path_between_param_query(
    source_ids: List[str],
    target_ids: List[str],
    max_hops: int = 5,
    limit: int = 20,
) -> Tuple[str, Dict[str, Any]]:
    """
    与 build_find_path_between_ngql 等价语义，但 VID 列表通过服务端参数绑定（$src_ids / $tgt_ids），
    避免 VID 内含引号、反斜杠时的拼接风险。
    """
    if not source_ids or not target_ids:
        raise ValueError("build_find_path_between_param_query: source_ids 与 target_ids 均不能为空")
    mh = int(max_hops)
    if mh < 1:
        mh = 1
    if mh > 32:
        mh = 32
    lim = int(limit)
    if lim < 1:
        lim = 1
    ngql = (
        f"MATCH p = (a)-[*1..{mh}]-(b) "
        "WHERE id(a) IN $src_ids AND id(b) IN $tgt_ids AND id(a) != id(b) "
        "UNWIND relationships(p) AS e "
        "RETURN id(startNode(e)) AS from_id, "
        "type(e) AS edge_type, "
        "id(endNode(e)) AS to_id, "
        "properties(endNode(e)) AS to_props "
        "LIMIT $lim"
    )
    params: Dict[str, Any] = {
        "src_ids": [str(v) for v in source_ids],
        "tgt_ids": [str(v) for v in target_ids],
        "lim": lim,
    }
    return ngql, params


def build_find_relation_param_query(
    source_ids: List[str],
    edge_type: str,
    direction: str = "BOTH",
    target_tag: Optional[str] = None,
    limit: int = 20,
) -> Tuple[str, Dict[str, Any]]:
    """find_relation 专用：id(n) IN $vids 参数化，边类型仍由白名单校验后的字面量嵌入。"""
    if not source_ids:
        raise ValueError("build_find_relation_param_query: source_ids 不能为空")
    et = edge_type
    d = (direction or "BOTH").upper()
    m_node = "(m)"
    if target_tag:
        m_node = f"(m:`{target_tag}`)"
    lim = max(1, int(limit))

    if d == "OUT":
        ngql = (
            f"MATCH (n)-[e:`{et}`]->{m_node} "
            "WHERE id(n) IN $vids "
            "RETURN id(startNode(e)) AS from_id, "
            "type(e) AS edge_type, "
            "id(endNode(e)) AS to_id, "
            "properties(endNode(e)) AS to_props "
            "LIMIT $lim"
        )
    elif d == "IN":
        ngql = (
            f"MATCH (n)<-[e:`{et}`]-{m_node} "
            "WHERE id(n) IN $vids "
            "RETURN id(startNode(e)) AS from_id, "
            "type(e) AS edge_type, "
            "id(endNode(e)) AS to_id, "
            "properties(endNode(e)) AS to_props "
            "LIMIT $lim"
        )
    else:
        ngql = (
            f"MATCH (n)-[e:`{et}`]-{m_node} "
            "WHERE id(n) IN $vids "
            "RETURN id(startNode(e)) AS from_id, "
            "type(e) AS edge_type, "
            "id(endNode(e)) AS to_id, "
            "properties(endNode(e)) AS to_props "
            "LIMIT $lim"
        )
    params: Dict[str, Any] = {"vids": [str(v) for v in source_ids], "lim": lim}
    return ngql, params


def build_find_neighbors_param_query(
    source_ids: List[str],
    limit: int = 20,
    edge_type: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    """一跳邻居：起点 VID 列表用 $vids；可选 type(e) == $et。"""
    if not source_ids:
        raise ValueError("build_find_neighbors_param_query: source_ids 不能为空")
    lim = max(1, int(limit))
    vids = [str(v) for v in source_ids]
    if edge_type:
        et = str(edge_type).replace("`", "").strip()
        ngql = (
            "MATCH (n)-[e]-(m) WHERE id(n) IN $vids AND type(e) == $et "
            "RETURN id(startNode(e)) AS from_id, type(e) AS edge_type, "
            "id(endNode(e)) AS to_id, properties(endNode(e)) AS to_props "
            "LIMIT $lim"
        )
        return ngql, {"vids": vids, "et": et, "lim": lim}
    ngql = (
        "MATCH (n)-[e]-(m) WHERE id(n) IN $vids "
        "RETURN id(startNode(e)) AS from_id, type(e) AS edge_type, "
        "id(endNode(e)) AS to_id, properties(endNode(e)) AS to_props "
        "LIMIT $lim"
    )
    return ngql, {"vids": vids, "lim": lim}


def _extract_vids_from_entity_result(text: str) -> List[str]:
    """从 find_entity 的返回文本中提取所有 VID（兼容 32 位 hex 与 URI/URL 型 VID）。"""
    import re

    # 1) 先匹配常见十六进制 VID（老场景）
    seen = set()
    for m in re.finditer(r'"([a-fA-F0-9]{32})"|(?<![a-fA-F0-9])([a-fA-F0-9]{32})(?![a-fA-F0-9])', text):
        vid = (m.group(1) or m.group(2) or "").strip()
        if vid and vid not in seen:
            seen.add(vid)

    # 2) 再匹配 URI/URL 风格 VID（OWL/本体场景）
    #    例如：http://www.staryea.com/运维本体#apm_service
    for m in re.finditer(r"(https?://[^\s,'\"\]\)]+)", text):
        vid = (m.group(1) or "").strip()
        if vid and vid not in seen:
            seen.add(vid)

    # 3) 匹配少量非 http 的 URI（如 urn:xxx）
    for m in re.finditer(r"((?:urn|ftp)[:][^\s,'\"\]\)]+)", text, flags=re.IGNORECASE):
        vid = (m.group(1) or "").strip()
        if vid and vid not in seen:
            seen.add(vid)

    return list(seen)


def select_entities_for_question(
    entity_result_text: str,
    query: str,
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> List[str]:
    """
    当 find_entity 返回多个实体时，根据用户问题筛选出「问题中提到的」实体 VID 列表。
    若实体数很少（≤3）则直接返回全部；否则用 LLM 从 entity_result_text 中选出与 query 相关的 VID。
    返回的 VID 均来自 entity_result_text 中实际出现的 ID，不会臆造。
    """
    vids = _extract_vids_from_entity_result(entity_result_text)
    if not vids:
        return []
    if len(vids) <= 3:
        return vids
    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import HumanMessage, SystemMessage
        from config import (
            LLM_BASE_URL as CONFIG_BASE_URL,
            LLM_API_KEY as CONFIG_API_KEY,
            LLM_MODEL as CONFIG_MODEL,
            LLM_REQUEST_TIMEOUT,
            LLM_MAX_RETRIES,
        )
        import json
        llm = ChatOpenAI(
            temperature=0,
            model=llm_model or CONFIG_MODEL,
            openai_api_base=llm_base_url or CONFIG_BASE_URL,
            openai_api_key=llm_api_key or CONFIG_API_KEY,
            request_timeout=LLM_REQUEST_TIMEOUT,
            max_retries=LLM_MAX_RETRIES,
        )
        system_prompt = """你是实体筛选器。用户给出一段图谱查询结果（包含多个实体的 VID 及 name/label），以及一个自然语言问题。
请从图谱结果中选出「用户问题里明确提到的」或「与问题直接相关的」实体，只输出这些实体的 VID。
输出格式：仅一个 JSON 数组，例如 ["vid1", "vid2"]，不要其他文字。若问题未指定具体人名/实体名（如问“所有员工”），则输出全部 VID 的数组。"""
        user_prompt = f"""用户问题：{query}

图谱实体查询结果：
{entity_result_text[:3000]}

请输出与问题相关的实体 VID 的 JSON 数组："""
        resp = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
        content = resp.content.strip()
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        selected = json.loads(content)
        if not isinstance(selected, list):
            return vids
        vid_set = set(vids)
        out = [s for s in selected if isinstance(s, str) and s in vid_set]
        return out if out else vids
    except Exception as e:
        print(f"select_entities_for_question failed: {e}")
        return vids


def build_get_neighbors_ngql(
    source_ids: List[str],
    limit: int = 20
) -> str:
    """
    获取指定节点的 1 跳邻居，返回 (Src)-[Edge]->(Dst) 格式，用于 Beam Search。
    当 source_ids 为空时，不再返回包含 id(n) IN [] 的非法 MATCH 语句，而是抛出显式错误，提示调用方检查起点实体。
    """
    if not source_ids:
        raise ValueError("build_get_neighbors_ngql: source_ids is empty（起点实体列表为空，可能上游 find_entity 未查到任何节点）")
    vids_str = ", ".join([f"'{_escape(vid)}'" for vid in source_ids])
    return (
        f"MATCH (n)-[e]-(m) WHERE id(n) IN [{vids_str}] "
        # 为了可视化：统一返回边的起点/终点（按 NebulaGraph 内部边方向）
        f"RETURN id(startNode(e)) AS from_id, type(e) AS edge_type, "
        f"id(endNode(e)) AS to_id, properties(endNode(e)) AS to_props "
        f"LIMIT {limit}"
    )

#
# BeamSearch helpers removed
# 当前的 NebulaGraph QA 方案不再依赖 beam search 的候选打分逻辑，
# 为了减少无关代码与潜在外部依赖（Embedding/LLM 打分），已删除相关实现。
#
