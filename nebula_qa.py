import os
from langchain_community.graphs import NebulaGraph
from langchain_community.chains.graph_qa.nebulagraph import NebulaGraphQAChain
from langchain_openai import ChatOpenAI

from nebula_config import NEBULA_HOST, NEBULA_PORT, NEBULA_USER, NEBULA_PASSWORD, NEBULA_SPACE
from config import LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, LLM_REQUEST_TIMEOUT, LLM_MAX_RETRIES

_PRINTED_NEBULA_CFG = False


def _print_nebula_cfg_once(prefix: str = "") -> None:
    """打印一次最终生效的 Nebula 连接配置，便于排查 SpaceNotFound/连错库。"""
    global _PRINTED_NEBULA_CFG
    if _PRINTED_NEBULA_CFG:
        return
    _PRINTED_NEBULA_CFG = True
    try:
        # 延迟 import，避免循环依赖
        from nebula_config import NEBULA_SPACE_RAW  # type: ignore
    except Exception:
        NEBULA_SPACE_RAW = None  # type: ignore
    allowed = os.environ.get("NEBULA_ALLOWED_SPACES")
    msg = (
        f"{prefix}[NEBULA_CFG] host={NEBULA_HOST} port={NEBULA_PORT} user={NEBULA_USER} "
        f"space={NEBULA_SPACE} raw={NEBULA_SPACE_RAW} allowed={allowed}"
    )
    print(msg)


def get_nebula_chain():
    """
    初始化 NebulaGraph 连接和 QA Chain
    """
    # 1. 初始化 NebulaGraph 连接
    # 注意：确保已安装 nebula3-python 库
    _print_nebula_cfg_once(prefix="[nebula_qa.get_nebula_chain] ")
    graph = NebulaGraph(
        space=NEBULA_SPACE,
        username=NEBULA_USER,
        password=NEBULA_PASSWORD,
        address=NEBULA_HOST,
        port=NEBULA_PORT,
        session_pool_size=30
    )

    # 2. 初始化 LLM (用于意图识别和生成 nGQL)
    # 使用用户提供的自定义 LLM 模型
    llm = ChatOpenAI(
        temperature=0,
        model=LLM_MODEL,
        openai_api_base=LLM_BASE_URL,
        openai_api_key=LLM_API_KEY,
        request_timeout=LLM_REQUEST_TIMEOUT,
        max_retries=LLM_MAX_RETRIES,
    )

    # 3. 创建 NebulaGraphQAChain
    # 这个 Chain 的核心逻辑就是“意图识别”：
    # 它会将用户的自然语言问题 (Intent) 转化为 Nebula Graph Query Language (nGQL)
    chain = NebulaGraphQAChain.from_llm(
        llm=llm,
        graph=graph,
        verbose=True, # 开启详细模式，可以看到生成的 nGQL
        allow_dangerous_requests=True # 允许执行生成的查询
    )
    
    return chain

def get_nebula_graph():
    _print_nebula_cfg_once(prefix="[nebula_qa.get_nebula_graph] ")
    graph = NebulaGraph(
        space=NEBULA_SPACE,
        username=NEBULA_USER,
        password=NEBULA_PASSWORD,
        address=NEBULA_HOST,
        port=NEBULA_PORT,
        session_pool_size=30
    )
    return graph

def main():
    try:
        chain = get_nebula_chain()
        print(f"成功连接到 NebulaGraph ({NEBULA_HOST}:{NEBULA_PORT}) - Space: {NEBULA_SPACE}")
        
        print("\n请输入您的查询 (输入 'exit' 退出):")
        while True:
            query = input("> ")
            if query.lower() in ["exit", "quit"]:
                break
            
            if not query.strip():
                continue
                
            try:
                # 执行查询
                # 这里的 invoke 会包含以下步骤：
                # 1. LLM 分析 query (意图识别)
                # 2. LLM 根据 Graph Schema 生成 nGQL
                # 3. 执行 nGQL 获取结果
                # 4. LLM 根据结果生成自然语言回答
                response = chain.invoke(query)
                print("\n回答:", response["result"])
                
            except Exception as e:
                print(f"查询出错: {e}")
                
    except Exception as e:
        print(f"初始化失败: {e}")

if __name__ == "__main__":
    main()
