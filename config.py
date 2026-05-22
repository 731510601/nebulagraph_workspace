# -*- coding: utf-8 -*-
import os

# LLM 配置 (OpenAI 兼容接口)
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://111.6.14.229:48085/v1/")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "sk-LpssX525JdtxFMdI1c2d559f3fFd47B7Aa27867b04B9D094")
LLM_MODEL = os.environ.get("LLM_MODEL", "staryeaModel")
# 大模型响应较慢或网络不稳时易被远端关闭连接，适当加大超时与重试
LLM_REQUEST_TIMEOUT = int(os.environ.get("LLM_REQUEST_TIMEOUT", "120"))  # 秒
LLM_MAX_RETRIES = int(os.environ.get("LLM_MAX_RETRIES", "4"))

# Embedding 配置 (兼容 OpenAI API 格式)
EMBEDDING_API_BASE = os.environ.get("EMBEDDING_API_BASE", "http://124.225.137.243:8209/py_embedding/v1")
EMBEDDING_API_KEY = os.environ.get("EMBEDDING_API_KEY", "entry")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "bge-m3")  # 默认使用 bge-m3，可根据实际服务调整

# 通用场景配置：允许 Agent 访问的 Space 白名单（可通过环境变量覆盖，逗号分隔）
# 统一做一次“去掉外层引号/反引号”，避免：
# - 白名单里是 `019...`，但代码比较时拿到的是 019...（或反过来），导致误拒绝 USE
def _normalize_space_token(s: str) -> str:
    x = (s or "").strip()
    if len(x) >= 2 and ((x[0] == "'" and x[-1] == "'") or (x[0] == '"' and x[-1] == '"')):
        x = x[1:-1].strip()
    if len(x) >= 2 and x.startswith("`") and x.endswith("`"):
        x = x[1:-1].strip()
    return x.strip()

ALLOWED_SPACES = [
    _normalize_space_token(s)
    for s in os.environ.get("NEBULA_ALLOWED_SPACES", os.environ.get("NEBULA_SPACE", "ops_schema")).split(",")
    if _normalize_space_token(s)
]

# NebulaGraph 其它配置可按需补充
