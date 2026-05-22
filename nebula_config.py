# -*- coding: utf-8 -*-
"""
NebulaGraph 连接配置（统一入口）。
可在本文件修改，或通过环境变量覆盖：NEBULA_HOST, NEBULA_PORT, NEBULA_USER, NEBULA_PASSWORD, NEBULA_SPACE。
"""
import os

# 注意：
# - 当 space 名以数字开头/含特殊字符时，nGQL 的 USE 语句必须用反引号包裹，否则会 -1004 SyntaxError near `019'。
# - nebula3-python 的 SessionPool 在初始化/执行时也会设置 space，因此这里沿用 v3/v4 的稳定策略：
#   读取 env 后统一“按 nGQL 规则加反引号”（若需要）。
# - 额外提供 NEBULA_SPACE_RAW 方便日志/白名单对比（不带反引号）。
def _normalize_space_name(space: str) -> str:
    s = (space or "").strip()
    if not s:
        return s
    # 先去掉一层可能的外层引号，兼容用户把值写成：
    # - 'xxx'
    # - "xxx"
    if len(s) >= 2 and ((s[0] == "'" and s[-1] == "'") or (s[0] == '"' and s[-1] == '"')):
        s = s[1:-1].strip()
    if not s:
        return s

    # 若本身带反引号，剥掉（连接配置不能带反引号）
    if len(s) >= 2 and s.startswith("`") and s.endswith("`"):
        s = s[1:-1].strip()
    if not s:
        return s

    return s


def quote_space_for_ngql(space: str) -> str:
    s = _normalize_space_name(space)
    if not s:
        return s
    # 合法标识符：字母/下划线开头，后续字母数字下划线；否则加反引号用于 USE
    import re

    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", s):
        return s
    return f"`{s}`"


# 默认连接信息（与 import_ttl_to_nebula 一致）
NEBULA_HOST = os.environ.get("NEBULA_HOST", "192.168.3.132")
NEBULA_PORT = int(os.environ.get("NEBULA_PORT", "9669"))
NEBULA_USER = os.environ.get("NEBULA_USER", "root")
NEBULA_PASSWORD = os.environ.get("NEBULA_PASSWORD", "StarYea#2025!")

# env 里允许用户填：test / `019...` / "019..." / '019...'
_space_env = os.environ.get("NEBULA_SPACE", "test")
NEBULA_SPACE_RAW = _normalize_space_name(_space_env)

# 供 SessionPool 与 USE 使用：必要时加反引号（与 v3/v4 一致）
NEBULA_SPACE = quote_space_for_ngql(NEBULA_SPACE_RAW)
NEBULA_SPACE_NGQL = NEBULA_SPACE
