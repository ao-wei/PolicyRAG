from __future__ import annotations

from langchain_core.runnables import RunnableLambda

PROCESS_KEYWORDS = ["流程", "步骤", "材料", "申请", "提交", "办理", "准备", "要求"]
COMPARE_KEYWORDS = ["对比", "区别", "不同", "比较", "哪个好", "差异"]


def route_query(normalized_query: str) -> str:
    for kw in COMPARE_KEYWORDS:
        if kw in normalized_query:
            return "COMPARE"
    for kw in PROCESS_KEYWORDS:
        if kw in normalized_query:
            return "PROCESS"
    return "FACT"


route_chain = RunnableLambda(route_query)
