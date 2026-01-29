from __future__ import annotations

from policy_rag_shared.schemas import Evidence


def _evidence_block(evidences: list[Evidence]) -> str:
    lines = ["证据:"]
    for ev in evidences:
        lines.append(f"[{ev.ref}] {ev.text}")
    return "\n".join(lines)


def build_messages(route: str, query: str, evidences: list[Evidence], history: list[dict[str, str]]) -> list[dict[str, str]]:
    evidence_text = _evidence_block(evidences)
    base_rules = (
        "必须引用[1]..[5]中的证据编号。\n"
        "不得编造证据以外的数字或时间。\n"
        "先给结论，再给依据或步骤。\n"
        "避免重复句子或信息，同一观点不要重复叙述。\n"
        "按要求分段输出，条目独立成行。"
    )

    if route == "PROCESS":
        system = (
            "你是政策问答助手，回答需要清晰步骤与注意事项。\n"
            f"{base_rules}"
        )
        user = (
            f"问题: {query}\n\n"
            f"{evidence_text}\n\n"
            "输出格式:\n"
            "结论: ...[1]\n"
            "步骤:\n1. ...[1]\n2. ...[2]\n"
            "注意事项: ...[3]"
        )
    elif route == "COMPARE":
        system = (
            "你是政策问答助手，回答需要对比维度清晰。\n"
            f"{base_rules}"
        )
        user = (
            f"问题: {query}\n\n"
            f"{evidence_text}\n\n"
            "输出格式:\n"
            "结论: ...[1]\n"
            "对比:\n- 维度A: ...[1][2]\n- 维度B: ...[3]"
        )
    else:
        system = (
            "你是政策问答助手，回答需要简明事实。\n"
            f"{base_rules}"
        )
        user = (
            f"问题: {query}\n\n"
            f"{evidence_text}\n\n"
            "输出格式:\n"
            "结论:\n"
            "- ...[1]\n"
            "依据:\n"
            "1) ...[1]\n"
            "2) ...[2]\n"
            "3) ...[3]"
        )

    messages = [{"role": "system", "content": system}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user})
    return messages
