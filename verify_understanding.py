"""
验证对 Claude 工具调用机制的理解：
1. Claude 能否通过 JSON Schema 理解工具
2. response.content 里是否真的有 tool_use block
3. 工具结果放回 messages 后 Claude 能否继续思考并给出答案
"""
import json
import os

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
# claude-3-5-sonnet-20241022 已于 2025-10-28 退役，会返回 404
MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5-20250929")

# ---------- 1. 用 JSON Schema 定义「加法」工具 ----------
tools = [
    {
        "name": "add",
        "description": "计算两个数字的和",
        "input_schema": {
            "type": "object",
            "properties": {
                "a": {
                    "type": "number",
                    "description": "第一个加数",
                },
                "b": {
                    "type": "number",
                    "description": "第二个加数",
                },
            },
            "required": ["a", "b"],
        },
    }
]


def run_add(a: float, b: float) -> float:
    """真正执行加法。"""
    return a + b


def main() -> None:
    print("=" * 60)
    print("验证脚本：Claude 工具调用理解")
    print("=" * 60)

    messages = [
        {
            "role": "user",
            "content": "5+3等于多少？请使用 add 工具来计算。",
        }
    ]

    # ---------- 第一轮：看 Claude 是否调用工具 ----------
    print("\n[步骤 1] 问 Claude：5+3等于多少（并提供 add 工具）\n")
    response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        tools=tools,
        messages=messages,
    )

    print(f"stop_reason: {response.stop_reason}")
    print(f"content blocks 数量: {len(response.content)}")
    print("\n--- response.content 原始结构 ---")
    for i, block in enumerate(response.content):
        print(f"  [{i}] type={block.type}")
        if block.type == "text":
            print(f"      text={block.text!r}")
        elif block.type == "tool_use":
            print(f"      id={block.id}")
            print(f"      name={block.name}")
            print(f"      input={block.input}")

    # ---------- 2. 验证是否真有 tool_use block ----------
    tool_uses = [b for b in response.content if b.type == "tool_use"]
    print("\n" + "=" * 60)
    print(f"[验证 1] Claude 能否通过 JSON Schema 理解工具？")
    print(f"  → stop_reason == 'tool_use': {response.stop_reason == 'tool_use'}")
    print(f"[验证 2] response.content 里真的有 tool_use block 吗？")
    print(f"  → 找到 {len(tool_uses)} 个 tool_use block: {bool(tool_uses)}")
    print("=" * 60)

    if not tool_uses:
        print("\nClaude 没有调用工具，直接文本回复：")
        for block in response.content:
            if block.type == "text":
                print(block.text)
        return

    # ---------- 执行工具，并把结果放回 messages ----------
    # assistant 这一轮的完整 content（含 tool_use）必须原样放回
    messages.append({"role": "assistant", "content": response.content})

    tool_results = []
    for tool_use in tool_uses:
        print(f"\n[步骤 2] 执行工具: {tool_use.name}({tool_use.input})")
        if tool_use.name == "add":
            result = run_add(tool_use.input["a"], tool_use.input["b"])
        else:
            result = {"error": f"未知工具: {tool_use.name}"}

        print(f"  工具返回: {result}")
        tool_results.append(
            {
                "type": "tool_result",
                "tool_use_id": tool_use.id,
                "content": json.dumps(result) if not isinstance(result, str) else str(result),
            }
        )

    messages.append({"role": "user", "content": tool_results})

    # ---------- 3. 把结果放回后，看 Claude 的思考与最终答案 ----------
    print("\n[步骤 3] 把工具结果放回 messages，再次请求 Claude…\n")
    final_response = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        tools=tools,
        messages=messages,
    )

    print(f"stop_reason: {final_response.stop_reason}")
    print("\n--- 最终 response.content ---")
    final_text_parts = []
    for i, block in enumerate(final_response.content):
        print(f"  [{i}] type={block.type}")
        if block.type == "text":
            print(f"      text={block.text}")
            final_text_parts.append(block.text)
        elif block.type == "tool_use":
            print(f"      name={block.name}, input={block.input}")

    print("\n" + "=" * 60)
    print("[验证 3] 工具结果放回 messages 后 Claude 能否思考？")
    print(f"  → 有最终文本回复: {bool(final_text_parts)}")
    print("=" * 60)

    print("\n✅ 最终答案:")
    print("".join(final_text_parts) if final_text_parts else "(无文本块)")


if __name__ == "__main__":
    main()
