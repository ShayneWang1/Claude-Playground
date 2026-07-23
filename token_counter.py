from anthropic import Anthropic
import os

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

def chat_and_count(messages):
    """调用API并计算token使用"""
    response = client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=200,
        messages=messages
    )
    
    # 查看token使用
    print(f"Input tokens: {response.usage.input_tokens}")
    print(f"Output tokens: {response.usage.output_tokens}")
    print(f"Total: {response.usage.input_tokens + response.usage.output_tokens}")
    print(f"Response: {response.content[0].text}\n")
    
    return response

# 测试：简短问题 vs 长问题
print("=== 短问题 ===")
chat_and_count([{"role": "user", "content": "hello"}])

print("=== 长问题 ===")
long_prompt = "请详细解释" + "Python编程" * 10
chat_and_count([{"role": "user", "content": long_prompt}])
