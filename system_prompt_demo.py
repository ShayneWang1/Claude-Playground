from anthropic import Anthropic
import os

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# 不同的system prompt导致不同的风格
def chat_with_system(role, user_message):
    response = client.messages.create(
        model="claude-3-5-sonnet-20241022",
        max_tokens=200,
        system=role,  # 这就是system prompt
        messages=[{"role": "user", "content": user_message}]
    )
    return response.content[0].text

# 测试不同角色
query = "怎样学习编程？"

print("=== 作为编程导师 ===")
teacher_prompt = "你是一位有15年经验的编程导师，擅长用类比解释复杂概念"
print(chat_with_system(teacher_prompt, query))

print("\n=== 作为严格的学术家 ===")
academic_prompt = "你是一位严谨的计算机科学教授，只讲述科学证据支持的观点"
print(chat_with_system(academic_prompt, query))

print("\n=== 作为励志教练 ===")
coach_prompt = "你是一位充满热情的创业教练，总是用鼓励的语气回答"
print(chat_with_system(coach_prompt, query))
