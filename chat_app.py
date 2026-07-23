"""
生产级Claude聊天应用示例
展示最佳实践
"""
import os
from anthropic import Anthropic
from typing import Optional

class ChatManager:
    """管理Claude对话的类"""
    
    def __init__(self, api_key: Optional[str] = None):
        """初始化客户端"""
        self.client = Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
        self.conversation_history = []
        self.total_tokens = 0
    
    def set_system_prompt(self, system_prompt: str):
        """设置系统提示"""
        self.system_prompt = system_prompt
    
    def chat(self, user_message: str) -> str:
        """发送消息并获得回复"""
        # 1. 添加用户消息到历史
        self.conversation_history.append({
            "role": "user",
            "content": user_message
        })
        
        try:
            # 2. 调用API
            response = self.client.messages.create(
                model="claude-3-5-sonnet-20241022",
                max_tokens=300,
                system=getattr(self, 'system_prompt', '你是一个有用的助手'),
                messages=self.conversation_history
            )
            
            # 3. 提取回复
            assistant_message = response.content[0].text
            
            # 4. 添加到历史
            self.conversation_history.append({
                "role": "assistant",
                "content": assistant_message
            })
            
            # 5. 跟踪token使用
            self.total_tokens += response.usage.input_tokens + response.usage.output_tokens
            
            return assistant_message
            
        except Exception as e:
            print(f"❌ API错误: {e}")
            return "抱歉，出了点问题"
    
    def get_stats(self) -> dict:
        """获取使用统计"""
        return {
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": self.total_tokens * 0.0000075,  # 粗略估算
            "message_count": len(self.conversation_history)
        }
    
    def clear_history(self):
        """清空对话历史"""
        self.conversation_history = []

# 使用示例
if __name__ == "__main__":
    manager = ChatManager()
    manager.set_system_prompt("你是一个Python编程助手，擅长解释概念")
    
    # 多轮对话
    print(manager.chat("什么是虚拟环境？"))
    print("\n" + "="*50 + "\n")
    print(manager.chat("为什么要用它？"))
    print("\n" + "="*50 + "\n")
    
    # 显示统计
    stats = manager.get_stats()
    print(f"📊 统计: {stats['message_count']} 条消息, {stats['total_tokens']} tokens, 估算成本 ${stats['estimated_cost_usd']:.4f}")
