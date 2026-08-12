"""
Tool 抽象定义

Agent 使用的每一个工具都需要提供:
  - name: 工具名称，供 Claude 在 tool_use 中引用
  - description: 工具功能描述，帮助 Claude 决定何时调用
  - input_schema: JSON Schema，描述工具接受的参数
  - execute(**kwargs): 工具的具体实现逻辑

这里同时提供了两个示例工具（Calculator / CurrentTime），
方便直接运行 agent.py 里的 demo 代码，也可以作为实现自定义工具的参考。
"""
from __future__ import annotations

import datetime
from abc import ABC, abstractmethod
from typing import Any, Dict


class Tool(ABC):
    """所有工具的基类。

    子类需要设置 ``name`` / ``description`` / ``input_schema`` 三个类属性，
    并实现 ``execute`` 方法。
    """

    name: str = ""
    description: str = ""
    # 遵循 JSON Schema 规范，与 Anthropic tool_use 的 input_schema 一致
    input_schema: Dict[str, Any] = {"type": "object", "properties": {}}

    @abstractmethod
    def execute(self, **kwargs: Any) -> str:
        """执行工具逻辑，返回可以直接回传给 Claude 的字符串结果。"""
        raise NotImplementedError

    def to_claude_format(self) -> Dict[str, Any]:
        """把工具描述转换为 Claude Messages API 需要的 tool 定义。"""
        if not self.name:
            raise ValueError(f"工具 {self.__class__.__name__} 未设置 name 属性")
        if not self.description:
            raise ValueError(f"工具 {self.name} 未设置 description 属性")
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }

    def __repr__(self) -> str:  # pragma: no cover - 便于日志/调试
        return f"<Tool name={self.name!r}>"


class CalculatorTool(Tool):
    """一个简单的四则运算工具，用于演示与测试。"""

    name = "calculator"
    description = "执行基本的数学运算（加、减、乘、除）。当用户提出需要精确计算的数学问题时使用。"
    input_schema = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["add", "subtract", "multiply", "divide"],
                "description": "要执行的运算类型",
            },
            "a": {"type": "number", "description": "第一个操作数"},
            "b": {"type": "number", "description": "第二个操作数"},
        },
        "required": ["operation", "a", "b"],
    }

    def execute(self, operation: str, a: float, b: float) -> str:
        operations = {
            "add": lambda x, y: x + y,
            "subtract": lambda x, y: x - y,
            "multiply": lambda x, y: x * y,
            "divide": lambda x, y: x / y,
        }
        if operation not in operations:
            raise ValueError(f"不支持的运算类型: {operation}")
        if operation == "divide" and b == 0:
            raise ZeroDivisionError("除数不能为 0")
        result = operations[operation](a, b)
        return str(result)


class CurrentTimeTool(Tool):
    """返回当前的日期时间，用于演示与测试。"""

    name = "get_current_time"
    description = "获取当前的日期和时间。当用户询问现在几点、今天日期等信息时使用。"
    input_schema = {
        "type": "object",
        "properties": {},
    }

    def execute(self, **kwargs: Any) -> str:
        return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
