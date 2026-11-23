"""
Agent工具系统 - Tool基类与具体工具实现

定义了Claude Agent可以调用的工具体系：
    - Tool: 所有工具的抽象基类
    - SearchWebTool: 模拟网页搜索
    - GetWeatherTool: 模拟天气查询
    - CalculatorTool: 安全的数学表达式计算
    - ToolRegistry: 工具注册表，便于Agent按名称查找并执行工具

每个Tool的 `name` / `description` / `input_schema` 三个字段遵循Anthropic
Claude的Tool Use（Function Calling）规范，可直接通过 `to_anthropic_schema()`
转换为传给 `client.messages.create(tools=[...])` 的格式：
https://docs.anthropic.com/en/docs/build-with-claude/tool-use
"""
from __future__ import annotations

import ast
import operator
import random
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Type


class ToolExecutionError(Exception):
    """工具执行过程中出现的错误（参数缺失/类型不合法/执行失败等）"""

    def __init__(self, tool_name: str, message: str):
        self.tool_name = tool_name
        self.message = message
        super().__init__(f"[{tool_name}] {message}")


class Tool(ABC):
    """所有Agent工具的抽象基类

    子类必须声明:
        name (str): 工具名称，Claude在tool_use请求中会引用该名称，
            建议使用snake_case，且在同一个Agent中保持唯一。
        description (str): 工具描述，Claude会读取这段文字来判断
            "什么时候该调用这个工具"，描述得越清晰、准确，Claude调用越可靠。
        input_schema (Dict[str, Any]): JSON Schema，定义输入参数的
            结构、类型与是否必填，Claude会依据它生成合法的调用参数。

    子类必须实现:
        execute(params): 工具的实际执行逻辑，返回可JSON序列化的结果。
    """

    name: str = ""
    description: str = ""
    input_schema: Dict[str, Any] = {"type": "object", "properties": {}}

    @abstractmethod
    def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """执行工具逻辑

        Args:
            params: 符合input_schema的参数字典（通常来自Claude的tool_use.input）

        Returns:
            工具执行结果，建议为可JSON序列化的dict，方便直接塞回
            tool_result content block。

        Raises:
            ToolExecutionError: 当参数缺失/不合法或执行过程中出错时抛出。
        """
        raise NotImplementedError

    def validate_params(self, params: Dict[str, Any]) -> None:
        """依据input_schema做一次轻量级参数校验（无第三方依赖）

        仅校验必填字段是否存在、字段类型是否匹配基础JSON Schema类型。
        如需完整的JSON Schema校验（如正则、枚举、数值范围等），
        可以在子类中替换为`jsonschema`库实现。
        """
        if not isinstance(params, dict):
            raise ToolExecutionError(
                self.name, f"params必须是dict类型，实际为{type(params).__name__}"
            )

        properties: Dict[str, Any] = self.input_schema.get("properties", {})
        required: List[str] = self.input_schema.get("required", [])

        missing = [field for field in required if field not in params]
        if missing:
            raise ToolExecutionError(self.name, f"缺少必填参数: {', '.join(missing)}")

        type_map = {
            "string": str,
            "number": (int, float),
            "integer": int,
            "boolean": bool,
            "array": list,
            "object": dict,
        }
        for field, value in params.items():
            schema = properties.get(field)
            if schema is None:
                continue  # 未在schema中声明的额外字段保持宽松处理
            expected_type = type_map.get(schema.get("type"))
            if expected_type is not None and not isinstance(value, expected_type):
                raise ToolExecutionError(
                    self.name,
                    f"参数'{field}'类型错误: 期望{schema.get('type')}, "
                    f"实际为{type(value).__name__}",
                )
            enum_values = schema.get("enum")
            if enum_values is not None and value not in enum_values:
                raise ToolExecutionError(
                    self.name,
                    f"参数'{field}'取值不合法: {value!r}, 允许的取值为{enum_values}",
                )

    def to_anthropic_schema(self) -> Dict[str, Any]:
        """转换为Anthropic Claude的tools参数格式"""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }

    def __repr__(self) -> str:
        return f"<Tool name={self.name!r}>"


class SearchWebTool(Tool):
    """模拟网页搜索工具"""

    name = "search_web"
    description = (
        "在互联网上搜索给定的关键词或问题，返回相关网页结果列表（标题、链接、摘要）。"
        "适用于需要查找最新信息、事实核查、或获取某个主题概览的场景。"
        "注意：当前为模拟实现，返回的是示例数据，并非真实搜索结果。"
    )
    input_schema: Dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "要搜索的关键词或问题，例如'2026年AI发展趋势'",
            },
            "max_results": {
                "type": "integer",
                "description": "希望返回的结果条数，默认为3，最多为5",
            },
        },
        "required": ["query"],
    }

    _MOCK_TEMPLATES = [
        (
            "{query} - 百科介绍",
            "https://example.wiki/{slug}",
            "关于'{query}'的百科式介绍，包含定义、背景与相关概念。",
        ),
        (
            "深入理解{query}",
            "https://example-blog.com/posts/{slug}",
            "本文详细讲解了'{query}'的核心要点与实际应用案例。",
        ),
        (
            "{query}最新资讯",
            "https://news.example.com/{slug}",
            "关于'{query}'的最新动态与相关新闻汇总。",
        ),
        (
            "{query}常见问题解答",
            "https://example.com/faq/{slug}",
            "整理了关于'{query}'最常被提及的问题与解答。",
        ),
        (
            "{query}社区讨论",
            "https://forum.example.com/t/{slug}",
            "社区用户围绕'{query}'展开的讨论与经验分享。",
        ),
    ]

    _MAX_RESULTS = 5

    def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        self.validate_params(params)

        query = params["query"].strip()
        if not query:
            raise ToolExecutionError(self.name, "查询词'query'不能为空")

        max_results = params.get("max_results", 3)
        if not isinstance(max_results, int) or isinstance(max_results, bool):
            raise ToolExecutionError(self.name, "'max_results'必须是整数")
        if max_results <= 0:
            raise ToolExecutionError(self.name, "'max_results'必须是正整数")
        max_results = min(max_results, self._MAX_RESULTS)

        try:
            slug = "-".join(query.lower().split())
            results = []
            for title_tpl, url_tpl, snippet_tpl in self._MOCK_TEMPLATES[:max_results]:
                results.append(
                    {
                        "title": title_tpl.format(query=query),
                        "url": url_tpl.format(slug=slug),
                        "snippet": snippet_tpl.format(query=query),
                    }
                )
        except Exception as exc:  # pragma: no cover - 防御性兜底
            raise ToolExecutionError(self.name, f"生成搜索结果失败: {exc}") from exc

        return {
            "query": query,
            "result_count": len(results),
            "results": results,
        }


class GetWeatherTool(Tool):
    """模拟天气查询工具"""

    name = "get_weather"
    description = (
        "查询指定城市当前的天气状况，包括温度、天气现象与湿度。"
        "适用于用户询问天气、出行建议、穿衣建议等场景。"
        "注意：当前为模拟实现，返回的是根据城市名生成的示例数据，并非真实天气。"
    )
    input_schema: Dict[str, Any] = {
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "城市名称，例如'北京'、'上海'、'New York'",
            },
            "unit": {
                "type": "string",
                "description": "温度单位，'celsius'（摄氏度，默认）或'fahrenheit'（华氏度）",
                "enum": ["celsius", "fahrenheit"],
            },
        },
        "required": ["city"],
    }

    _CONDITIONS = ["晴", "多云", "小雨", "阴天", "雷阵雨", "小雪"]

    def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        self.validate_params(params)

        city = params["city"].strip()
        if not city:
            raise ToolExecutionError(self.name, "城市名称'city'不能为空")

        unit = params.get("unit", "celsius")

        try:
            # 用城市名作随机种子，保证同一城市在一次调用中返回稳定的模拟数据
            rng = random.Random(city.lower())
            temp_celsius = round(rng.uniform(-5, 35), 1)
            condition = rng.choice(self._CONDITIONS)
            humidity = rng.randint(30, 90)
        except Exception as exc:  # pragma: no cover - 防御性兜底
            raise ToolExecutionError(self.name, f"生成模拟天气数据失败: {exc}") from exc

        temperature = (
            temp_celsius if unit == "celsius" else round(temp_celsius * 9 / 5 + 32, 1)
        )

        return {
            "city": city,
            "temperature": temperature,
            "unit": unit,
            "condition": condition,
            "humidity": humidity,
        }


class CalculatorTool(Tool):
    """安全的数学表达式计算工具（基于ast，不使用eval）"""

    name = "calculator"
    description = (
        "计算数学表达式并返回结果，支持加减乘除、括号、幂运算、取模与取整除。"
        "适用于用户提出的数值计算、单位换算前的算术等场景。"
        "表达式示例: '(2 + 3) * 4 - 10 / 2'、'2 ** 10 % 7'"
    )
    input_schema: Dict[str, Any] = {
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "要计算的数学表达式，只能包含数字、括号与+-*/%**运算符",
            },
        },
        "required": ["expression"],
    }

    _BIN_OPS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }
    _UNARY_OPS = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        self.validate_params(params)

        expression = params["expression"].strip()
        if not expression:
            raise ToolExecutionError(self.name, "表达式'expression'不能为空")

        try:
            tree = ast.parse(expression, mode="eval")
            result = self._eval_node(tree.body)
        except ToolExecutionError:
            raise
        except ZeroDivisionError as exc:
            raise ToolExecutionError(self.name, "除数不能为0") from exc
        except (SyntaxError, ValueError, TypeError, OverflowError) as exc:
            raise ToolExecutionError(self.name, f"表达式不合法: {exc}") from exc
        except Exception as exc:  # pragma: no cover - 防御性兜底
            raise ToolExecutionError(self.name, f"表达式计算失败: {exc}") from exc

        return {
            "expression": expression,
            "result": result,
        }

    def _eval_node(self, node: ast.AST) -> float:
        """递归计算AST节点，只允许数字常量与四则运算等安全语法

        禁止函数调用、变量名、属性访问、下标、列表/字典字面量等一切
        可能带来安全风险的语法，从而避免任意代码执行（不同于裸的eval()）。
        """
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ToolExecutionError(
                    self.name, f"不支持的常量类型: {type(node.value).__name__}"
                )
            return node.value

        if isinstance(node, ast.BinOp) and type(node.op) in self._BIN_OPS:
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            return self._BIN_OPS[type(node.op)](left, right)

        if isinstance(node, ast.UnaryOp) and type(node.op) in self._UNARY_OPS:
            return self._UNARY_OPS[type(node.op)](self._eval_node(node.operand))

        raise ToolExecutionError(
            self.name, f"表达式中包含不支持的语法节点: {type(node).__name__}"
        )


class ToolRegistry:
    """工具注册表：按名称管理工具实例，供Agent统一查找与调度

    典型用法::

        registry = ToolRegistry([SearchWebTool(), GetWeatherTool(), CalculatorTool()])
        tools_schema = registry.to_anthropic_tools()  # 传给 client.messages.create(tools=...)
        result = registry.execute("calculator", {"expression": "1 + 1"})
    """

    def __init__(self, tools: Optional[List[Tool]] = None):
        self._tools: Dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if not tool.name:
            raise ValueError(f"工具{tool!r}必须定义非空的name")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def to_anthropic_tools(self) -> List[Dict[str, Any]]:
        """返回所有已注册工具的Anthropic tools schema列表"""
        return [tool.to_anthropic_schema() for tool in self._tools.values()]

    def execute(self, name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """按名称执行工具，找不到工具时抛出ToolExecutionError"""
        tool = self.get(name)
        if tool is None:
            raise ToolExecutionError(name, f"未找到名为'{name}'的工具")
        return tool.execute(params)


# 使用示例
if __name__ == "__main__":
    registry = ToolRegistry([SearchWebTool(), GetWeatherTool(), CalculatorTool()])

    print("=== 已注册的工具（Anthropic tools schema）===")
    import json

    print(json.dumps(registry.to_anthropic_tools(), ensure_ascii=False, indent=2))

    demo_calls = [
        ("search_web", {"query": "Claude Agent 开发", "max_results": 2}),
        ("get_weather", {"city": "北京", "unit": "celsius"}),
        ("calculator", {"expression": "(2 + 3) * 4 - 10 / 2"}),
        ("calculator", {"expression": "1 / 0"}),  # 演示错误处理
        ("get_weather", {}),  # 演示缺少必填参数的错误处理
    ]

    for tool_name, params in demo_calls:
        print(f"\n=== 调用 {tool_name}，参数={params} ===")
        try:
            output = registry.execute(tool_name, params)
            print(f"✅ 结果: {output}")
        except ToolExecutionError as e:
            print(f"❌ 工具执行失败: {e}")
