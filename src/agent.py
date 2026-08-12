"""
Agent 类：基于 Claude 3.5 Sonnet 的 Tool-Use Agent Loop 实现

核心流程 (Agent Loop):
    while True:
        1. 把「对话历史 + 工具清单」发给 Claude
        2. Claude 返回：
             - 纯文本回答  -> 视为最终答案，结束循环
             - tool_use    -> 需要调用某个工具
        3. 如果是 tool_use，执行对应工具，把结果作为 tool_result
           追加到对话历史，继续下一轮循环
        4. 如果拿到最终答案，跳出循环并返回给调用者

使用示例:
    from src.agent import Agent
    from src.tools import CalculatorTool

    agent = Agent(tools=[CalculatorTool()])
    answer = agent.run("帮我计算 23 乘以 47")
    print(answer)
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from anthropic import (
    Anthropic,
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)

from .tools import Tool

logger = logging.getLogger(__name__)


class AgentError(Exception):
    """Agent 运行过程中出现的、无法自动恢复的错误。"""


class ToolExecutionError(AgentError):
    """执行某个工具时发生的错误（工具不存在 / 参数不合法 / 工具内部异常等）。"""


class Agent:
    """基于 Claude 3.5 Sonnet 实现的工具调用 Agent。

    Attributes:
        tools: Agent 可以使用的工具列表。
        model: 使用的 Claude 模型名称，默认 Claude 3.5 Sonnet。
        system_prompt: 系统提示词。
        max_iterations: Agent Loop 最多执行的轮数，防止死循环。
        max_tokens: 每次调用 Claude 时的 max_tokens 限制。
        messages: 当前会话的完整历史消息（Anthropic Messages API 格式）。
    """

    # Claude 3.5 Sonnet（2024-10-22 版本）
    DEFAULT_MODEL = "claude-3-5-sonnet-20241022"
    DEFAULT_MAX_TOKENS = 1024
    DEFAULT_MAX_ITERATIONS = 10
    DEFAULT_SYSTEM_PROMPT = (
        "你是一个可以使用工具的智能助手。"
        "当需要调用工具时，请直接发起工具调用；"
        "当你已经得到足够信息可以回答用户时，请直接输出最终答案。"
    )

    def __init__(
        self,
        tools: List[Tool],
        model: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        system_prompt: Optional[str] = None,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        """初始化 Agent。

        Args:
            tools: Tool 实例列表，Agent 可以调用的所有工具。
            model: Claude 模型名称，默认使用 Claude 3.5 Sonnet。
            api_key: Anthropic API Key，未提供时由 SDK 自动从环境变量
                ``ANTHROPIC_API_KEY`` 读取。
            system_prompt: 自定义系统提示词，未提供时使用默认提示词。
            max_iterations: Agent Loop 的最大迭代次数，避免死循环消耗资源。
            max_tokens: 单次调用 Claude 的 max_tokens 参数。

        Raises:
            AgentError: 当工具列表存在重名，或 Anthropic 客户端初始化失败时抛出。
        """
        if not isinstance(tools, list):
            raise AgentError("tools 参数必须是 List[Tool] 类型")

        self.tools: List[Tool] = tools
        self.model: str = model
        self.system_prompt: str = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        self.max_iterations: int = max_iterations
        self.max_tokens: int = max_tokens
        self.messages: List[Dict[str, Any]] = []

        self._tools_by_name: Dict[str, Tool] = {}
        for tool in tools:
            if tool.name in self._tools_by_name:
                raise AgentError(f"检测到重复的工具名称: {tool.name!r}")
            self._tools_by_name[tool.name] = tool

        try:
            self.client = Anthropic(api_key=api_key)
        except Exception as exc:  # noqa: BLE001 - 需要捕获所有初始化异常并统一转译
            logger.exception("Anthropic 客户端初始化失败")
            raise AgentError(f"初始化 Anthropic 客户端失败: {exc}") from exc

        logger.info(
            "Agent 初始化完成 model=%s tools=%s max_iterations=%d",
            self.model,
            list(self._tools_by_name.keys()),
            self.max_iterations,
        )

    # ------------------------------------------------------------------
    # 对外主入口
    # ------------------------------------------------------------------
    def run(self, user_input: str) -> str:
        """运行一次 Agent Loop，返回最终的文本答案。

        Args:
            user_input: 用户输入的自然语言问题/指令。

        Returns:
            Claude 给出的最终文本答案。

        Raises:
            AgentError: 调用 Claude API 失败，或超过最大迭代次数仍未得到答案。
        """
        if not user_input or not user_input.strip():
            raise AgentError("user_input 不能为空")

        logger.info("收到用户输入: %s", user_input)
        self.messages.append({"role": "user", "content": user_input})

        claude_tools = self._format_tools_for_claude()

        for iteration in range(1, self.max_iterations + 1):
            logger.debug("Agent Loop 第 %d 轮开始", iteration)

            response = self._call_claude(claude_tools)

            # 把 Claude 的原始回复（可能包含 text + tool_use 多个 block）存入历史
            self.messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "tool_use":
                tool_result_blocks = self._handle_tool_use_blocks(response.content)
                self.messages.append({"role": "user", "content": tool_result_blocks})
                logger.debug("第 %d 轮包含工具调用，已追加 tool_result，继续循环", iteration)
                continue

            # stop_reason 为 end_turn / stop_sequence / max_tokens 等，视为最终答案
            final_answer = self._extract_text(response.content)
            logger.info("Agent 在第 %d 轮得到最终答案", iteration)
            return final_answer

        logger.warning("Agent 达到最大迭代次数 (%d) 仍未得到最终答案", self.max_iterations)
        raise AgentError(
            f"Agent 在 {self.max_iterations} 轮循环后仍未得出最终答案，"
            "请检查工具实现或增大 max_iterations"
        )

    # ------------------------------------------------------------------
    # 工具格式转换
    # ------------------------------------------------------------------
    def _format_tools_for_claude(self) -> List[Dict[str, Any]]:
        """把 self.tools 转换为 Claude Messages API 所需的 tools 字段格式。

        Returns:
            形如 ``[{"name": ..., "description": ..., "input_schema": {...}}, ...]``
            的列表；若某个工具定义不合法，会跳过该工具并记录警告日志。
        """
        formatted: List[Dict[str, Any]] = []
        for tool in self.tools:
            try:
                formatted.append(tool.to_claude_format())
            except Exception as exc:  # noqa: BLE001
                logger.warning("工具 %r 转换为 Claude 格式失败，将被忽略: %s", tool, exc)
        return formatted

    # ------------------------------------------------------------------
    # 工具执行
    # ------------------------------------------------------------------
    def _execute_tool(self, tool_name: str, tool_input: Dict[str, Any]) -> str:
        """执行指定名称的工具，并返回可以回传给 Claude 的字符串结果。

        任何异常都会被捕获并转换为一条描述性的错误信息，而不是让异常
        向上抛出中断整个 Agent Loop —— 这样 Claude 有机会看到错误并自我修正
        （比如换一种参数重新尝试）。

        Args:
            tool_name: 工具名称，对应 Claude tool_use 中的 ``name`` 字段。
            tool_input: 工具的输入参数字典。

        Returns:
            工具执行结果（成功）或错误描述（失败），均为字符串。
        """
        logger.info("执行工具 %s，参数=%s", tool_name, tool_input)

        tool = self._tools_by_name.get(tool_name)
        if tool is None:
            error_msg = f"未知工具: {tool_name!r}，可用工具: {list(self._tools_by_name.keys())}"
            logger.error(error_msg)
            return f"Error: {error_msg}"

        try:
            result = tool.execute(**tool_input)
            logger.info("工具 %s 执行成功", tool_name)
            return str(result)
        except TypeError as exc:
            # 常见于参数缺失/多余/类型不匹配
            logger.error("工具 %s 参数不合法: %s", tool_name, exc)
            return f"Error: 调用工具 '{tool_name}' 时参数不合法: {exc}"
        except Exception as exc:  # noqa: BLE001 - 工具内部的任何异常都不应中断 Agent Loop
            logger.exception("工具 %s 执行时抛出异常", tool_name)
            return f"Error: 执行工具 '{tool_name}' 时发生异常: {exc}"

    def _handle_tool_use_blocks(self, content_blocks: List[Any]) -> List[Dict[str, Any]]:
        """遍历 Claude 返回内容中的所有 tool_use block，逐一执行并收集结果。

        Args:
            content_blocks: ``response.content``，可能包含 text/tool_use 等多种 block。

        Returns:
            一组 ``tool_result`` content block，可直接作为下一条 user 消息的 content。
        """
        tool_results: List[Dict[str, Any]] = []
        for block in content_blocks:
            if getattr(block, "type", None) != "tool_use":
                continue

            result_text = self._execute_tool(block.name, block.input or {})
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result_text,
                }
            )
        return tool_results

    # ------------------------------------------------------------------
    # Claude API 调用与错误处理
    # ------------------------------------------------------------------
    def _call_claude(self, claude_tools: List[Dict[str, Any]]):
        """调用 Claude Messages API，并统一处理各类可能出现的异常。

        Args:
            claude_tools: 通过 ``_format_tools_for_claude`` 生成的工具清单。

        Returns:
            Anthropic SDK 返回的 ``Message`` 对象。

        Raises:
            AgentError: 出现网络错误、鉴权错误、限流或其它 API 错误时抛出，
                原始异常会通过 ``raise ... from exc`` 保留在异常链中。
        """
        try:
            kwargs: Dict[str, Any] = dict(
                model=self.model,
                max_tokens=self.max_tokens,
                system=self.system_prompt,
                messages=self.messages,
            )
            if claude_tools:
                kwargs["tools"] = claude_tools

            return self.client.messages.create(**kwargs)

        except AuthenticationError as exc:
            logger.error("Anthropic API 鉴权失败: %s", exc)
            raise AgentError("Claude API 鉴权失败，请检查 ANTHROPIC_API_KEY 是否正确") from exc
        except RateLimitError as exc:
            logger.error("Anthropic API 触发限流: %s", exc)
            raise AgentError("请求过于频繁，被 Claude API 限流，请稍后重试") from exc
        except APITimeoutError as exc:
            logger.error("Anthropic API 请求超时: %s", exc)
            raise AgentError("调用 Claude API 超时，请检查网络后重试") from exc
        except APIConnectionError as exc:
            logger.error("Anthropic API 连接失败: %s", exc)
            raise AgentError("无法连接到 Claude API，请检查网络连接") from exc
        except APIStatusError as exc:
            logger.error("Anthropic API 返回错误状态: status=%s body=%s", exc.status_code, exc.body)
            raise AgentError(f"Claude API 返回错误 (status={exc.status_code}): {exc.message}") from exc
        except APIError as exc:
            logger.error("Anthropic API 调用出现未分类错误: %s", exc)
            raise AgentError(f"Claude API 调用失败: {exc}") from exc
        except Exception as exc:  # noqa: BLE001 - 兜底，避免未知异常直接崩溃
            logger.exception("调用 Claude API 时发生未知错误")
            raise AgentError(f"调用 Claude API 时发生未知错误: {exc}") from exc

    # ------------------------------------------------------------------
    # 辅助方法
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_text(content_blocks: List[Any]) -> str:
        """从 Claude 返回内容中提取所有 text block 并拼接成最终答案文本。"""
        texts = [block.text for block in content_blocks if getattr(block, "type", None) == "text"]
        return "\n".join(texts).strip()

    def reset(self) -> None:
        """清空当前会话历史，开始一段全新的对话。"""
        logger.info("重置对话历史 (共清除 %d 条消息)", len(self.messages))
        self.messages = []

    def get_history(self) -> List[Dict[str, Any]]:
        """返回当前会话的完整历史消息（浅拷贝，避免外部直接修改内部状态）。"""
        return list(self.messages)


if __name__ == "__main__":
    # 简单的命令行 demo：
    #   1. 配置好 ANTHROPIC_API_KEY 环境变量（或写入 .env）
    #   2. 直接运行 `python -m src.agent`
    import os

    from dotenv import load_dotenv

    from .tools import CalculatorTool, CurrentTimeTool

    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if not os.getenv("ANTHROPIC_API_KEY"):
        print("请先设置环境变量 ANTHROPIC_API_KEY 后再运行本 demo。")
    else:
        demo_agent = Agent(tools=[CalculatorTool(), CurrentTimeTool()])
        try:
            answer = demo_agent.run("现在几点了？另外帮我算一下 123 乘以 456 是多少。")
            print("\n=== 最终答案 ===")
            print(answer)
        except AgentError as err:
            print(f"Agent 运行失败: {err}")
