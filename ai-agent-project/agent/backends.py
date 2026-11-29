"""
backends.py
-----------
Pluggable LLM backends. Each backend implements `.step(messages)` and
returns a normalized AgentStep so agent.py never needs to know which
provider it's talking to.

Three backends:
  - OpenAIBackend    : real function-calling via the OpenAI API
  - AnthropicBackend  : real tool-use via the Anthropic API
  - MockBackend       : zero-dependency, zero-API-key rule-based backend.
                        Lets the whole agent loop run and be demoed/tested
                        with no internet and no API key -- useful for CI,
                        local demos, and for anyone cloning the repo who
                        doesn't want to wire up billing just to try it.

All three speak the same "intermediate" message format:
    {"role": "user"/"assistant"/"tool", "content": str, ...}
and the same tool schema format defined in tools.TOOL_SCHEMAS.
"""

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from tools import TOOL_SCHEMAS


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class AgentStep:
    """What the backend decided to do this turn."""
    type: str  # "final" or "tool_calls"
    content: Optional[str] = None
    tool_calls: List[ToolCall] = field(default_factory=list)


class AgentBackend(ABC):
    @abstractmethod
    def step(self, messages: List[dict]) -> AgentStep:
        ...


# --------------------------------------------------------------------------
# OpenAI backend
# --------------------------------------------------------------------------

class OpenAIBackend(AgentBackend):
    def __init__(self, model: str = "gpt-4o-mini", api_key: Optional[str] = None):
        from openai import OpenAI  # imported lazily so it's optional

        self.client = OpenAI(api_key=api_key)
        self.model = model

    def step(self, messages: List[dict]) -> AgentStep:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
        )
        choice = response.choices[0].message

        if choice.tool_calls:
            calls = [
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=json.loads(tc.function.arguments or "{}"),
                )
                for tc in choice.tool_calls
            ]
            return AgentStep(type="tool_calls", tool_calls=calls)

        return AgentStep(type="final", content=choice.content or "")


# --------------------------------------------------------------------------
# Anthropic backend
# --------------------------------------------------------------------------

class AnthropicBackend(AgentBackend):
    def __init__(self, model: str = "claude-sonnet-5", api_key: Optional[str] = None):
        import anthropic  # imported lazily so it's optional

        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        # Anthropic wants {"name", "description", "input_schema"} per tool
        self.anthropic_tools = [
            {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "input_schema": t["function"]["parameters"],
            }
            for t in TOOL_SCHEMAS
        ]

    def step(self, messages: List[dict]) -> AgentStep:
        # Anthropic keeps system prompts separate from the message list.
        system = ""
        converted = []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            else:
                converted.append(m)

        response = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system,
            messages=converted,
            tools=self.anthropic_tools,
        )

        if response.stop_reason == "tool_use":
            calls = [
                ToolCall(id=block.id, name=block.name, arguments=block.input)
                for block in response.content
                if block.type == "tool_use"
            ]
            return AgentStep(type="tool_calls", tool_calls=calls)

        text = "".join(block.text for block in response.content if block.type == "text")
        return AgentStep(type="final", content=text)


# --------------------------------------------------------------------------
# Mock backend -- no API key, no network, fully deterministic.
# Good for demos, unit tests, and CI.
# --------------------------------------------------------------------------

class MockBackend(AgentBackend):
    """
    A tiny rule-based stand-in for a real LLM. It looks at the latest user
    message (and whether a tool result is already waiting) and decides
    whether to call a tool or answer directly -- just enough "intent
    recognition" to exercise the full agent loop end to end without any
    external dependency.
    """

    CALC_PATTERN = re.compile(r"[-+*/%().\s\d]{3,}")

    def step(self, messages: List[dict]) -> AgentStep:
        last_tool_result = None
        last_user_msg = None
        for m in reversed(messages):
            if m["role"] == "tool" and last_tool_result is None:
                last_tool_result = m
            if m["role"] == "user" and last_user_msg is None:
                last_user_msg = m["content"]
            if last_tool_result and last_user_msg:
                break

        # If a tool already ran, summarize its result as the final answer.
        if last_tool_result is not None and self._tool_already_answered(messages):
            return AgentStep(type="final", content=self._summarize(last_tool_result))

        text = (last_user_msg or "").lower()

        # Intent: weather
        weather_match = re.search(r"weather.*?(?:in|for|at)\s+([a-zA-Z\s]+)", text)
        if weather_match:
            city = weather_match.group(1).strip().rstrip("?.!")
            return AgentStep(
                type="tool_calls",
                tool_calls=[ToolCall(id="call_1", name="get_weather", arguments={"city": city})],
            )

        # Intent: calculator -- look for an arithmetic expression
        math_expr = self._extract_math(text)
        if math_expr:
            return AgentStep(
                type="tool_calls",
                tool_calls=[ToolCall(id="call_1", name="calculate", arguments={"expression": math_expr})],
            )

        # Intent: database / product lookup
        if any(k in text for k in ["product", "stock", "price", "inventory", "database"]):
            sql = self._build_sql(text)
            return AgentStep(
                type="tool_calls",
                tool_calls=[ToolCall(id="call_1", name="query_database", arguments={"sql": sql})],
            )

        return AgentStep(
            type="final",
            content=(
                "I can help with weather lookups, arithmetic, or product/inventory "
                "questions. Try asking something like 'What's the weather in Delhi?', "
                "'What is 24 * 7?', or 'Show me electronics in stock'."
            ),
        )

    def _tool_already_answered(self, messages: List[dict]) -> bool:
        # True once the most recent non-user message is a tool result we haven't summarized yet.
        return messages[-1]["role"] == "tool"

    def _extract_math(self, text: str) -> Optional[str]:
        # Pull out things that look like arithmetic, e.g. "what is 12 * (3+4)"
        candidates = re.findall(r"[\d][\d+\-*/%().\s]*[\d)]", text)
        for c in candidates:
            if any(op in c for op in "+-*/%"):
                return c.strip()
        return None

    def _build_sql(self, text: str) -> str:
        if "electronic" in text:
            return "SELECT * FROM products WHERE category = 'Electronics'"
        if "furniture" in text:
            return "SELECT * FROM products WHERE category = 'Furniture'"
        if "low stock" in text or "out of stock" in text:
            return "SELECT * FROM products WHERE stock < 20"
        return "SELECT * FROM products"

    def _summarize(self, tool_message: dict) -> str:
        try:
            payload = json.loads(tool_message["content"])
        except (json.JSONDecodeError, TypeError):
            return str(tool_message["content"])

        name = tool_message.get("name", "")
        if name == "get_weather":
            if "error" in payload:
                return f"I couldn't get the weather for {payload.get('city')}: {payload['error']}"
            return (
                f"It's currently {payload['condition']} in {payload['city']}, "
                f"{payload['temperature_C']}°C (feels like {payload['feels_like_C']}°C), "
                f"humidity {payload['humidity_pct']}%."
            )
        if name == "calculate":
            if "error" in payload:
                return f"I couldn't evaluate '{payload['expression']}': {payload['error']}"
            return f"{payload['expression']} = {payload['result']}"
        if name == "query_database":
            if "error" in payload:
                return f"Query failed: {payload['error']}"
            rows = payload["rows"]
            if not rows:
                return "No matching products found."
            lines = [f"- {r['name']} ({r['category']}): ${r['price']}, stock: {r['stock']}" for r in rows]
            return f"Found {len(rows)} product(s):\n" + "\n".join(lines)
        return json.dumps(payload)


def get_backend(name: str, model: Optional[str] = None, api_key: Optional[str] = None) -> AgentBackend:
    name = name.lower()
    if name == "openai":
        return OpenAIBackend(model=model or "gpt-4o-mini", api_key=api_key)
    if name == "anthropic":
        return AnthropicBackend(model=model or "claude-sonnet-5", api_key=api_key)
    if name == "mock":
        return MockBackend()
    raise ValueError(f"Unknown backend '{name}'. Choose from: openai, anthropic, mock.")
