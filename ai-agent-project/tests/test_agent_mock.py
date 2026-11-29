"""
End-to-end tests of the full agent loop using the MockBackend, so no API
key or network access is required to verify the agent's control flow:
user message -> tool call decision -> tool execution -> final answer.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "agent"))

from core import Agent  # noqa: E402
from backends import MockBackend  # noqa: E402
from tools import init_db  # noqa: E402


def make_agent():
    init_db()
    return Agent(MockBackend())


def test_calculator_intent_end_to_end():
    agent = make_agent()
    answer, history = agent.run("What is 15 * 3 + 2?")
    assert "47" in answer
    tool_msgs = [m for m in history if m["role"] == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0]["name"] == "calculate"


def test_database_intent_end_to_end():
    agent = make_agent()
    answer, history = agent.run("Show me electronics in stock")
    assert "Wireless Mouse" in answer or "Keyboard" in answer
    tool_msgs = [m for m in history if m["role"] == "tool"]
    assert tool_msgs[0]["name"] == "query_database"


def test_low_stock_intent():
    agent = make_agent()
    answer, history = agent.run("Which products are low stock?")
    assert "product" in answer.lower() or "Standing Desk" in answer


def test_unknown_intent_falls_back_to_help_message():
    agent = make_agent()
    answer, _ = agent.run("Tell me a joke")
    assert "weather" in answer.lower() or "arithmetic" in answer.lower()


def test_conversation_history_accumulates():
    agent = make_agent()
    _, history1 = agent.run("What is 2 + 2?")
    _, history2 = agent.run("And what is 10 / 2?", history=history1)
    assert len(history2) > len(history1)
    user_messages = [m["content"] for m in history2 if m["role"] == "user"]
    assert "What is 2 + 2?" in user_messages
    assert "And what is 10 / 2?" in user_messages
