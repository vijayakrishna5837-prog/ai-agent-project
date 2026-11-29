"""
agent.py
--------
The core agentic loop: given a user message, repeatedly ask the backend
what to do next. If it wants to call tools, execute them locally and feed
the results back in; if it gives a final answer, return it. This is the
same request/act/observe loop that underlies most "AI agent" products.
"""

import json
from typing import List, Optional, Tuple

from backends import AgentBackend, AgentStep
from tools import TOOL_REGISTRY

SYSTEM_PROMPT = (
    "You are a helpful assistant with access to tools: calculate (arithmetic), "
    "get_weather (current weather by city), and query_database (read-only SQL "
    "over a local products table with columns id, name, category, price, stock). "
    "Use a tool whenever it would give a more accurate answer than guessing. "
    "After getting a tool result, respond to the user in plain, friendly language "
    "-- don't just dump raw JSON."
)


class Agent:
    def __init__(self, backend: AgentBackend, max_steps: int = 5, system_prompt: str = SYSTEM_PROMPT):
        self.backend = backend
        self.max_steps = max_steps
        self.system_prompt = system_prompt

    def run(self, user_message: str, history: Optional[List[dict]] = None) -> Tuple[str, List[dict]]:
        """
        Runs the agent loop for one user message.
        Returns (final_answer_text, updated_history).
        """
        messages = list(history) if history else [{"role": "system", "content": self.system_prompt}]
        messages.append({"role": "user", "content": user_message})

        for _ in range(self.max_steps):
            step: AgentStep = self.backend.step(messages)

            if step.type == "final":
                messages.append({"role": "assistant", "content": step.content})
                return step.content, messages

            # type == "tool_calls" -- execute each requested tool and
            # append its result, then loop back so the backend can see it.
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": c.id, "name": c.name, "arguments": c.arguments} for c in step.tool_calls
                    ],
                }
            )

            for call in step.tool_calls:
                fn = TOOL_REGISTRY.get(call.name)
                if fn is None:
                    result = {"error": f"Unknown tool '{call.name}'"}
                else:
                    try:
                        result = fn(**call.arguments)
                    except Exception as e:
                        result = {"error": f"Tool '{call.name}' raised an exception: {e}"}

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "content": json.dumps(result),
                    }
                )

        fallback = "I wasn't able to finish within the allowed number of steps."
        messages.append({"role": "assistant", "content": fallback})
        return fallback, messages
