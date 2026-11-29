# AI Agent — Tool-Using Chatbot

A small but complete agentic chatbot that demonstrates **function calling /
tool use**: the LLM decides *when* and *which* tool to call, the code
executes it locally, and the result is fed back so the model can give a
grounded final answer — the same request → act → observe loop used by
production AI agents.

## What it can do

The agent has three tools:

| Tool | What it does |
|---|---|
| `calculate` | Safely evaluates arithmetic expressions (AST-restricted — no `eval`, can't run arbitrary code) |
| `get_weather` | Looks up live current weather for a city via the free [wttr.in](https://wttr.in) API |
| `query_database` | Runs **read-only** `SELECT` queries against a local SQLite `products` table |

## Why it's built this way

- **Pluggable backends** (`agent/backends.py`): the agent loop doesn't care
  whether it's talking to OpenAI, Anthropic, or a rule-based mock — they all
  implement the same `step(messages) -> AgentStep` interface. Swapping
  providers is a one-line change.
- **MockBackend included**: a zero-dependency, zero-API-key backend that
  does simple keyword-based intent detection. This means the **entire
  project runs and can be demoed instantly** — clone it, run one command,
  no billing setup required — while still exercising the real agent loop,
  tool execution, and conversation history.
- **Tested**: 15 passing unit/integration tests (`tests/`) cover the tools
  in isolation (including a mocked weather API call, so tests run offline)
  and the full agent loop end-to-end via `MockBackend`.
- **Safety-conscious tools**: the calculator uses a restricted AST walker
  instead of `eval()`, and the database tool rejects any query that isn't a
  `SELECT` before it ever reaches SQLite.

## Project structure

```
ai-agent-project/
├── agent/
│   ├── tools.py       # the 3 tools + their function-calling JSON schemas
│   ├── backends.py    # OpenAI / Anthropic / Mock backends (common interface)
│   └── core.py        # the agent loop: decide -> call tool -> observe -> repeat
├── tests/
│   ├── test_tools.py       # unit tests for each tool (offline, mocked network)
│   └── test_agent_mock.py  # end-to-end agent loop tests via MockBackend
├── data/
│   └── store.db       # auto-created SQLite DB with sample product data
├── cli.py              # interactive chat CLI
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run it (no API key needed)

```bash
python cli.py --backend mock
```

```
AI agent ready (backend: mock). Type 'exit' to quit.

You: What is 24 * 7?
Agent: 24 * 7 = 168

You: Show me electronics in stock
Agent: Found 4 product(s):
- Wireless Mouse (Electronics): $19.99, stock: 120
- Mechanical Keyboard (Electronics): $59.99, stock: 45
- USB-C Hub (Electronics): $24.99, stock: 80
- Noise Cancelling Headphones (Electronics): $89.99, stock: 25

You: Which products are low stock?
Agent: Found 1 product(s):
- Standing Desk (Furniture): $249.99, stock: 12
```

## Run it with a real LLM

```bash
export OPENAI_API_KEY=sk-...
python cli.py --backend openai

# or

export ANTHROPIC_API_KEY=sk-ant-...
python cli.py --backend anthropic
```

With a real backend, the model itself decides when to call tools (true
function calling), handles follow-up questions, phrasing variations, and
multi-tool requests far better than the mock's keyword matching —
the mock exists purely so the project is runnable and testable without
any API key.

## Run the tests

```bash
pytest tests/ -v
```

All 15 tests pass offline — the weather test mocks the HTTP call rather
than hitting the real network, so CI never depends on external services.

## Extending it

To add a new tool:
1. Write the function in `agent/tools.py`.
2. Add it to `TOOL_REGISTRY` and describe it in `TOOL_SCHEMAS`.
3. (Optional) Teach `MockBackend` a keyword pattern for it, so it's
   demoable without a real API key too.

That's it — `core.py`'s loop and both real backends pick it up automatically.

## Tech stack

Python · OpenAI API · Anthropic API · SQLite · pytest
