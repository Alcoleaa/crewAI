# CLAUDE.md — CrewAI Codebase Guide

This document provides a comprehensive reference for AI assistants working in this repository. It covers architecture, conventions, workflows, and key patterns to follow when modifying or extending the codebase.

---

## Project Overview

**crewAI** (v0.35.0) is a Python framework for orchestrating role-playing, autonomous AI agents. It enables multiple AI agents to collaborate on complex tasks through structured processes.

- **Repository:** https://github.com/joaomdmoura/crewai
- **Python:** `>=3.10, <=3.13`
- **Package manager:** Poetry
- **Primary LLM integration:** LangChain + OpenAI (GPT-4o by default)

---

## Repository Structure

```
crewAI/
├── src/crewai/                  # Main library source
│   ├── __init__.py              # Public API: Agent, Crew, Process, Task
│   ├── agent.py                 # Concrete Agent implementation
│   ├── crew.py                  # Crew orchestrator
│   ├── task.py                  # Task definition and execution
│   ├── process.py               # Process enum (sequential, hierarchical)
│   ├── agents/                  # Agent internals
│   │   ├── agent_builder/       # BaseAgent ABC and executor mixin
│   │   │   ├── base_agent.py    # Abstract base class for all agents
│   │   │   ├── base_agent_executor_mixin.py
│   │   │   └── utilities/       # Tool helpers, output converters, token tracking
│   │   ├── cache/               # CacheHandler for tool result caching
│   │   ├── executor.py          # CrewAgentExecutor (LangChain AgentExecutor subclass)
│   │   ├── parser.py            # CrewAgentParser for LLM output parsing
│   │   └── tools_handler.py     # ToolsHandler
│   ├── cli/                     # CLI entry point (click)
│   │   ├── cli.py               # Commands: create, version, train
│   │   ├── create_crew.py       # Scaffolding for new crew projects
│   │   ├── train_crew.py        # Training runner
│   │   └── templates/           # Project scaffold templates
│   │       ├── crew.py          # Example crew using @CrewBase decorators
│   │       ├── main.py          # Entry point template
│   │       └── config/
│   │           ├── agents.yaml  # Agent config template
│   │           └── tasks.yaml   # Task config template
│   ├── memory/                  # Memory subsystems
│   │   ├── memory.py            # Base Memory class
│   │   ├── short_term/          # RAG-based short-term memory (embedchain)
│   │   ├── long_term/           # SQLite-backed long-term memory
│   │   ├── entity/              # Entity memory (RAG)
│   │   └── contextual/          # ContextualMemory — aggregates STM+LTM+EM for tasks
│   ├── project/                 # Project-level decorators and base class
│   │   ├── annotations.py       # @agent, @task, @crew decorators + memoize
│   │   └── crew_base.py         # @CrewBase class decorator
│   ├── tasks/
│   │   └── task_output.py       # TaskOutput dataclass
│   ├── telemetry/               # OpenTelemetry integration (usage tracking)
│   ├── tools/                   # Tool abstractions
│   │   ├── agent_tools.py       # Delegation and ask-question tools
│   │   ├── cache_tools.py       # Cache hit/miss tools
│   │   ├── tool_calling.py      # Function-calling LLM integration
│   │   ├── tool_output_parser.py
│   │   └── tool_usage.py        # ToolUsage — repeated-use detection, error handling
│   ├── translations/
│   │   └── en.json              # All prompt slices and error messages (i18n)
│   └── utilities/               # Supporting utilities
│       ├── constants.py         # TRAINING_DATA_FILE, TRAINED_AGENTS_DATA_FILE
│       ├── converter.py         # LLM-based text→Pydantic/JSON converter
│       ├── i18n.py              # I18N class for loading translations
│       ├── logger.py            # Logger with color support
│       ├── paths.py             # db_storage_path helper
│       ├── printer.py           # Colored terminal output
│       ├── prompts.py           # Prompt assembly (Prompts class)
│       ├── rpm_controller.py    # Rate limiting (requests per minute)
│       ├── token_counter_callback.py  # Token usage tracking
│       ├── training_handler.py  # Pickle-based training data persistence
│       └── evaluators/
│           └── task_evaluator.py  # LLM-based evaluation of training data
├── tests/                       # Pytest test suite
│   ├── conftest.py
│   ├── agent_test.py
│   ├── crew_test.py
│   ├── task_test.py
│   ├── project_test.py
│   ├── cassettes/               # VCR cassettes for HTTP replay in tests
│   ├── agent_tools/
│   ├── cli/
│   ├── memory/
│   └── utilities/
├── docs/                        # MkDocs documentation source
├── pyproject.toml               # Poetry project config
├── mkdocs.yml                   # Documentation config
└── .pre-commit-config.yaml      # ruff linting/formatting hooks
```

---

## Core Concepts and Architecture

### Public API

The library exports four primary classes from `src/crewai/__init__.py`:

```python
from crewai import Agent, Crew, Process, Task
```

### Agent

`src/crewai/agent.py` — Concrete agent class extending `BaseAgent`.

Key fields:
- `role` (str) — defines the agent's persona/role
- `goal` (str) — the agent's objective
- `backstory` (str) — context shaping the agent's behavior
- `llm` — defaults to `ChatOpenAI(model=os.environ.get("OPENAI_MODEL_NAME", "gpt-4o"))`
- `tools` (List) — tools the agent can use
- `max_iter` (int, default=25) — max iterations per task
- `allow_delegation` (bool, default=True) — whether agent can delegate to peers
- `verbose` (bool, default=False)
- `cache` (bool, default=True) — cache tool results
- `max_rpm` (Optional[int]) — rate limit for this agent
- `function_calling_llm` — separate LLM for tool calling (overrides crew-level)
- `allow_code_execution` (bool, default=False) — enables CodeInterpreterTool

The agent's `id` field is auto-generated (UUID4); users must not set it.

### Task

`src/crewai/task.py` — Defines work for an agent to perform.

Key fields:
- `description` (str, required) — what to do
- `expected_output` (str, required) — what the result should look like
- `agent` (Optional[BaseAgent]) — assigned agent
- `tools` (Optional[List]) — restricts tools available for this specific task
- `context` (Optional[List[Task]]) — other tasks whose output feeds into this task
- `async_execution` (bool, default=False) — runs in a thread
- `output_json` (Optional[Type[BaseModel]]) — parse output as JSON dict
- `output_pydantic` (Optional[Type[BaseModel]]) — parse output as Pydantic model
- `output_file` (Optional[str]) — write result to file
- `human_input` (bool, default=False) — pause for human review before finalizing
- `callback` (Optional[Any]) — called with `TaskOutput` after completion

**Constraint:** `output_json` and `output_pydantic` are mutually exclusive.

Tasks support `{variable}` interpolation in `description` and `expected_output` via `interpolate_inputs(inputs: dict)`.

### Crew

`src/crewai/crew.py` — Orchestrates agents and tasks.

Key fields:
- `agents` (List[BaseAgent], required) — crew members
- `tasks` (List[Task], required) — work to complete
- `process` (Process, default=`Process.sequential`) — execution strategy
- `memory` (bool, default=False) — enables STM + LTM + Entity memory
- `cache` (bool, default=True) — shared tool result cache
- `max_rpm` (Optional[int]) — crew-level rate limit (per agent)
- `manager_llm` — required when `process=Process.hierarchical`
- `manager_agent` (Optional[BaseAgent]) — custom manager for hierarchical process
- `verbose` (Union[int, bool], default=0)
- `full_output` (bool, default=False) — return dict with all task outputs + metrics
- `output_log_file` (Optional[Union[bool, str]]) — log execution to file
- `step_callback` / `task_callback` — hooks into agent step / task completion
- `embedder` (dict, default=`{"provider": "openai"}`) — for memory embeddings
- `share_crew` (bool, default=False) — opt-in telemetry sharing

**Kickoff methods:**
- `crew.kickoff(inputs={})` — synchronous execution
- `crew.kickoff_async(inputs={})` — async wrapper
- `crew.kickoff_for_each(inputs=[...])` — runs crew once per input dict
- `crew.kickoff_for_each_async(inputs=[...])` — async variant
- `crew.train(n_iterations, inputs={})` — training mode (enables human_input on all tasks)

### Process

`src/crewai/process.py` — Enum with two values:
- `Process.sequential` — tasks run in order, each agent gets previous task output as context
- `Process.hierarchical` — a manager agent delegates to and coordinates workers

### Memory System

Three memory stores, all optional (enabled via `crew.memory=True`):
- **ShortTermMemory** — RAG search via embedchain, scoped to current run
- **LongTermMemory** — SQLite storage (`~/.local/share/crewai/<crew_name>/long_term_memory_storage.db`)
- **EntityMemory** — RAG-based entity tracking

`ContextualMemory` (`src/crewai/memory/contextual/contextual_memory.py`) aggregates all three stores and injects relevant context into each task prompt.

---

## Development Workflows

### Setup

```bash
# Install dependencies (including dev and test groups)
poetry install

# Install with optional tools support
poetry install -E tools

# Install pre-commit hooks
pre-commit install
```

### Running Tests

```bash
# All tests
pytest

# Specific file
pytest tests/crew_test.py

# With VCR cassette replay (default — no real API calls)
pytest tests/agent_test.py
```

Tests use **pytest-vcr** with recorded HTTP cassettes in `tests/cassettes/` and `tests/*/cassettes/`. New tests that make real LLM calls need to record cassettes first.

### Linting and Formatting

Pre-commit hooks use **ruff** (configured in `.pre-commit-config.yaml`):
```bash
# Run manually
ruff check --fix src/
ruff format src/
```

Templates in `src/crewai/cli/templates/` are excluded from ruff.

### Type Checking

```bash
mypy src/crewai/
```

`pyproject.toml` mypy config:
- `ignore_missing_imports = true`
- `disable_error_code = 'import-untyped'`
- Excludes `cli/templates/main.py` and `cli/templates/crew.py`

### CLI Usage

```bash
# Create a new crew project
crewai create my_project

# Check installed version
crewai version
crewai version --tools

# Train a crew
crewai train --n_iterations 5
```

The `crewai` CLI entrypoint is defined at `src/crewai/cli/cli.py` and registered in `pyproject.toml` under `[tool.poetry.scripts]`.

### Documentation

```bash
mkdocs serve   # local preview
mkdocs build   # build static site
```

---

## Key Conventions

### Pydantic Models

All core classes (`Agent`, `Task`, `Crew`) are **Pydantic v2 `BaseModel`** subclasses:
- Use `Field(description=..., default=...)` for all fields
- Use `@field_validator` and `@model_validator` for validation logic
- The `id` field is always auto-generated UUID4 and must never be set by users — enforced via `@field_validator("id", mode="before")`
- Config is handled via `ConfigDict(arbitrary_types_allowed=True)`
- Private attributes use `PrivateAttr()` (e.g., `_logger`, `_rpm_controller`)

### Abstract Base Class Pattern

`BaseAgent` (`src/crewai/agents/agent_builder/base_agent.py`) is an ABC that third-party agent integrations must implement. Required abstract methods:
- `execute_task(task, context, tools) -> str`
- `create_agent_executor(tools=None) -> None`
- `_parse_tools(tools) -> List`
- `get_delegation_tools(agents) -> List`
- `get_output_converter(llm, text, model, instructions)`

### Decorator-Based Project Pattern

Use the `@CrewBase`, `@agent`, `@task`, `@crew` decorators from `crewai.project` for structured crew definitions:

```python
from crewai.project import CrewBase, agent, crew, task

@CrewBase
class MyCrew:
    agents_config = 'config/agents.yaml'
    tasks_config = 'config/tasks.yaml'

    @agent
    def researcher(self) -> Agent:
        return Agent(config=self.agents_config['researcher'], verbose=True)

    @task
    def research_task(self) -> Task:
        return Task(config=self.tasks_config['research_task'], agent=self.researcher())

    @crew
    def crew(self) -> Crew:
        return Crew(agents=self.agents, tasks=self.tasks, process=Process.sequential)
```

- `@agent` and `@task` methods are **memoized** (called once, result cached)
- `@task` methods are collected in registration order (important for sequential process)
- `@crew` automatically populates `self.agents` and `self.tasks` from decorated methods
- `@CrewBase` auto-loads `agents_config` and `tasks_config` YAML files relative to the class file's directory

### YAML Config Format

`config/agents.yaml`:
```yaml
researcher:
  role: "{topic} Senior Data Researcher"
  goal: "Uncover cutting-edge developments in {topic}"
  backstory: "You're a seasoned researcher..."
```

`config/tasks.yaml`:
```yaml
research_task:
  description: "Conduct thorough research about {topic}"
  expected_output: "A list with 10 bullet points about {topic}"
```

Curly-brace variables in YAML are filled by `crew.kickoff(inputs={"topic": "AI"})`.

### Internationalization (i18n)

All agent prompt text comes from `src/crewai/translations/en.json`. Never hardcode prompt strings in Python — use `i18n.slice("key")` or `i18n.retrieve("section", "key")`. Custom prompts can be provided via `crew.prompt_file`.

### Tool Integration

- LangChain tools work natively
- `crewai-tools` package provides `BaseTool` — use `.to_langchain()` for conversion (handled automatically in `Agent._parse_tools`)
- Tools are shared across tasks by default; restrict with `task.tools=[...]`
- Cache is per-tool-name+args; disable per-agent with `agent.cache=False`

### Training System

- `crew.train(n_iterations)` enables `human_input=True` on all tasks and disables delegation
- Feedback is stored to `training_data.pkl` via `CrewTrainingHandler`
- After training, `TaskEvaluator` summarizes feedback into `trained_agents_data.pkl`
- On subsequent normal runs, agents load their trained suggestions and append them to task prompts

### Output Types

Tasks support three structured output modes (mutually exclusive for JSON/Pydantic):
1. Raw string (default)
2. `output_json=MyModel` → returns `dict`
3. `output_pydantic=MyModel` → returns Pydantic model instance
4. `output_file="path/to/file.md"` → writes to disk (combinable with above)

For non-GPT LLMs, the converter uses `PydanticSchemaParser` to include the schema in the conversion instruction.

### Telemetry

The `Telemetry` class (`src/crewai/telemetry/telemetry.py`) uses OpenTelemetry to track crew creation and execution. It is always initialized but only sends data when `share_crew=True`.

---

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | required | OpenAI authentication |
| `OPENAI_MODEL_NAME` | `gpt-4o` | Default model for agents |

The `@CrewBase` decorator calls `load_dotenv()` automatically, so `.env` files at the project root are loaded.

---

## Testing Conventions

- Test files are in `tests/` and mirror the source structure
- Use `pytest` with `@pytest.mark.vcr` for tests that call LLMs (records/replays HTTP)
- Cassette files are stored as `tests/cassettes/<test_function_name>.yaml`
- Use `unittest.mock.patch` for mocking LLM calls without VCR
- Test agents are instantiated at module level (e.g., `researcher = Agent(...)`) and reused
- The `conftest.py` sets up fixtures and VCR configuration

---

## Common Patterns to Follow

1. **Adding a new agent capability:** Extend `BaseAgent` and implement all abstract methods. Follow the `Agent` class in `agent.py` as the reference implementation.

2. **Adding a new process type:** Add to the `Process` enum in `process.py`, then implement `_run_<process>_process()` in `crew.py`.

3. **Adding a new memory type:** Create a subclass of `Memory` in `src/crewai/memory/`, add it to `Crew`'s private attributes, and wire it into `ContextualMemory`.

4. **Adding new prompt text:** Add to `src/crewai/translations/en.json` under the appropriate section; access via `I18N().slice("key")`.

5. **Adding a CLI command:** Add a `@crewai.command()` function in `src/crewai/cli/cli.py`.

6. **Task output parsing:** If the agent's LLM is not GPT (detected via `Task._is_gpt()`), the framework uses `PydanticSchemaParser` to generate an explicit schema string for the conversion prompt.
