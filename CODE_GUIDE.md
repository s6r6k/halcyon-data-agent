# Halcyon Air Data Agent: Code Guide

## What this agent does

This website answers questions about sample airline routes, flights and passenger comments. It asks an AI model to make a plan and use Python tools to look up and calculate answers. A second model checks whether the answer is supported by those tool results.

## Every file in the repo

| File | Layer | What it does | Built in stage |
|---|---|---|---|
| `README.md` | Project guide | Introduces the project, setup, endpoints and secret-key rules. | Workshop setup |
| `HANDBOOK.md` | Workshop guide | Walks a beginner through the workshop and common problems. | Workshop setup |
| `AGENTS.md` | Agent instructions | Sets repository rules and the beginner-friendly teaching format. | Workshop setup |
| `pyproject.toml` | Project configuration | Declares Python requirements, dependencies and pytest settings. | Workshop setup |
| `uv.lock` | Dependency lock | Records exact dependency versions for repeatable installs. | Workshop setup |
| `.env.example` | Configuration template | Shows the variable names for OpenRouter and Hugging Face; it contains placeholders, not a real key. | Workshop setup |
| `.gitignore` | Safety | Keeps secret environment files and local development files out of Git. | Workshop setup |
| `.gitattributes` | Git configuration | Asks Git to normalise text files to consistent line endings. | Workshop setup |
| `.codex/hooks.json` | Codex configuration | Runs the workshop guard script when a Codex session starts and before shell or patch tools. | Workshop setup |
| `.codex/hooks/guard.py` | Safety | Blocks commands that could expose `.env`, edit tests, install packages, or commit and push. | Workshop setup |
| `.agents/skills/workshop-stage/SKILL.md` | Workshop instructions | Gives Codex the process and limits for building one stage at a time. | Workshop setup |
| `.agents/skills/workshop-stage/references/stage-1.md` | Stage specification | Specifies the catalogue and row-reading tools. | Stage 1 |
| `.agents/skills/workshop-stage/references/stage-2.md` | Stage specification | Specifies the ReAct tool-use loop. | Stage 2 |
| `.agents/skills/workshop-stage/references/stage-3.md` | Stage specification | Specifies structured planning and arithmetic feature engineering. | Stage 3 |
| `.agents/skills/workshop-stage/references/stage-4.md` | Stage specification | Specifies sentiment prediction using Hugging Face with an offline fallback. | Stage 4 |
| `.agents/skills/workshop-stage/references/stage-5.md` | Stage specification | Specifies the LLM-as-a-judge check and one retry. | Stage 5 (stretch) |
| `.agents/skills/workshop-stage/references/stage-6.md` | Stage specification | Specifies this beginner-friendly code guide. | Stage 6 |
| `.agents/skills/explain-code/SKILL.md` | Workshop instructions | Defines the required contents and format of `CODE_GUIDE.md`. | Stage 6 |
| `.agents/skills/tutor/SKILL.md` | Workshop instructions | Defines how Codex explains code and errors without changing files. | Workshop support |
| `.agents/skills/preflight-check/SKILL.md` | Workshop instructions | Lists checks to do before publishing the project to GitHub. | Workshop support |
| `app/__init__.py` | Python package | Marks `app` as an importable Python package. | Workshop setup |
| `app/main.py` | Web API | Serves the chat page and exposes health and chat endpoints. | Starter; API used throughout |
| `app/static/index.html` | Browser interface | Draws the chat, sends questions to the API and displays plans, tools, traces and judge verdicts. | Starter; surfaced across stages |
| `app/schemas.py` | Data contracts | Defines Pydantic models for API requests, tool arguments, plans, verdicts and shared agent state. | Starter; supports all stages |
| `app/llm.py` | Model connection | Loads configuration and makes OpenRouter Responses API calls for free text or structured output. | Starter; planning in Stage 3, judging in Stage 5 |
| `app/tools.py` | Data tools | Loads CSV tables and implements catalogue, row, calculation and sentiment tools. | Stages 1, 3 and 4 |
| `app/predict.py` | Prediction | Classifies comments with Hugging Face when configured, or a small offline keyword fallback. | Stage 4 |
| `app/graph.py` | Orchestration | Runs the plan, action, judge and answer nodes with limits on retries and tool rounds. | Stages 2, 3 and 5 |
| `data/routes.csv` | Sample data | Contains the route catalogue. | Starter data |
| `data/flights.csv` | Sample data | Contains September 2026 flight rows and numeric fields for calculations. | Starter data |
| `data/feedback.csv` | Sample data | Contains passenger comments linked to routes and flights. | Starter data |
| `tests/test_stages.py` | Checks | Uses predictable fake model responses to check each workshop stage without making API calls. | Workshop checks |
| `submission-qr.png` | Workshop asset | Provides the workshop submission QR code image. | Workshop setup |

## The journey of one question

For “What is the average load factor for each route?”, these functions pass the question through the app:

1. `app/static/index.html` — `ask(message)` adds the question to the page and sends it as JSON to `/api/chat`.
2. `app/main.py` — `chat(request)` receives the request and calls `run_graph(request.message)`.
3. `app/graph.py` — `run_graph(question)` creates an `AgentState` and follows the node names returned by each step.
4. `app/graph.py` — `plan_node(state)` calls `llm.parse` for a `Plan` and places that plan beside the question in `state.messages`.
5. `app/graph.py` — `act_node(state)` calls `llm.respond`. The model selects `compute`, and the agent runs it with `asyncio.to_thread`.
6. `app/tools.py` — `run_tool(name, raw_arguments)` validates the JSON with the tool's Pydantic model, then invokes `compute`.
7. `app/tools.py` — `compute(args)` divides passengers by seats for each copied flight row, groups the results by route, and calculates each mean.
8. `app/graph.py` — `act_node` sends the calculation back to the model; the model writes a draft answer. `judge_node` checks it against recorded tool results, and `answer_node` saves the final answer.
9. `app/main.py` and `app/static/index.html` — `chat` returns the answer and trace; `ask` displays them, and `renderTrace(data)` shows the plan, tool calls and judge verdict when opened.

## Key workflows with code

### Tools and their schemas

`app/tools.py` — `TOOLS` connects each public name and argument model to its Python function:

```python
TOOLS: dict[str, Tool] = {
    t.name: t
    for t in [
        Tool(name="list_tables", description="List every table in the Halcyon Air catalogue.", args_model=ListTablesArgs, fn=list_tables),
        Tool(name="describe_table", description="Get column names, types and example values for one table.", args_model=DescribeTableArgs, fn=describe_table),
        Tool(name="read_rows", description="Read rows from a table, with optional filters.", args_model=ReadRowsArgs, fn=read_rows),
        Tool(name="compute", description="Do arithmetic feature engineering on rows in memory, then aggregate (mean, sum, min, max, count), optionally grouped.", args_model=ComputeArgs, fn=compute),
        Tool(name="predict_sentiment", description="Predict POSITIVE or NEGATIVE sentiment for passenger feedback comments with a Hugging Face model, and count the labels.", args_model=PredictSentimentArgs, fn=predict_sentiment),
    ]
}
```

`app/tools.py` — `tool_schemas` turns those argument models into schemas the model can receive:

```python
def tool_schemas() -> list[dict]:
    """The tool list in the format the OpenAI Responses API expects."""
    return [
        {
            "type": "function",
            "name": t.name,
            "description": t.description,
            "parameters": _inline_refs(t.args_model.model_json_schema()),
        }
        for t in TOOLS.values()
    ]
```

`app/tools.py` — `run_tool` validates model-produced JSON before calling a tool and turns common errors into results:

```python
def run_tool(name: str, raw_arguments: str) -> dict:
    """Validate the LLM's arguments with Pydantic, run the tool, and never crash the agent."""
    if name not in TOOLS:
        return {"error": f"Unknown tool '{name}'"}
    tool = TOOLS[name]
    try:
        args = tool.args_model.model_validate(json.loads(raw_arguments or "{}"))
        return tool.fn(args)
    except NotImplementedError:
        return {"error": f"Tool '{name}' has not been built yet. Finish its workshop stage."}
    except (ValidationError, ValueError, KeyError, json.JSONDecodeError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
```

The registry makes tools discoverable without giving the model direct Python access. Pydantic checks the arguments at the boundary, and `run_tool` keeps expected data or validation errors inside the conversation.

### The ReAct loop

`app/graph.py` — `act_node` asks the model for the next action, keeps its output, and detects tool calls:

```python
async def act_node(state: AgentState) -> str:
    """ReAct: the model Reasons, picks a tool (Act), we run it, it reads the result (Observe). Repeat."""
    for round_number in range(1, MAX_TOOL_ROUNDS + 1):
        response = await llm.respond(AGENT_INSTRUCTIONS, state.messages, tool_schemas())
        state.messages.extend(response.output)
        calls = [item for item in response.output if item.type == "function_call"]
        if not calls:
            state.draft_answer = response.output_text
            state.log("act", f"answered after {round_number - 1} tool round(s)")
            return "judge"
```

`app/graph.py` — `act_node` executes each call in a worker thread and returns its result to the model:

```python
        for call in calls:
            result = await asyncio.to_thread(run_tool, call.name, call.arguments)
            result_text = json.dumps(result, default=str)
            state.messages.append({
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": result_text,
            })
            state.tool_calls.append(ToolCallRecord(
                tool=call.name,
                arguments=json.loads(call.arguments or "{}"),
                result_preview=result_text[:400],
            ))
            state.log("act", f"called {call.name}")
```

This is ReAct: the model reasons, acts by requesting a tool, then observes the tool output in its next turn. The loop ends when the model answers or after `MAX_TOOL_ROUNDS` calls, so it cannot continue forever.

### Planning with structured output

`app/graph.py` — `plan_node` asks for a plan object and adds its JSON form to the agent's conversation:

```python
async def plan_node(state: AgentState) -> str:
    """Chain-of-thought made visible: write a structured plan before acting."""
    state.plan = await llm.parse(PLANNER_INSTRUCTIONS, state.question, Plan)
    state.log("plan", "; ".join(f"{s.step}. {s.tool}: {s.purpose}" for s in state.plan.steps))
    state.messages = [{
        "role": "user",
        "content": f"Question: {state.question}\n\nPlan:\n{state.plan.model_dump_json(indent=2)}",
    }]
    return "act"
```

`app/llm.py` — `parse` requests the structured reply and returns the validated Pydantic object:

```python
async def parse(instructions: str, user_text: str, schema: type[T]) -> T:
    """Ask for a reply that must match a Pydantic class (structured output)."""
    response = await get_client().responses.parse(
        instructions=instructions,
        input=[{"role": "user", "content": user_text}],
        text_format=schema,
        **_common_params(),
    )
    return response.output_parsed
```

`app/schemas.py` — `Plan` gives the model's plan a predictable shape:

```python
class PlanStep(BaseModel):
    step: int
    tool: ToolName
    purpose: str


class Plan(BaseModel):
    """The plan the agent writes before it touches any data."""

    goal: str
    steps: list[PlanStep]
```

Structured output means the reply must fit a known shape. Here each plan step has a number, a tool name from `ToolName`, and a short purpose, so later code can display the plan reliably.

### Feature engineering

`app/tools.py` — `compute` copies the filtered rows, then adds each derived column before aggregation:

```python
def compute(args: ComputeArgs) -> dict:
    """Filter rows, add derived columns with arithmetic, then aggregate.

    Example: load factor per route
      derive    load_factor = passengers divide seats
      group_by  route
      aggregate mean of load_factor
    """
    rows = [dict(row) for row in apply_filters(load_table(args.table), args.filters)]
    for derive in args.derive:
        for row in rows:
            left = _operand(row, derive.left)
            right = _operand(row, derive.right)
            if derive.op == "add":
                value = left + right
            elif derive.op == "subtract":
                value = left - right
            elif derive.op == "multiply":
                value = left * right
            else:
                value = left / right if right != 0 else 0.0
            row[derive.name] = value
```

`app/tools.py` — `compute` groups values when requested and builds the result:

```python
    if args.group_by is None:
        values = [
            1.0 if args.aggregate == "count" else float(row[args.column])
            for row in rows
        ]
        result = _aggregate(values, args.aggregate)
    else:
        groups: dict[str, list[float]] = {}
        for row in rows:
            group = str(row[args.group_by])
            value = 1.0 if args.aggregate == "count" else float(row[args.column])
            groups.setdefault(group, []).append(value)
        result = {
            group: _aggregate(values, args.aggregate)
            for group, values in sorted(groups.items())
        }
```

Feature engineering means creating useful values from existing columns, such as passengers divided by seats. The copied dictionaries protect the cached source table, and grouping lets one tool call calculate a separate result for each route.

### The predictive model

`app/tools.py` — `predict_sentiment` filters feedback, asks the classifier for labels, and counts each label:

```python
def predict_sentiment(args: PredictSentimentArgs) -> dict:
    """Run the sentiment model over feedback comments and summarise the labels."""
    rows = apply_filters(load_table("feedback"), args.filters)[: args.limit]
    predictions, source = classify_comments([row["comment"] for row in rows])
    per_row = []
    counts: dict[str, int] = {}
    for row, prediction in zip(rows, predictions):
        label = prediction["label"]
        per_row.append({
            "feedback_id": row["feedback_id"],
            "route": row["route"],
            "label": label,
            "score": prediction["score"],
        })
        counts[label] = counts.get(label, 0) + 1
```

`app/predict.py` — `classify_comments` tries Hugging Face and falls back when there is no token or a call fails:

```python
def classify_comments(comments: list[str]) -> tuple[list[dict], str]:
    """Return one {label, score} per comment, plus which model produced them."""
    token = os.getenv("HF_TOKEN", "").strip()
    if token:
        try:
            from huggingface_hub import InferenceClient

            client = InferenceClient(token=token, timeout=20)
            results = []
            for text in comments:
                top = client.text_classification(text, model=HF_MODEL)[0]
                results.append({"label": top.label.upper(), "score": round(float(top.score), 3)})
            return results, f"huggingface:{HF_MODEL}"
        except Exception as exc:
            print(f"[predict] Hugging Face call failed, using fallback: {exc}")
    return [_fallback(comment) for comment in comments], "fallback"
```

The output records which source produced the predictions, each label and score, and the share marked negative. The fallback is a simple keyword counter: it keeps this tool usable offline, but it is much less capable than a trained language model.

### LLM-as-a-judge

`app/graph.py` — `judge_node` presents the question, tool results and draft to a model that returns a `Verdict`:

```python
async def judge_node(state: AgentState) -> str:
    """LLM-as-a-judge: a second model call checks the draft against the evidence."""
    evidence = "\n".join(
        f"- {call.tool}({call.arguments}) -> {call.result_preview}"
        for call in state.tool_calls
    ) or "- (no tools called)"
    prompt = (
        f"Question: {state.question}\n\nTool results:\n{evidence}"
        f"\n\nDraft answer:\n{state.draft_answer}"
    )
    state.verdict = await llm.parse(JUDGE_INSTRUCTIONS, prompt, Verdict)
```

`app/schemas.py` — `Verdict` restricts the judge response to three fields:

```python
class Verdict(BaseModel):
    """LLM-as-a-judge result: is the draft answer supported by the tool results?"""

    grounded: bool
    score: int = Field(ge=1, le=5)
    feedback: str
```

`judge_node` logs the review and sends an ungrounded answer back to `act` once. `Verdict` is still a model's judgement, so it is a useful review step rather than a mathematical proof that the answer is correct.

### Graph orchestration and state

`app/graph.py` — `NODES` maps the step names to the functions that perform them:

```python
NODES: dict[str, Callable[[AgentState], Awaitable[str]]] = {
    "plan": plan_node,
    "act": act_node,
    "judge": judge_node,
    "answer": answer_node,
}
```

`app/graph.py` — `run_graph` follows each returned next-step name until the graph ends or hits its limit:

```python
async def run_graph(question: str, start: str = "plan") -> AgentState:
    state = AgentState(question=question)
    node, steps = start, 0
    while node != "END":
        steps += 1
        if steps > MAX_GRAPH_STEPS:
            state.final_answer = state.draft_answer or "Stopped: the graph took too many steps."
            state.log("graph", "stopped: step limit reached")
            break
        node = await NODES[node](state)
    return state
```

`app/schemas.py` — `AgentState` is the shared record passed through the graph:

```python
class AgentState(BaseModel):
    """Everything the agent knows during one question.

    Each node in graph.py reads this object, updates a few fields, and
    returns the name of the next node. Nothing is hidden in global variables.
    """

    question: str
    plan: Plan | None = None
    messages: list[Any] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    draft_answer: str | None = None
    verdict: Verdict | None = None
    revisions: int = 0
    trace: list[TraceStep] = Field(default_factory=list)
    final_answer: str | None = None
```

Each node updates part of the same state instead of hiding progress in unrelated global values. `run_graph` follows the explicit edges, and `MAX_GRAPH_STEPS` is a final safety limit for the whole workflow.

### Async Python

`app/llm.py` — `respond` waits for the remote model call without blocking the server's event loop:

```python
async def respond(instructions: str, input_items: list[Any], tools: list[dict]) -> Any:
    """One turn of the ReAct loop: the model either calls tools or answers."""
    return await get_client().responses.create(
        instructions=instructions,
        input=input_items,
        tools=tools,
        tool_choice="auto",
        **_common_params(),
    )
```

`app/graph.py` — `act_node` moves the ordinary blocking tool function to a worker thread:

```python
            result = await asyncio.to_thread(run_tool, call.name, call.arguments)
```

An `async def` function can pause while waiting for network or other work. `await` lets the server handle other requests during that pause; `asyncio.to_thread` does the same for synchronous work that could otherwise hold up the event loop.

### Safety

`.gitignore` — ignore rules keep local secrets and caches out of Git:

```gitignore
.env
.env.*
!.env.example

.venv/
__pycache__/
*.pyc
.pytest_cache/
```

`.codex/hooks/guard.py` — shell rules block reading `.env`, committing or pushing, and installing packages:

```python
SHELL_RULES = [
    (r"\.env(?!\.example)\b", "Blocked: .env holds secret keys. Reading it would copy them into the model's context. Use .env.example instead."),
    (r"\bgit\s+(commit|push)\b", "Blocked: the student commits and pushes themselves (see HANDBOOK.md section 5)."),
    (r"\b(pip|uv)\s+(install|add)\b", "Blocked: this workshop uses only the dependencies in pyproject.toml."),
]
```

`app/graph.py` — the three limits cap tool rounds, judge retries and total graph steps:

```python
MAX_TOOL_ROUNDS = 6   # ReAct loop limit inside the act node
MAX_REVISIONS = 1     # how many times the judge may send the agent back
MAX_GRAPH_STEPS = 8   # safety net for the whole graph
```

These safeguards reduce accidental secret exposure and runaway work. `.env.example` is safe to share because its key is only a placeholder; `.env` is where the real key belongs.

## Glossary

- **Agent** — a programme that uses a model and tools to complete a task.
- **API** — a defined way for two programs to send requests and responses.
- **Async** — Python code that can wait for one task while the server does other work.
- **CSV** — a plain-text table format with comma-separated values.
- **Feature engineering** — creating useful values from existing data columns.
- **Fallback** — a simpler backup used when the preferred service is unavailable.
- **Graph** — named steps connected by rules that decide what runs next.
- **LLM** — a large language model that reads and generates text.
- **Pydantic** — a Python library that checks data against declared shapes and types.
- **ReAct** — a loop where the model reasons, acts with a tool, and observes its result.
- **Schema** — a description of the fields and types that data must contain.
- **Structured output** — a model response returned in a required data shape, such as `Plan`.
- **Tool** — a normal Python function the model can ask the agent to run.
- **Trace** — a record of which graph steps ran and what they did.
- **Verdict** — the judge's structured review of whether an answer is supported by evidence.

## Three things to try next

1. Add a `count` question in the chat suggestions, then ask how many flights are listed for each route.
2. Change a prompt to request a different calculation, such as average delay grouped by route, and inspect the plan and tool trace.
3. Add one positive or negative word to the fallback word list in `app/predict.py`, then compare the result for a comment containing that word.
