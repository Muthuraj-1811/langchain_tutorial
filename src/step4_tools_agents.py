"""Step 4: Custom Tools, Tool-Calling Agent & ReAct Agent (Pure LangChain).

Demonstrates side-by-side — with ZERO LangGraph and ZERO hidden magic:
  1. Custom @tool functions with typed args & docstrings
  2. Tool-Calling Agent loop (native llm.bind_tools() + ToolMessage)
  3. ReAct Agent loop (Thought -> Action -> Action Input -> Observation)

Both loops are capped at `max_steps` (a key harness safety guardrail!).

Run:
    uv run python -m src.step4_tools_agents
"""

import ast
import operator
import re
from datetime import date

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool

from src.llm import get_llm

# ---------------------------------------------------------------------------
# 1. Custom @tool functions
#    Docstrings and type hints become the JSON schema the LLM reads!
# ---------------------------------------------------------------------------

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    """Safely evaluate basic arithmetic AST nodes (no arbitrary code exec!)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"Unsupported expression: {ast.dump(node)}")


@tool
def calculate(expression: str) -> str:
    """Evaluate a basic arithmetic expression such as '500 * 4 + 200'."""
    try:
        tree = ast.parse(expression, mode="eval")
        result = _safe_eval(tree.body)
        return str(int(result) if result.is_integer() else round(result, 4))
    except Exception as exc:
        return f"Calculation error: {exc}"


@tool
def get_pto_balance(employee_id: str) -> str:
    """Look up remaining PTO days for an employee by ID (e.g. 'EMP-101')."""
    fake_db = {
        "EMP-101": 12,
        "EMP-102": 5,
        "EMP-103": 18,
    }
    days = fake_db.get(employee_id.upper())
    if days is None:
        return f"No employee found with ID '{employee_id}'."
    return f"{employee_id.upper()} has {days} PTO days remaining."


@tool
def days_until_year_end() -> str:
    """Return how many calendar days remain until December 31 of the current year."""
    today = date.today()
    year_end = date(today.year, 12, 31)
    return f"{(year_end - today).days} days remaining until {year_end.isoformat()}."


TOOLS = [calculate, get_pto_balance, days_until_year_end]
TOOL_MAP = {t.name: t for t in TOOLS}


# ---------------------------------------------------------------------------
# 2. Tool-Calling Agent (modern, native structured tool calls)
# ---------------------------------------------------------------------------

def run_tool_calling_agent(question: str, max_steps: int = 5) -> str:
    """Run a pure-LangChain Tool-Calling loop using llm.bind_tools()."""
    llm_with_tools = get_llm(temperature=0.0).bind_tools(TOOLS)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful copilot. Use the available tools whenever "
                "you need calculations, employee PTO lookups, or dates."
            )
        ),
        HumanMessage(content=question),
    ]

    for step in range(1, max_steps + 1):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        # No tool calls -> LLM is done and produced the final answer
        if not response.tool_calls:
            return response.content

        for tc in response.tool_calls:
            name, args, call_id = tc["name"], tc["args"], tc["id"]
            print(f"  [Tool-Calling step {step}] {name}({args})")
            tool_fn = TOOL_MAP.get(name)
            observation = tool_fn.invoke(args) if tool_fn else f"Unknown tool: {name}"
            print(f"  [Observation] {observation}")
            messages.append(ToolMessage(content=str(observation), tool_call_id=call_id))

    return "Stopped: reached max_steps without a final answer."


# ---------------------------------------------------------------------------
# 3. ReAct Agent (classic text-based Thought -> Action -> Observation)
# ---------------------------------------------------------------------------

REACT_SYSTEM = """You are a reasoning agent that solves problems step by step.
You have access to these tools:
{tool_descriptions}

Always follow this exact format:
Thought: brief reasoning about what to do next
Action: one of [{tool_names}]
Action Input: the single string argument (or empty if the tool takes no args)

After you receive an Observation, continue reasoning.
When you know the answer, stop and write:
Thought: I now have the final answer.
Final Answer: <your concise answer>
"""


def run_react_agent(question: str, max_steps: int = 5) -> str:
    """Run a pure-LangChain ReAct loop (Thought -> Action -> Observation)."""
    tool_descriptions = "\n".join(f"- {t.name}: {t.description}" for t in TOOLS)
    tool_names = ", ".join(TOOL_MAP.keys())

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", REACT_SYSTEM),
            ("human", "Question: {question}\n\n{scratchpad}"),
        ]
    )
    chain = prompt | get_llm(temperature=0.0) | StrOutputParser()

    scratchpad = ""
    for step in range(1, max_steps + 1):
        output = chain.invoke(
            {
                "tool_descriptions": tool_descriptions,
                "tool_names": tool_names,
                "question": question,
                "scratchpad": scratchpad,
            }
        )
        print(f"  [ReAct step {step}]\n{output}\n")

        if "Final Answer:" in output:
            return output.split("Final Answer:", 1)[1].strip()

        action_match = re.search(r"Action:\s*(\w+)", output)
        input_match = re.search(r"Action Input:\s*(.*)", output)
        if not action_match:
            return output.strip()

        action = action_match.group(1).strip()
        raw_input = input_match.group(1).strip().strip("'\"") if input_match else ""
        tool_fn = TOOL_MAP.get(action)

        if tool_fn is None:
            observation = f"Unknown tool: {action}"
        elif action == "days_until_year_end":
            observation = tool_fn.invoke({})
        elif action == "calculate":
            observation = tool_fn.invoke({"expression": raw_input})
        elif action == "get_pto_balance":
            observation = tool_fn.invoke({"employee_id": raw_input})
        else:
            observation = tool_fn.invoke(raw_input)

        scratchpad += f"{output}\nObservation: {observation}\n"

    return "Stopped: reached max_steps without a final answer."


def main() -> None:
    question = (
        "Check PTO balance for EMP-101, and if each PTO day is worth $400, "
        "calculate the total dollar value of their remaining PTO."
    )

    print("=== 1. Tool-Calling Agent (native bind_tools) ===")
    answer_tc = run_tool_calling_agent(question)
    print(f"Final Answer: {answer_tc}\n")

    print("=== 2. ReAct Agent (Thought -> Action -> Observation) ===")
    answer_react = run_react_agent(question)
    print(f"Final Answer: {answer_react}\n")


if __name__ == "__main__":
    main()
