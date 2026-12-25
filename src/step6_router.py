"""Step 6: On-Demand Router with RunnableBranch (RAG vs Tool vs Direct Chat).

This is the core architecture of the project:
  - Only invokes RAG when the question actually needs company documents.
  - Only invokes Tools when the question needs calculations, PTO lookups, or dates.
  - Otherwise responds directly like a normal chatbot (fastest, cheapest).

Pipeline:
  {"question": ...}
     -> classify into RouteDecision(route="rag" | "tool" | "chat")
     -> RunnableBranch dispatches to the matching runnable

Run:
    uv run python -m src.step6_router
"""

from typing import Literal

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda
from pydantic import BaseModel, Field

from src.llm import get_llm
from src.step2_rag import build_rag_chain, build_vectorstore
from src.step4_tools_agents import run_tool_calling_agent


class RouteDecision(BaseModel):
    """Structured classification deciding which path handles the user query."""

    route: Literal["rag", "tool", "chat"] = Field(
        description=(
            "'rag' for internal company policies/handbook (remote work, expenses, "
            "on-call, PTO rules, deployments). "
            "'tool' for calculations, arithmetic, specific employee PTO balance lookups "
            "(e.g. EMP-101), or days until year end. "
            "'chat' for general knowledge, greetings, or coding questions."
        )
    )


def build_router_chain():
    """Build the full on-demand router using LCEL + RunnableBranch."""
    llm = get_llm(temperature=0.0)

    # 1. Classifier (reuses Step 3 structured output!)
    classifier_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Classify the user question into exactly one route: "
                "'rag', 'tool', or 'chat'.",
            ),
            ("human", "{question}"),
        ]
    )
    classifier = classifier_prompt | llm.with_structured_output(RouteDecision)

    # 2. Prepare the 3 destination branches
    vectorstore = build_vectorstore()
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 2, "fetch_k": 5, "lambda_mult": 0.5},
    )
    rag_chain = build_rag_chain(retriever)

    direct_chat_chain = (
        ChatPromptTemplate.from_messages(
            [
                ("system", "You are a concise, friendly AI assistant."),
                ("human", "{question}"),
            ]
        )
        | llm
        | StrOutputParser()
    )

    # 3. RunnableBranch routes based on the classified `route`
    branch = RunnableBranch(
        (
            lambda x: x["decision"].route == "rag",
            RunnableLambda(lambda x: f"[ROUTE: RAG] {rag_chain.invoke(x['question'])}"),
        ),
        (
            lambda x: x["decision"].route == "tool",
            RunnableLambda(
                lambda x: f"[ROUTE: TOOL] {run_tool_calling_agent(x['question'])}"
            ),
        ),
        # Default fallback branch -> direct chat
        RunnableLambda(
            lambda x: f"[ROUTE: CHAT] {direct_chat_chain.invoke({'question': x['question']})}"
        ),
    )

    # 4. Full pipeline: enrich input with `decision`, then branch
    return (
        {
            "decision": classifier,
            "question": lambda x: x["question"],
        }
        | branch
    )


def main() -> None:
    router = build_router_chain()

    test_queries = [
        "What is our Friday afternoon deployment policy?",
        "What is the PTO balance for EMP-102 and what is 5 * 400?",
        "Explain recursion in one sentence.",
    ]

    for q in test_queries:
        print(f"Q: {q}")
        print(f"A: {router.invoke({'question': q})}\n")


if __name__ == "__main__":
    main()
