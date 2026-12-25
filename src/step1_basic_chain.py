"""Step 1: Basic LCEL Chain — prompt | llm | StrOutputParser.

Demonstrates the three core Runnable execution methods:
  1. .invoke()  — single synchronous request/response
  2. .stream()  — token-by-token streaming (reduces perceived latency)
  3. .batch()   — parallel/batched execution over multiple inputs

Run:
    uv run python -m src.step1_basic_chain
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.llm import get_llm


def build_chain():
    """Build a minimal LCEL (LangChain Expression Language) chain."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a concise, accurate technical interviewer assistant. "
                "Answer in 2-3 clear sentences.",
            ),
            ("human", "{question}"),
        ]
    )

    llm = get_llm(temperature=0.0)
    parser = StrOutputParser()

    # The pipe operator `|` composes Runnables into a single RunnableSequence:
    # dict -> ChatPromptValue -> AIMessage -> str
    return prompt | llm | parser


def main() -> None:
    chain = build_chain()

    # 1. .invoke() — single input, waits for full response
    print("=== 1. .invoke() ===")
    answer = chain.invoke({"question": "What is LCEL in LangChain?"})
    print(answer)
    print()

    # 2. .stream() — yields chunks as the LLM generates tokens
    print("=== 2. .stream() ===")
    for chunk in chain.stream(
        {"question": "Why is streaming important for LLM UX?"}
    ):
        print(chunk, end="", flush=True)
    print("\n")

    # 3. .batch() — runs multiple inputs concurrently via thread pool
    print("=== 3. .batch() ===")
    questions = [
        {"question": "What is the difference between a prompt and a chat model?"},
        {"question": "What does StrOutputParser do?"},
    ]
    answers = chain.batch(questions)
    for q, a in zip(questions, answers, strict=True):
        print(f"Q: {q['question']}")
        print(f"A: {a}\n")


if __name__ == "__main__":
    main()
