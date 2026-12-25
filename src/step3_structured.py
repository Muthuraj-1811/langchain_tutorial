"""Step 3: Structured Output with Pydantic (.with_structured_output).

Demonstrates how to force the LLM to return a validated Pydantic object
instead of free-form text:
  - answer: str
  - sources: list[str]
  - confidence: Literal["high", "medium", "low"]

This is critical for production apps that feed LLM output into APIs, UIs,
databases, or downstream code.

Run:
    uv run python -m src.step3_structured
"""

from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from pydantic import BaseModel, Field

from src.llm import get_llm
from src.step2_rag import build_vectorstore, format_docs


class RagAnswer(BaseModel):
    """Structured response contract for our RAG copilot."""

    answer: str = Field(
        description="Direct answer grounded ONLY in the provided context. "
        "If not found, say you don't know based on the provided documents."
    )
    sources: list[str] = Field(
        description="List of chunk identifiers or section headings used to answer. "
        "Empty list if the answer was not in the context."
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="Confidence based strictly on how clearly the context supports the answer."
    )


def build_structured_rag_chain(retriever):
    """Build an LCEL RAG chain that returns a validated RagAnswer object."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful internal handbook assistant. "
                "Answer ONLY using the provided context. "
                "Set confidence to 'low' and sources to [] if the context "
                "does not clearly answer the question.",
            ),
            (
                "human",
                "Context:\n{context}\n\nQuestion: {question}",
            ),
        ]
    )

    llm = get_llm(temperature=0.0)
    # .with_structured_output() binds the Pydantic schema (via tool-calling / JSON mode)
    # and automatically parses & validates the response into a RagAnswer instance.
    structured_llm = llm.with_structured_output(RagAnswer)

    return (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | structured_llm
    )


def main() -> None:
    vectorstore = build_vectorstore()
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 2, "fetch_k": 5, "lambda_mult": 0.5},
    )
    chain = build_structured_rag_chain(retriever)

    questions = [
        "How much is the weekly on-call stipend and how fast must SEV-1 be acknowledged?",
        "What is the company's parental leave policy?",
    ]

    for q in questions:
        result: RagAnswer = chain.invoke(q)
        print(f"Q: {q}")
        print(f"  type       : {type(result).__name__}")
        print(f"  answer     : {result.answer}")
        print(f"  sources    : {result.sources}")
        print(f"  confidence : {result.confidence}")
        print(f"  as JSON    : {result.model_dump_json()}\n")


if __name__ == "__main__":
    main()
