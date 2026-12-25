"""Shared LLM factory for all steps in langchain-rag-copilot."""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Load environment variables from .env once at import time
load_dotenv()

DEFAULT_MODEL = "llama-3.3-70b-versatile"


def get_llm(
    model: str | None = None,
    temperature: float = 0.0,
) -> ChatGroq:
    """Return a configured ChatGroq instance.

    Args:
        model: Optional model override. Defaults to GROQ_MODEL env var
               or 'llama-3.3-70b-versatile'.
        temperature: Sampling temperature. Defaults to 0.0 for
                     deterministic, interview-friendly outputs.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing. Copy .env.example to .env and set your key."
        )

    return ChatGroq(
        model=model or os.getenv("GROQ_MODEL", DEFAULT_MODEL),
        temperature=temperature,
        api_key=api_key,
    )
