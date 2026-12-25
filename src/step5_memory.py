"""Step 5: Multi-Turn Memory with MessagesPlaceholder & RunnableWithMessageHistory.

Demonstrates pure-LangChain conversation memory:
  1. MessagesPlaceholder injects prior turns into the prompt
  2. InMemoryChatMessageHistory stores messages per session_id
  3. RunnableWithMessageHistory automatically loads & saves turns
  4. Separate session_ids remain completely isolated

Run:
    uv run python -m src.step5_memory
"""

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory

from src.llm import get_llm

# Simple in-memory session store: {session_id: InMemoryChatMessageHistory}
# In production, swap this for Redis, Postgres, or DynamoDB.
_SESSION_STORE: dict[str, InMemoryChatMessageHistory] = {}


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    """Return existing history for session_id, or create a new one."""
    if session_id not in _SESSION_STORE:
        _SESSION_STORE[session_id] = InMemoryChatMessageHistory()
    return _SESSION_STORE[session_id]


def build_chat_chain_with_memory() -> RunnableWithMessageHistory:
    """Wrap a basic LCEL chain with per-session message history."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a concise, helpful engineering copilot. "
                "Remember facts the user shares during this session.",
            ),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
        ]
    )

    base_chain = prompt | get_llm(temperature=0.0) | StrOutputParser()

    return RunnableWithMessageHistory(
        base_chain,
        get_session_history,
        input_messages_key="input",
        history_messages_key="history",
    )


def main() -> None:
    chat = build_chat_chain_with_memory()

    alice_cfg = {"configurable": {"session_id": "user-alice"}}
    bob_cfg = {"configurable": {"session_id": "user-bob"}}

    print("=== Session: user-alice (Turn 1) ===")
    r1 = chat.invoke(
        {"input": "Hi, my name is Alice and I am a backend engineer."},
        config=alice_cfg,
    )
    print(f"AI: {r1}\n")

    print("=== Session: user-alice (Turn 2 — recalls Turn 1) ===")
    r2 = chat.invoke(
        {"input": "What is my name and role?"},
        config=alice_cfg,
    )
    print(f"AI: {r2}\n")

    print("=== Session: user-bob (Isolated — does NOT know Alice) ===")
    r3 = chat.invoke(
        {"input": "Do you know my name?"},
        config=bob_cfg,
    )
    print(f"AI: {r3}\n")

    print(f"Alice stored messages: {len(get_session_history('user-alice').messages)}")
    print(f"Bob stored messages  : {len(get_session_history('user-bob').messages)}")


if __name__ == "__main__":
    main()
