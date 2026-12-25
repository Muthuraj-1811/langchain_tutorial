# LangChain RAG Copilot

![LangChain RAG Copilot](assets/banner.jpg)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.7.1-1C3C3C?logo=langchain&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Groq%20Llama%203.3%2070B-F55036)
![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9)

An interview-ready **pure LangChain** project (no LangGraph) that builds an **On-Demand RAG & Tool-Calling Copilot** step by step. Each concept lives in its own standalone runnable script so you can learn, run, and explain every layer clearly.

---

## Architecture: On-Demand Router

Instead of blindly running RAG on every message, the copilot classifies each query and dispatches it to the right branch using `RunnableBranch`:

```mermaid
flowchart LR
    U[User Question] --> S[Safety Guardrail]
    S --> C["Router Classifier<br/>(Pydantic RouteDecision)"]
    C --> B{RunnableBranch}
    B -->|rag| R["RAG Chain<br/>FAISS + MMR + Grounded Prompt"]
    B -->|tool| T["Tool-Calling Agent<br/>calculate / PTO / dates"]
    B -->|chat| D["Direct Chat<br/>Fast & Low Cost"]
    R --> O[Sanitized Response]
    T --> O
    D --> O
    O -.-> E["Eval Judge<br/>(grounded / relevant)"]
```

---

## Step-by-Step Learning Path

| Step | Script | Concepts Covered |
| --- | --- | --- |
| **1** | [`src/step1_basic_chain.py`](src/step1_basic_chain.py) | LCEL (`prompt \| llm \| StrOutputParser`), `.invoke()`, `.stream()`, `.batch()`, shared [`src/llm.py`](src/llm.py) |
| **2** | [`src/step2_rag.py`](src/step2_rag.py) | `TextLoader`, `RecursiveCharacterTextSplitter`, local `HuggingFaceEmbeddings` (`all-MiniLM-L6-v2`), `FAISS`, Top-K vs MMR |
| **3** | [`src/step3_structured.py`](src/step3_structured.py) | Pydantic `.with_structured_output()` (`answer`, `sources`, `confidence`) |
| **4** | [`src/step4_tools_agents.py`](src/step4_tools_agents.py) | Custom `@tool` functions, **Tool-Calling Agent** (`bind_tools`) & **ReAct Agent** (`Thought → Action → Observation`) side-by-side |
| **5** | [`src/step5_memory.py`](src/step5_memory.py) | Multi-turn chat with `MessagesPlaceholder` + `RunnableWithMessageHistory` & session isolation |
| **6** | [`src/step6_router.py`](src/step6_router.py) | On-demand routing with `RunnableBranch` (`rag` vs `tool` vs `chat`) |
| **7** | [`src/step7_reliability_eval.py`](src/step7_reliability_eval.py) | `.with_retry()`, `.with_fallbacks()`, input/output guardrails, structured LLM-as-a-judge eval |

---

## Quick Start

### 1. Clone & install dependencies
```powershell
git clone https://github.com/<your-username>/langchain-rag-copilot.git
cd langchain-rag-copilot
uv sync
```

### 2. Configure `.env`
Copy `.env.example` to `.env` and add your free [Groq API key](https://console.groq.com/keys):
```powershell
Copy-Item .env.example .env
```
```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
```

### 3. Run any step
```powershell
uv run python -m src.step1_basic_chain
uv run python -m src.step2_rag
uv run python -m src.step3_structured
uv run python -m src.step4_tools_agents
uv run python -m src.step5_memory
uv run python -m src.step6_router
uv run python -m src.step7_reliability_eval
```

*(Note: the first run of Step 2+ downloads the lightweight local embedding model `all-MiniLM-L6-v2` once and caches it locally.)*

---

## Project Structure

```text
langchain-rag-copilot/
├── assets/
│   └── banner.jpg               # README banner
├── data/
│   └── sample_policy.md         # Sample company handbook knowledge base
├── src/
│   ├── __init__.py
│   ├── llm.py                   # Shared ChatGroq factory
│   ├── step1_basic_chain.py
│   ├── step2_rag.py
│   ├── step3_structured.py
│   ├── step4_tools_agents.py
│   ├── step5_memory.py
│   ├── step6_router.py
│   └── step7_reliability_eval.py
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

---

## Key Interview Concepts Highlighted

- **LCEL & Runnables:** Uniform `invoke` / `stream` / `batch` API, composable with `|` and conditional branching via `RunnableBranch`.
- **Context Engineering:** Chunk size & overlap, MMR diversity to avoid redundant context, labeled source metadata, and concise `@tool` docstrings.
- **Harness Engineering:** Deterministic defaults (`temperature=0.0`), AST-safe math tool (no `eval()`), `max_steps` loop caps, `.with_retry()` + `.with_fallbacks()`, input/output safety guardrails, and structured LLM-as-a-judge evaluation.
- **Optional Observability:** Ready for LangSmith by uncommenting `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, and `LANGCHAIN_PROJECT` in `.env` (no code changes needed).
