"""Step 2: Pure LangChain RAG Pipeline (LCEL).

Demonstrates the full Retrieval-Augmented Generation pipeline:
  1. Document Loader   (TextLoader)
  2. Text Splitter     (RecursiveCharacterTextSplitter)
  3. Embeddings        (HuggingFaceEmbeddings — free, local)
  4. Vector Store      (FAISS — in-memory/local, no server needed)
  5. Retrievers        (Top-K Similarity vs MMR)
  6. LCEL RAG Chain    (retrieve -> format -> prompt -> llm -> str)

Run:
    uv run python -m src.step2_rag
"""

from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.llm import get_llm

DATA_PATH = Path(__file__).parent.parent / "data" / "sample_policy.md"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def format_docs(docs: list[Document]) -> str:
    """Join retrieved chunks into a single context string with source labels."""
    return "\n\n---\n\n".join(
        f"[Chunk {i + 1} | source={doc.metadata.get('source', 'unknown')}]\n"
        f"{doc.page_content}"
        for i, doc in enumerate(docs)
    )


def build_vectorstore(data_path: Path = DATA_PATH) -> FAISS:
    """Load, chunk, embed, and index documents into a FAISS vector store."""
    # 1. Load
    loader = TextLoader(str(data_path), encoding="utf-8")
    raw_docs = loader.load()

    # 2. Split — preserves paragraphs/sentences before hard character cuts
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
    )
    chunks = splitter.split_documents(raw_docs)
    print(f"Loaded {len(raw_docs)} doc(s) -> split into {len(chunks)} chunks.\n")

    # 3. Embed — local MiniLM model (384-dim, zero API cost)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    # 4. Store in FAISS
    return FAISS.from_documents(chunks, embeddings)


def build_rag_chain(retriever):
    """Build a pure LCEL RAG chain that grounds answers in retrieved context."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful internal handbook assistant. "
                "Answer ONLY using the provided context. "
                "If the answer is not in the context, say: "
                "'I don't know based on the provided documents.'",
            ),
            (
                "human",
                "Context:\n{context}\n\nQuestion: {question}",
            ),
        ]
    )

    llm = get_llm(temperature=0.0)

    return (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )


def main() -> None:
    vectorstore = build_vectorstore()

    query = "What is the expense reimbursement limit and deadline?"

    # 5a. Top-K Similarity Retriever (pure relevance)
    sim_retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 2},
    )
    print("=== Top-K Similarity Retrieval (k=2) ===")
    for i, doc in enumerate(sim_retriever.invoke(query), start=1):
        print(f"  [{i}] {doc.page_content[:120]!r}...")
    print()

    # 5b. MMR Retriever (balances relevance + diversity to reduce redundancy)
    mmr_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 2, "fetch_k": 5, "lambda_mult": 0.5},
    )
    print("=== MMR Retrieval (k=2, fetch_k=5, lambda_mult=0.5) ===")
    for i, doc in enumerate(mmr_retriever.invoke(query), start=1):
        print(f"  [{i}] {doc.page_content[:120]!r}...")
    print()

    # 6. Run the LCEL RAG Chain
    rag_chain = build_rag_chain(mmr_retriever)

    print("=== RAG Chain: In-Scope Question ===")
    print(f"Q: {query}")
    print(f"A: {rag_chain.invoke(query)}\n")

    out_of_scope = "What is our company's dental insurance deductible?"
    print("=== RAG Chain: Out-of-Scope Question (Grounding Check) ===")
    print(f"Q: {out_of_scope}")
    print(f"A: {rag_chain.invoke(out_of_scope)}\n")


if __name__ == "__main__":
    main()
