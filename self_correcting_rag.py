"""
Self-Correcting RAG System
- LlamaIndex for orchestration
- HuggingFace embeddings
- ChromaDB as vector store
- Ragas-based hallucination guardrails with automated retries
"""

import os
import time
import logging
from typing import Optional

import chromadb
from chromadb.config import Settings

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    Settings as LlamaSettings,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai import OpenAI  # swap for any LlamaIndex-supported LLM

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
CHROMA_PERSIST_DIR = "./chroma_db"
CHROMA_COLLECTION = "rag_collection"
DOCS_DIR = "./documents"          # put your source documents here
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
MAX_RETRIES = 3
FAITHFULNESS_THRESHOLD = 0.7      # below this → retry
RELEVANCY_THRESHOLD = 0.7


# ---------------------------------------------------------------------------
# 1. Embedding model (HuggingFace)
# ---------------------------------------------------------------------------
def load_embed_model(model_name: str = EMBED_MODEL_NAME) -> HuggingFaceEmbedding:
    logger.info("Loading HuggingFace embedding model: %s", model_name)
    return HuggingFaceEmbedding(model_name=model_name)


# ---------------------------------------------------------------------------
# 2. ChromaDB vector store
# ---------------------------------------------------------------------------
def get_chroma_vector_store(
    persist_dir: str = CHROMA_PERSIST_DIR,
    collection_name: str = CHROMA_COLLECTION,
) -> ChromaVectorStore:
    client = chromadb.PersistentClient(
        path=persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(collection_name)
    logger.info("ChromaDB collection '%s' ready at %s", collection_name, persist_dir)
    return ChromaVectorStore(chroma_collection=collection)


# ---------------------------------------------------------------------------
# 3. Document ingestion → chunking → embedding → indexing
# ---------------------------------------------------------------------------
def build_index(
    docs_dir: str = DOCS_DIR,
    embed_model: Optional[HuggingFaceEmbedding] = None,
    vector_store: Optional[ChromaVectorStore] = None,
) -> VectorStoreIndex:
    embed_model = embed_model or load_embed_model()
    vector_store = vector_store or get_chroma_vector_store()

    LlamaSettings.embed_model = embed_model
    LlamaSettings.llm = OpenAI(model="gpt-4o-mini", temperature=0.1)

    logger.info("Loading documents from: %s", docs_dir)
    documents = SimpleDirectoryReader(docs_dir).load_data()
    logger.info("Loaded %d document(s).", len(documents))

    # Chunking
    splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    nodes = splitter.get_nodes_from_documents(documents)
    logger.info("Created %d chunks.", len(nodes))

    # Build / persist index
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex(nodes, storage_context=storage_context)
    logger.info("Index built and stored in ChromaDB.")
    return index


# ---------------------------------------------------------------------------
# 4. Ragas hallucination evaluation
# ---------------------------------------------------------------------------
def evaluate_with_ragas(
    question: str,
    answer: str,
    contexts: list[str],
) -> dict:
    """
    Returns a dict with 'faithfulness' and 'answer_relevancy' scores (0–1).
    """
    dataset = Dataset.from_dict(
        {
            "question": [question],
            "answer": [answer],
            "contexts": [contexts],
        }
    )
    result = evaluate(dataset, metrics=[faithfulness, answer_relevancy])
    scores = {
        "faithfulness": result["faithfulness"],
        "answer_relevancy": result["answer_relevancy"],
    }
    logger.info("Ragas scores → %s", scores)
    return scores


# ---------------------------------------------------------------------------
# 5. Self-correcting query engine
# ---------------------------------------------------------------------------
def self_correcting_query(
    index: VectorStoreIndex,
    question: str,
    max_retries: int = MAX_RETRIES,
    faithfulness_threshold: float = FAITHFULNESS_THRESHOLD,
    relevancy_threshold: float = RELEVANCY_THRESHOLD,
) -> dict:
    """
    Queries the RAG index and retries if Ragas scores fall below thresholds.
    Returns the best answer along with its scores.
    """
    query_engine = index.as_query_engine(similarity_top_k=5, streaming=False)
    best_result = None

    for attempt in range(1, max_retries + 1):
        logger.info("Query attempt %d/%d", attempt, max_retries)

        response = query_engine.query(question)
        answer = str(response)
        contexts = [node.get_content() for node in response.source_nodes]

        scores = evaluate_with_ragas(question, answer, contexts)

        result = {
            "question": question,
            "answer": answer,
            "contexts": contexts,
            "scores": scores,
            "attempt": attempt,
        }

        faithful = scores["faithfulness"] >= faithfulness_threshold
        relevant = scores["answer_relevancy"] >= relevancy_threshold

        if faithful and relevant:
            logger.info("✅ Answer passed guardrails on attempt %d.", attempt)
            return result

        logger.warning(
            "⚠️  Guardrail failed (faithfulness=%.2f, relevancy=%.2f). Retrying…",
            scores["faithfulness"],
            scores["answer_relevancy"],
        )

        # Keep the best-scoring attempt as fallback
        if best_result is None or (
            scores["faithfulness"] + scores["answer_relevancy"]
            > best_result["scores"]["faithfulness"] + best_result["scores"]["answer_relevancy"]
        ):
            best_result = result

        time.sleep(1)  # brief back-off before retry

    logger.error("❌ All %d attempts failed guardrails. Returning best result.", max_retries)
    return best_result


# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------
def main():
    # --- Build / load index ---
    embed_model = load_embed_model()
    vector_store = get_chroma_vector_store()
    index = build_index(embed_model=embed_model, vector_store=vector_store)

    # --- Interactive Q&A loop ---
    print("\n=== Self-Correcting RAG System ===")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("Your question: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        result = self_correcting_query(index, question)

        print("\n--- Answer ---")
        print(result["answer"])
        print(f"\n[Ragas] faithfulness={result['scores']['faithfulness']:.2f}  "
              f"answer_relevancy={result['scores']['answer_relevancy']:.2f}  "
              f"(attempt {result['attempt']})")
        print("-" * 60 + "\n")


if __name__ == "__main__":
    main()
