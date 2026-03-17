import os
from pathlib import Path


PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
RUNTIME_ROOT = Path(os.getenv("RUNTIME_ROOT", PROJECT_ROOT / "runtime"))
MODEL_ROOT = Path(os.getenv("MODEL_ROOT", PROJECT_ROOT / "models"))
RERANKER_ROOT = Path(os.getenv("RERANKER_ROOT", PROJECT_ROOT / "RAG-Retrieval"))


def _as_str(path: Path) -> str:
    return str(path)


# Data paths
pdf_path = _as_str(PROJECT_ROOT / "data" / "Tesla_Manual.pdf")
test_doc_path = _as_str(PROJECT_ROOT / "data" / "test_docs.txt")
stopwords_path = _as_str(PROJECT_ROOT / "data" / "stopwords.txt")
image_save_dir = _as_str(RUNTIME_ROOT / "data" / "saved_images")
raw_docs_path = _as_str(RUNTIME_ROOT / "data" / "processed_docs" / "raw_docs.pkl")
clean_docs_path = _as_str(RUNTIME_ROOT / "data" / "processed_docs" / "clean_docs.pkl")
split_docs_path = _as_str(RUNTIME_ROOT / "data" / "processed_docs" / "split_docs.pkl")

# Index paths
bm25_pickle_path = _as_str(RUNTIME_ROOT / "data" / "saved_index" / "bm25retriever.pkl")
tfidf_pickle_path = _as_str(RUNTIME_ROOT / "data" / "saved_index" / "tfidfretriever.pkl")
milvus_db_path = _as_str(RUNTIME_ROOT / "data" / "saved_index" / "milvus.db")
faiss_db_path = _as_str(RUNTIME_ROOT / "data" / "saved_index" / "faiss.db")
faiss_qwen_db_path = _as_str(RUNTIME_ROOT / "data" / "saved_index" / "faiss_qwen.db")

# Model paths
m3e_small_model_path = _as_str(MODEL_ROOT / "AI-ModelScope" / "m3e-small")
bge_m3_model_path = _as_str(MODEL_ROOT / "BAAI" / "bge-m3")
bce_model_path = _as_str(MODEL_ROOT / "maidalun" / "bce-embedding-base_v1")
qwen3_embedding_model_path = _as_str(MODEL_ROOT / "Qwen3-Embedding-0.6B")
qwen3_reranker_model_path = _as_str(MODEL_ROOT / "Qwen3-Reranker-0.6B")
qwen3_4b_reranker_model_path = _as_str(MODEL_ROOT / "Qwen3-Reranker-4B")
bge_reranker_model_path = _as_str(MODEL_ROOT / "BAAI" / "bge-reranker-v2-m3")
bge_reranker_tuned_model_path = _as_str(
    Path(
        os.getenv(
            "BGE_RERANKER_TUNED_PATH",
            RERANKER_ROOT
            / "rag_retrieval"
            / "train"
            / "reranker"
            / "output"
            / "bert"
            / "runs"
            / "checkpoints"
            / "checkpoint_0",
        )
    )
)
bge_reranker_minicpm_path = _as_str(MODEL_ROOT / "bge-reranker-v2-minicpm-layerwise")
text2vec_model_path = _as_str(MODEL_ROOT / "text2vec-base-chinese")
qwen3_8b_tune_model_name = os.getenv(
    "LOCAL_LLM_MODEL_NAME", "LLaMA-Factory-main/output/qwen3_lora_sft_int4"
)
