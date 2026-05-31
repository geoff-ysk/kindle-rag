from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # LLM
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"

    # Paths
    chroma_dir: str = "./chroma_db"
    bm25_index_path: str = "./bm25_index.pkl"
    data_dir: str = "./data"

    # Models (local)
    embedding_model: str = "BAAI/bge-large-zh-v1.5"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    # Retrieval
    coarse_top_k: int = 30
    final_top_k: int = 10

    # Memory
    memory_strategy: str = "sliding_window"   # "sliding_window" | "summarization"
    max_context_tokens: int = 3000

    class Config:
        env_file = ".env"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
