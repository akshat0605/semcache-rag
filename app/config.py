from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str = "postgresql+asyncpg://admin:password@localhost:5432/ragdb"
    redis_url: str = "redis://localhost:6379/0"

    # "local" = BGE + Cross-Encoder (Ubuntu/Docker) | "gemini" = lightweight cloud mode (Render 512MB)
    embedding_provider: str = "local"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 384

    cache_similarity_threshold: float = 0.82
    cache_ttl_seconds: int = 3600
    rate_limit_requests: int = 20
    rate_limit_window_seconds: int = 60

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()