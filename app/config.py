"""Central configuration, read from environment variables and an optional .env file.

Required: JWT_SECRET (at least 32 characters). Generate one with:
    python -c "import secrets; print(secrets.token_urlsafe(48))"
Secrets are never given defaults and are never logged.
"""
from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- auth
    jwt_secret: SecretStr = Field(min_length=32)
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60
    jwt_issuer: str = "enterprise-rag"

    # --- retrieval
    qdrant_collection: str = "enterprise_docs"
    qdrant_url: str | None = None       # set for a Qdrant server (e.g. in Docker Compose); empty = embedded local mode
    qdrant_path: str = "qdrant_storage"
    embedder: str = "bge"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    candidates: int = 25                # chunks fetched from the vector DB before re-ranking
    top_k: int = 5                      # chunks kept after re-ranking

    # --- LLM
    gemini_api_key: SecretStr | None = None
    llm_model: str = "gemini-3.5-flash"
    rewrite_model: str | None = None    # cheaper/faster model for query rewriting; defaults to llm_model
    rewrite_enabled: bool = True

    # --- answer guardrails
    # Chunks whose re-rank score is below this are not shown to the LLM; if none pass, the service abstains
    # without calling the LLM. 0.0 disables the check. Calibrate with: python -m scripts.calibrate_threshold
    min_rerank_score: float = 0.0


@lru_cache
def get_settings() -> Settings:
    return Settings()  # raises a clear validation error if JWT_SECRET is missing or too short
