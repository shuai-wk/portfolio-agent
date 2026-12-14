from functools import lru_cache
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from .tenancy import DEFAULT_TENANT_ID, DEFAULT_TENANT_NAME, DEFAULT_TENANT_SLUG

BACKEND_DIR = Path(__file__).resolve().parents[1]
ENV_FILES: tuple[Path, ...] = (BACKEND_DIR / ".env",)
if BACKEND_DIR.name == "backend":
    ENV_FILES = (BACKEND_DIR.parent / ".env", *ENV_FILES)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILES,
        env_file_encoding="utf-8-sig",
        extra="ignore",
        hide_input_in_errors=True,
        env_ignore_empty=True,
    )

    database_url: str = "postgresql://postgres:postgres@localhost:5432/portfolio"
    default_tenant_id: UUID = DEFAULT_TENANT_ID
    default_tenant_slug: str = DEFAULT_TENANT_SLUG
    default_tenant_name: str = DEFAULT_TENANT_NAME
    visitor_retention_days: int = 365
    conversation_retention_days: int = 90
    memory_retention_days: int = 365
    embedding_provider: Literal["bge", "openai", "lexical"] = "bge"
    embedding_dim: int = 512
    embedding_query_prefix: str = "为这个句子生成表示以用于检索相关文章："
    embedding_timeout_seconds: float = 30.0
    visitor_cookie_name: str = "portfolio_visitor"
    cookie_secure: bool = False
    admin_password: str = Field(default="", repr=False)
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = Field(default="", repr=False)
    llm_model: str = ""
    llm_max_tokens: int = 1024
    llm_context_window: int = 32768
    llm_timeout_seconds: float = Field(default=30, gt=0, le=120)
    llm_retries: int = Field(default=1, ge=0, le=3)
    llm_fallback_model: str = ""
    redis_url: str = Field(default="", repr=False)
    embedding_cache_seconds: int = Field(default=600, ge=0)
    background_jobs: bool = True
    embedding_base_url: str = "http://localhost:8080"
    embedding_api_key: str = ""
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
