from functools import lru_cache
from typing import Literal
from uuid import UUID

from pydantic_settings import BaseSettings, SettingsConfigDict

from .tenancy import DEFAULT_TENANT_ID, DEFAULT_TENANT_NAME, DEFAULT_TENANT_SLUG


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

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
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = ""
    llm_max_tokens: int = 1024
    embedding_base_url: str = "http://localhost:8080"
    embedding_api_key: str = ""
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()

