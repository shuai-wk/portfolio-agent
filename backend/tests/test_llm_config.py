from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import Settings
from app.llm import LLMConfigurationError, build_llm


@pytest.mark.parametrize("for_memory", [False, True])
@pytest.mark.parametrize("missing", ["llm_model", "llm_api_key", "llm_base_url"])
def test_missing_configuration_never_generates_a_template(
    for_memory: bool,
    missing: str,
) -> None:
    values = {"llm_api_key": "test-only", "llm_model": "test", "llm_base_url": "http://test"}
    values[missing] = " "
    with pytest.raises(LLMConfigurationError):
        build_llm(Settings(_env_file=None, **values), for_memory=for_memory)


def test_blank_embedding_config_keeps_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = tmp_path / ".env"
    env.write_text("LLM_API_KEY=local-test-value\nEMBEDDING_BASE_URL=\n", encoding="utf-8")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("EMBEDDING_BASE_URL", raising=False)
    settings = Settings(_env_file=env)
    assert settings.embedding_base_url == "http://localhost:8080"
    assert settings.llm_api_key == "local-test-value"
    assert "local-test-value" not in repr(settings)


def test_missing_key_reports_service_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None, llm_api_key="", llm_model="test")
    monkeypatch.setattr(main, "_agent", None)
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    with TestClient(main.app) as client:
        response = client.post("/api/ask", json={"question": "项目介绍"})
    assert response.status_code == 503
    assert response.json() == {"detail": "聊天模型尚未配置"}
