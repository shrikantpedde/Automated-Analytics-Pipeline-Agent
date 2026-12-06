from pathlib import Path
import pytest
from agent.config import Settings, load_settings
from pydantic import ValidationError

def test_config_validation(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "disabled")
    monkeypatch.setenv("LLM_MAX_RETRIES", "2")
    assert load_settings().llm_max_retries == 2
    monkeypatch.setenv("LLM_PROVIDER", "unknown")
    with pytest.raises(ValidationError):
        load_settings()


def test_legacy_model_names_are_normalized_to_current_models():
    gemini = Settings(llm_provider="gemini", llm_model="gemini-3.0-flash", gemini_api_key="configured")
    groq = Settings(groq_model="llama-3.3-70b-versatile")

    assert gemini.llm_model == "gemini-3.8-flash"
    assert groq.groq_model == "openai/gpt-oss-20b"


def test_settings_ignore_implicit_dotenv_but_support_an_explicit_file(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GROQ_API_KEY=isolated-test-key\nGROQ_MODEL=isolated-test-model\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    isolated = Settings()
    explicit = load_settings(env_file)

    assert isolated.groq_api_key == ""
    assert isolated.groq_model == "openai/gpt-oss-20b"
    assert explicit.groq_api_key == "isolated-test-key"
    assert explicit.groq_model == "isolated-test-model"
