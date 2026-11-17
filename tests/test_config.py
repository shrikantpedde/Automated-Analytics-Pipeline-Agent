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
