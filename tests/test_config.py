from pathlib import Path
import pytest
from agent.config import load_settings
from pydantic import ValidationError

def test_config_validation(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "disabled")
    monkeypatch.setenv("LLM_MAX_RETRIES", "2")
    assert load_settings().llm_max_retries == 2
    monkeypatch.setenv("LLM_PROVIDER", "unknown")
    with pytest.raises(ValidationError):
        load_settings()
