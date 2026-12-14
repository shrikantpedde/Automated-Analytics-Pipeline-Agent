"""Make the source package importable for both `pytest` and `python -m pytest`."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


_LLM_ENV_PREFIXES = (
    "LLM_",
    "OPENAI_",
    "ANTHROPIC_",
    "GEMINI_",
    "GOOGLE_",
    "GROQ_",
    "OPENROUTER_",
    "NVIDIA_",
    "CLOUDFLARE_",
    "OLLAMA_",
    "FREELLMAPI_",
    "ASK_AI_",
)


def _clear_provider_environment() -> None:
    for name in tuple(os.environ):
        if name.upper().startswith(_LLM_ENV_PREFIXES):
            os.environ.pop(name, None)
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    os.environ["DATAPILOT_DISABLE_DOTENV"] = "1"
    os.environ["FREELLMAPI_ENABLED"] = "0"
    # Legacy unit/integration API tests call TestClient(api.app) without auth headers;
    # production defaults ALLOW_LOCAL_NO_AUTH to "false" and auth tests override it to "false".
    os.environ.setdefault("ALLOW_LOCAL_NO_AUTH", "true")


def pytest_configure(config) -> None:
    """Keep developer credentials and provider overrides out of pytest workers."""
    # agent.api uses python-dotenv directly, while Settings uses Pydantic's
    # env_file source. Disable both paths in pytest only; production keeps its
    # normal .env behavior and tests can still pass an explicit env file.
    _clear_provider_environment()
    from agent.config import Settings

    Settings.model_config["env_file"] = None


@pytest.fixture(autouse=True)
def _reset_provider_state_between_tests():
    """Avoid carrying provider cooldown and discovery state across tests."""
    def clear_provider_state() -> None:
        router = sys.modules.get("agent.llm_router")
        if router is not None:
            router.clear_provider_cooldowns()
            router.clear_nvidia_model_cache()

    _clear_provider_environment()
    clear_provider_state()
    yield
    _clear_provider_environment()
    clear_provider_state()
