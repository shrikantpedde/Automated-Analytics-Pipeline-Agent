"""Domain plugin registry for DataPilot AI.

Domain plugins provide dataset-specific analysis, KPI definitions, charts, and insights
without polluting the generic analysis engine. Each plugin implements the DomainPlugin
protocol and is registered via the DOMAIN_PLUGINS dict.
"""
from __future__ import annotations

from typing import Any
from pathlib import Path

from .protocol import DomainPlugin

# Registry of all domain plugins
DOMAIN_PLUGINS: dict[str, DomainPlugin] = {}


def register_plugin(plugin: DomainPlugin) -> None:
    """Register a domain plugin."""
    DOMAIN_PLUGINS[plugin.domain_id] = plugin


def get_plugin(domain_id: str) -> DomainPlugin | None:
    """Get a plugin by domain_id."""
    return DOMAIN_PLUGINS.get(domain_id)


def detect_domain(
    clean_tables: dict[str, str],
    profiles: dict[str, Any]
) -> DomainPlugin | None:
    """Auto-detect the domain from schema and return the matching plugin."""
    for plugin in DOMAIN_PLUGINS.values():
        if plugin.detect(clean_tables, profiles):
            return plugin
    return None


# Import plugins to register them
from . import olist_plugin  # noqa: F401