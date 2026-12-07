from __future__ import annotations

import pandas as pd

from agent import insights
from agent.config import Settings


def test_build_insights_honors_ai_opt_out_without_contacting_provider(monkeypatch):
    frame = pd.DataFrame({"amount": [10.0, 12.0, 9.0, 15.0], "group": ["A", "B", "A", "B"]})

    def unexpected_provider_call(*_args, **_kwargs):
        raise AssertionError("provider must not be contacted when use_ai is false")

    monkeypatch.setattr(insights, "summarize_facts", unexpected_provider_call)

    result = insights.build_insights(
        frame,
        {"rows": len(frame), "columns": frame.shape[1], "missing_pct": 0.0},
        Settings(llm_provider="openai", llm_model="configured"),
        diagnostics={"target_metric": {"column": "amount"}},
        use_ai=False,
    )

    assert result["summary_provider"] == "rules"
    assert result["summary_status"] == "disabled"
