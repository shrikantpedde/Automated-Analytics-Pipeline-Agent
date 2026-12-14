"""Any-dataset regression: retail heuristics must never fire on non-retail data.

Finance/GL (negative postings), HR attrition, SaaS billing (free tier + credit notes) and supply chain (negative stock
adjustments) are run end-to-end. Each must keep every source row and every signed amount, quarantine nothing for being
negative, and never emit retail-bridge vocabulary.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agent.multi_pipeline import run_pipeline

RETAIL_ONLY_PHRASES = ("Net Merchandise Revenue", "Gross Merchandise Sales", "Unmatched Merchandise Credits",
                       "cancellation prefix", "Sale fully reversed", "non-merchandise charge")
RETAIL_RULE_REASONS = ("cancellation", "negative quantity", "return", "fully reversed", "Non-merchandise")


def finance_gl() -> tuple[pd.DataFrame, str]:
    rng = np.random.default_rng(101)
    n = 600
    amount = np.round(rng.normal(0, 2500, n), 2)                       # ~50% negative postings: credits are normal in a ledger
    df = pd.DataFrame({
        "journal_id": [f"JE{i:06d}" for i in range(n)],
        "posting_date": pd.date_range("2024-01-01", periods=n, freq="6h").strftime("%Y-%m-%d"),
        "account": rng.choice(["4000 Revenue", "5000 COGS", "6100 Payroll", "2100 Payables", "1200 Receivables"], n),
        "cost_center": rng.choice(["CC10", "CC20", "CC30"], n),
        "amount": amount,
        "memo": rng.choice(["Accrual", "Reversal of accrual", "Invoice", "Credit note", "Adjustment"], n),
    })
    return df, "amount"


def hr_attrition() -> tuple[pd.DataFrame, str]:
    rng = np.random.default_rng(102)
    n = 500
    df = pd.DataFrame({
        "employee_id": range(1000, 1000 + n),
        "department": rng.choice(["Sales", "Engineering", "Support", "Finance"], n),
        "hire_date": pd.to_datetime("2015-01-01") + pd.to_timedelta(rng.integers(0, 3000, n), unit="D"),
        "monthly_income": np.round(rng.lognormal(8.6, 0.4, n), 2),
        "overtime": rng.choice(["Yes", "No"], n),
        "attrition": rng.choice(["Yes", "No"], n, p=[0.16, 0.84]),
        "salary_adjustment": np.round(rng.normal(0, 300, n), 2),        # negative adjustments (pay cuts) are valid
    })
    df["hire_date"] = df["hire_date"].dt.strftime("%Y-%m-%d")
    return df, "salary_adjustment"


def saas_billing() -> tuple[pd.DataFrame, str]:
    rng = np.random.default_rng(103)
    n = 500
    plan = rng.choice(["Free", "Pro", "Team", "Enterprise"], n, p=[0.3, 0.35, 0.25, 0.1])
    price = np.select([plan == "Free", plan == "Pro", plan == "Team"], [0.0, 29.0, 99.0], 499.0)
    refund = rng.random(n) < 0.08
    df = pd.DataFrame({
        "invoice_id": [f"INV{i:06d}" for i in range(n)],
        "account_id": rng.integers(1, 120, n),
        "billing_date": pd.date_range("2023-01-01", periods=n, freq="12h").strftime("%Y-%m-%d"),
        "plan": plan,
        "price": price,
        "mrr_change": np.where(refund, -price, price),                   # credit notes / downgrades are negative MRR movements
    })
    return df, "mrr_change"


def supply_chain() -> tuple[pd.DataFrame, str]:
    rng = np.random.default_rng(104)
    n = 500
    df = pd.DataFrame({
        "shipment_id": [f"SH{i:06d}" for i in range(n)],
        "ship_date": pd.date_range("2024-01-01", periods=n, freq="8h").strftime("%Y-%m-%d"),
        "warehouse": rng.choice(["Leeds", "Rotterdam", "Dallas"], n),
        "sku": rng.choice([f"SKU{i:03d}" for i in range(40)], n),
        "units": rng.integers(1, 500, n),
        "stock_adjustment": rng.integers(-60, 60, n),                    # negative inventory adjustments are normal
        "freight_cost": np.round(rng.uniform(40, 900, n), 2),
    })
    return df, "stock_adjustment"


ARCHETYPES = {"finance_gl": finance_gl, "hr_attrition": hr_attrition, "saas_billing": saas_billing, "supply_chain": supply_chain}


@pytest.fixture(scope="module", params=list(ARCHETYPES))
def archetype_run(request, tmp_path_factory):
    source, signed_column = ARCHETYPES[request.param]()
    base = tmp_path_factory.mktemp(request.param)
    inbox = base / "in"
    inbox.mkdir()
    source.to_csv(inbox / f"{request.param}.csv", index=False)
    run = Path(run_pipeline(inbox, base / "out", use_ai=False)["output_dir"])
    return request.param, source, signed_column, run


def test_every_row_and_signed_amount_is_preserved(archetype_run):
    _, source, signed_column, run = archetype_run
    master = pd.read_csv(run / "final_analytics_dataset.csv")
    column = next(c for c in master.columns if c.lower().replace(" ", "_") == signed_column)
    assert len(master) == len(source)
    assert master[column].sum() == pytest.approx(float(source[signed_column].sum()), abs=0.01)
    assert (master[column] < 0).sum() == (source[signed_column] < 0).sum()          # negatives are kept, not quarantined
    assert master.drop(columns=[column]).isna().all(axis=1).sum() == 0              # and no synthetic rows were added


def test_no_retail_rule_fires(archetype_run):
    _, source, _, run = archetype_run
    quarantine = run / "quarantined_rows.csv"
    if quarantine.is_file():
        reasons = " ".join(pd.read_csv(quarantine)["quarantine_reason"].astype(str).unique()) if quarantine.stat().st_size > 5 else ""
        assert not any(term.lower() in reasons.lower() for term in RETAIL_RULE_REASONS), reasons


def test_no_retail_vocabulary_in_deliverables(archetype_run):
    _, _, _, run = archetype_run
    text = ""
    for name in ("kpi_definitions.csv", "reconciliation_report.csv", "reconciliation_report.md", "executive_insight_report.md"):
        path = run / name
        if path.is_file():
            text += path.read_text(encoding="utf-8", errors="ignore")
    for phrase in RETAIL_ONLY_PHRASES:
        assert phrase.lower() not in text.lower(), f"{phrase!r} leaked into a non-retail run"


def test_no_internal_retail_class_column_and_package_integrity(archetype_run):
    import json
    _, _, _, run = archetype_run
    master = pd.read_csv(run / "final_analytics_dataset.csv")
    assert not any("revenue_class" in c.lower() for c in master.columns)
    status = json.loads((run / "analyst_package_status.json").read_text(encoding="utf-8"))
    assert not status.get("delivery_blocked"), status.get("warnings")

