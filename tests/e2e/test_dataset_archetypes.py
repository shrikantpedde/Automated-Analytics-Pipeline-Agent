"""End-to-end verification across the four dataset archetypes the pipeline must handle.

1. Multi-sheet transactional retail with cancellations/returns, mixed date formats, missing ids, partial trailing year, PII columns
2. Classification / churn dataset with NO date column
3. Multi-table star schema (fact + dimensions with foreign keys)
4. Messy survey / CRM export with PII (email_id, Customer Name, numeric phone, PII in free text) and mixed date formats

Each archetype runs the REAL pipeline (agent.multi_pipeline.run_pipeline) once per module; the tests then assert on the
actual deliverables on disk. Expected values come from independent oracles computed from the fixture, not from pipeline output.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest
from jsonschema import Draft202012Validator
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(Path(__file__).parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import archetype_fixtures as F  # noqa: E402
from agent.dashboard_model import DASHBOARD_MODEL_SCHEMA, load_dashboard_model  # noqa: E402
from agent.analyst_package.dashboard_payload import PAYLOAD_SCHEMA  # noqa: E402
from agent import api as api_module  # noqa: E402
from agent.multi_pipeline import run_pipeline  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore")

PLANTED = {"900001", "C900002", "900003", "C900004", "C900005", "900006"}


def _run(tmp_path_factory, name: str, write) -> Path:
    base = tmp_path_factory.mktemp(name)
    src = base / "in"
    src.mkdir()
    write(src)
    result = run_pipeline(src, base / "out", use_ai=False)
    return Path(result["output_dir"])


def _col(df: pd.DataFrame, key: str) -> str:
    """Column lookup by normalised name (governance rewrites headers to snake_case)."""
    return next(c for c in df.columns if re.sub(r"[^a-z0-9]", "", str(c).lower()) == key)


def _status(run: Path) -> dict:
    return json.loads((run / "analyst_package_status.json").read_text(encoding="utf-8"))


def _text(path: Path) -> str:
    suf = path.suffix.lower()
    try:
        if suf in {".csv", ".md", ".json", ".html", ".sql", ".txt", ".m", ".dax", ".py", ".ipynb"}:
            return path.read_text(encoding="utf-8", errors="ignore")
        if suf == ".xlsx":
            import openpyxl
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
            return "\n".join(" ".join(str(c) for c in row if c is not None) for ws in wb.worksheets for row in ws.iter_rows(values_only=True))
        if suf == ".pptx":
            from pptx import Presentation
            return "\n".join(sh.text_frame.text for s in Presentation(path).slides for sh in s.shapes if sh.has_text_frame)
        if suf == ".docx":
            import docx
            return "\n".join(p.text for p in docx.Document(path).paragraphs)
        if suf == ".pdf":
            from pypdf import PdfReader
            return "\n".join((pg.extract_text() or "") for pg in PdfReader(str(path)).pages)
    except Exception:
        return ""
    return ""


def _leaks(run: Path, emails: set[str], names: set[str], phones: set[str]) -> dict[str, list[str]]:
    hits: dict[str, list[str]] = {}
    for path in run.rglob("*"):
        if not path.is_file() or "raw" in path.relative_to(run).parts:  # raw/ is the intentional read-only source baseline
            continue
        t = _text(path)
        if not t:
            continue
        found = []
        if any(e in t for e in emails):
            found.append("email")
        if any(n in t for n in names):
            found.append("name")
        if any(re.search(rf"(?<!\d){ph}(?!\d)", t) for ph in phones):
            found.append("phone")
        if found:
            hits[str(path.relative_to(run))] = found
    return hits


# ====================================================================================================
# Archetype 1 - transactional retail with cancellations / returns and mixed date formats
# ====================================================================================================
@pytest.fixture(scope="module")
def retail():
    return F.retail_returns()


@pytest.fixture(scope="module")
def retail_run(tmp_path_factory, retail):
    def write(src: Path) -> None:
        workbook = src / "retail.xlsx"
        dates = pd.to_datetime(retail["InvoiceDate"], format="mixed")
        with pd.ExcelWriter(workbook) as writer:
            retail.loc[dates.dt.year == 2010].to_excel(writer, sheet_name="2010-2011", index=False)
            retail.loc[dates.dt.year == 2011].to_excel(writer, sheet_name="2011-2012", index=False)

    return _run(tmp_path_factory, "retail", write)


def test_retail_completes_without_failed_stages(retail_run):
    st = _status(retail_run)
    assert st["status"] == "completed" and not st.get("failed")


def test_retail_net_revenue_matches_independent_oracle(retail_run, retail):
    random_rows = retail[~retail["Invoice"].isin(PLANTED)]
    oracle_net = float((random_rows["Quantity"] * random_rows["Price"]).sum()) + 6 * 5.0   # 10-unit sale less 4 returned
    sign = pd.read_csv(retail_run / "metric_reconciliation_signoff.csv").iloc[0]
    assert sign["returns_netted"] == "YES" and sign["reconciliation_status"] == "PASS"
    assert sign["net_revenue"] == pytest.approx(oracle_net, abs=0.05)
    master = pd.read_csv(retail_run / "final_analytics_dataset.csv")
    assert master["revenue"].sum() == pytest.approx(oracle_net, abs=0.05)


def test_reversed_mega_order_never_inflates_net_revenue(retail_run, retail):
    sign = pd.read_csv(retail_run / "metric_reconciliation_signoff.csv").iloc[0]
    mega_value = 80995 * 2.08
    assert sign["matched_returns"] >= mega_value                     # the cancelled order is netted out ...
    assert sign["gross_sales"] - sign["matched_returns"] == pytest.approx(sign["net_revenue"], abs=0.01)   # bridge ties
    master = pd.read_csv(retail_run / "final_analytics_dataset.csv")
    assert "MEGA1" not in set(master[_col(master, "stockcode")].astype(str)) and 80995 not in set(master[_col(master, "quantity")])
    assert sign["unmatched_returns"] == pytest.approx(3 * 9.0, abs=0.01)     # orphan credit note is reported, not netted
    audit = pd.read_csv(retail_run / "matched_returns_audit.csv")
    assert 80995 in set(audit["reversed_quantity"].astype(int)) and set(audit.columns) >= {"invoice", "sku", "reversed_quantity", "fully_reversed"}


def test_partial_return_is_netted_pro_rata(retail_run):
    master = pd.read_csv(retail_run / "final_analytics_dataset.csv")
    row = master[master[_col(master, "invoice")].astype(str) == "900003"].iloc[0]
    assert row[_col(master, "quantity")] == 6 and row["revenue"] == pytest.approx(30.0)


def test_retail_reports_show_the_revenue_bridge_everywhere(retail_run):
    md = (retail_run / "reconciliation_report.md").read_text(encoding="utf-8")
    assert "Gross Merchandise Sales" in md and "Matched Merchandise Returns" in md and "Net Merchandise Revenue" in md and "Unmatched Merchandise Credits" in md
    csv = pd.read_csv(retail_run / "reconciliation_report.csv")
    assert not (csv["status"] == "FAIL").any()
    bridge = csv[csv["check"] == "Gross Merchandise Sales - Matched Merchandise Returns - Unmatched Merchandise Credits = Net Merchandise Revenue"]
    assert len(bridge) == 1 and float(bridge["difference"].iloc[0]) == pytest.approx(0.0, abs=0.005)
    # the fact table must hold real rows only: no synthetic/plug row
    synthetic = csv[csv["check"] == "Synthetic / all-null rows in analysis table"]
    assert len(synthetic) == 1 and float(synthetic["actual"].iloc[0]) == 0.0
    report = (retail_run / "executive_insight_report.md").read_text(encoding="utf-8")
    assert "Revenue bridge: Gross Merchandise Sales" in report and "Net Merchandise Revenue" in report and "PAPER CRAFT" not in report.split("Top Revenue-Generating Products")[-1][:1500]
    kpis = pd.read_csv(retail_run / "kpi_definitions.csv")
    assert {"Gross Merchandise Sales", "Matched Merchandise Returns", "Unmatched Merchandise Credits"} <= set(kpis["kpi"])
    deck = _text(retail_run / "executive_presentation.pptx")
    assert "Net Merchandise Revenue" in deck and "Raw source total" in deck
    wb = _text(retail_run / "analysis_workbook.xlsx")
    assert "Matched Merchandise Returns" in wb and "Gross Merchandise Sales" in wb


def test_mixed_date_formats_never_become_null(retail_run, retail):
    cleaned = pd.read_csv(retail_run / "final_analytics_dataset.csv")
    assert int(cleaned[_col(cleaned, "invoicedate")].isna().sum()) == 0
    stamps = pd.to_datetime(cleaned[_col(cleaned, "invoicedate")])
    assert stamps.min().date().isoformat() == "2010-01-04" and stamps.max().date().isoformat() == "2011-12-09"
    q = json.loads((retail_run / "quality_report.json").read_text(encoding="utf-8"))
    check = next(c for t in q["tables"].values() for c in t["timestamp_checks"] if c["column"] == "InvoiceDate")
    assert check["parsed_values"] == check["nonempty_values"] and check["converted"] is True
    assert not list(retail_run.glob("cleaned_*.csv"))


def test_yoy_is_like_for_like_when_trailing_year_is_partial(retail_run):
    text = (retail_run / "insights.csv").read_text(encoding="utf-8")
    assert "like-for-like" in text and "Jan\u2013Nov" in text
    assert not re.search(r"changed [+-]\d+\.\d% from 2010 to 2011", text)


def test_single_source_at_risk_counts_across_report_and_recommendations(retail_run):
    pattern = re.compile(r"(\d[\d,]*)\s+(?:at-risk|At-Risk)\s+(?:customers|accounts)", re.I)
    found: set[str] = set()
    for name in ("executive_insight_report.md", "recommendations.csv", "insights.csv"):
        found |= {m.group(1) for m in pattern.finditer((retail_run / name).read_text(encoding="utf-8"))}
    assert len(found) == 1, f"At-Risk counts disagree across deliverables: {found}"
    checks = pd.read_csv(retail_run / "reconciliation_report.csv")
    row = checks[checks["check"].str.startswith("At-Risk customer count")].iloc[0]
    assert row["status"] == "PASS"


def test_top_three_decisions_are_three_and_distinct(retail_run):
    report = (retail_run / "executive_insight_report.md").read_text(encoding="utf-8")
    assert "Top 3 Executive Decisions" in report
    titles = re.findall(r"^### Decision #\d+: (.+)$", report, re.M)
    assert len(titles) == 3 and len({t.casefold() for t in titles}) == 3


def test_bottom_entity_is_a_real_country(retail_run, retail):
    kpis = pd.read_csv(retail_run / "kpi_definitions.csv")
    row = kpis[kpis["kpi"].str.contains("Lowest", case=False, na=False)]
    if len(row):
        value = str(row.iloc[0]["value"])
        assert "Other (" not in value and value in set(retail["Country"])


def test_data_quality_score_reflects_raw_defects_and_missing_ids(retail_run, retail):
    sc = pd.read_csv(retail_run / "data_quality_scorecard.csv").iloc[0]
    assert sc["validity_before"] < 1.0 and sc["validity_after"] < 1.0           # not the old 1.0 / 99.3 illusion
    assert int(sc["missing_entity_key_rows_before"]) == int(retail["Customer ID"].isna().sum())
    assert sc["entity_key_column"] == "Customer ID" and sc["business_rule_defect_rows"] >= 4


def test_sidecars_are_pii_masked_and_no_unmasked_temp_files_remain(retail_run, retail):
    quarantine = (retail_run / "quarantined_rows.csv").read_text(encoding="utf-8")
    assert "C900005" in quarantine or "quarantine_reason" in quarantine
    people = retail.dropna(subset=["email_id"])
    assert not any(e in quarantine for e in set(people["email_id"]))
    assert not any(n in quarantine for n in set(people["Customer Name"].dropna()))
    assert not list(retail_run.glob("*.tmp")) and not list(retail_run.glob("*unmasked*"))


def test_retail_has_no_pii_leak_in_any_deliverable(retail_run, retail):
    hits = _leaks(retail_run, set(retail["email_id"].dropna()), set(retail["Customer Name"].dropna()), set())
    assert hits == {}, f"PII leaked into: {hits}"


def test_retail_dashboard_model_is_available_and_ties_to_net_revenue(retail_run):
    model = load_dashboard_model(retail_run)
    assert model["available"] and model["cube"]["has_time"]
    cube = model["cube"]
    total = sum(r[-3] for r in cube["rows"]) + sum(r[-3] for r in cube["undated_rows"])
    sign = pd.read_csv(retail_run / "metric_reconciliation_signoff.csv").iloc[0]
    assert total == pytest.approx(sign["net_revenue"], abs=0.05)


# ====================================================================================================
# Archetype 2 - classification / churn, no date column
# ====================================================================================================
@pytest.fixture(scope="module")
def churn_run(tmp_path_factory):
    return _run(tmp_path_factory, "churn", lambda src: F.churn_no_dates().to_csv(src / "churn.csv", index=False))


def test_churn_runs_cleanly_without_a_date_column(churn_run):
    st = _status(churn_run)
    assert st["status"] == "completed" and not st.get("failed")
    text = (churn_run / "executive_insight_report.md").read_text(encoding="utf-8")
    assert not re.search(r"\bNaN\b|\bnan\b|\bNone\b|undefined", text)
    assert "period not determinable" in text


def test_churn_is_untouched_by_returns_netting_and_reports_no_bridge(churn_run):
    q = json.loads((churn_run / "quality_report.json").read_text(encoding="utf-8"))
    assert all("returns_netting" not in t for t in q["tables"].values())
    sign = pd.read_csv(churn_run / "metric_reconciliation_signoff.csv").iloc[0]
    assert sign["reconciliation_status"] in {"PASS", "NOT_VERIFIED"} and sign["reconciliation_status"] != "FAIL"
    assert pd.isna(sign["matched_returns"]) and not (churn_run / "matched_returns_audit.csv").exists()
    assert "net revenue" not in (churn_run / "executive_insight_report.md").read_text(encoding="utf-8").lower().split("## 3.")[0]


def test_churn_dashboard_model_degrades_gracefully_and_decisions_are_three(churn_run):
    model = load_dashboard_model(churn_run)
    assert model["available"] is False or model["cube"]["has_time"] is False
    report = (churn_run / "executive_insight_report.md").read_text(encoding="utf-8")
    assert len(re.findall(r"^### Decision #\d+:", report, re.M)) == 3


def test_churn_customer_id_is_reported_as_pseudonymous_not_hidden(churn_run):
    audit = pd.read_csv(churn_run / "Privacy_&_PII_Audit.csv")
    row = audit[audit["column"].str.lower().str.contains("customer")]
    assert (row["action"] == "retained_unmasked").all() if len(row) else True


@pytest.mark.parametrize("run_fixture", ["retail_run", "churn_run"])
def test_executive_contract_artifacts_and_public_charts(request, run_fixture, monkeypatch):
    run = request.getfixturevalue(run_fixture)
    required = {
        "dashboard_payload.json",
        "executive_insight_report.md",
        "executive_insight_report.pdf",
        "executive_presentation.pptx",
        "analysis_workbook.xlsx",
        "interactive_dashboard.html",
    }

    status = _status(run)
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    run_manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    assert required <= set(status["files"])
    assert required <= set(manifest["generated_files"])
    assert required <= set(run_manifest["deliverables"])
    assert all((run / name).is_file() and (run / name).stat().st_size > 0 for name in required)
    assert not any("fallback" in warning.casefold() for warning in status["warnings"])

    monkeypatch.setattr(api_module, "OUTPUT_ROOT", run.parent)
    client = TestClient(api_module.app)
    for name in required:
        response = client.get(f"/api/runs/{run.name}/files/{name}")
        assert response.status_code == 200, f"{name}: {response.status_code}"
        assert response.content

    executive_summary = _text(run / "executive_summary.md")
    assert "internal metadata" not in executive_summary.casefold()
    assert "__agent_" not in executive_summary.casefold()
    assert "No operational action met the evidence and business-lever thresholds" not in executive_summary
    assert not re.search(r"^- \*\*[a-z0-9_]+:\*\*", executive_summary, re.M)
    assert len(re.findall(r"^## 6\.", executive_summary, re.M)) == 1
    quality_pdf = _text(run / "quality_report.pdf").casefold()
    assert "internal metadata" not in quality_pdf and "__agent_" not in quality_pdf

    payload = json.loads((run / "dashboard_payload.json").read_text(encoding="utf-8"))
    Draft202012Validator(PAYLOAD_SCHEMA, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    model = load_dashboard_model(run)
    Draft202012Validator(DASHBOARD_MODEL_SCHEMA).validate(model)

    summary = json.loads((run / "analysis_summary.json").read_text(encoding="utf-8"))
    semantic = summary["audit"]["semantic_profile"]
    normalize = lambda value: re.sub(r"[^a-z0-9]", "", str(value).casefold())
    roles = {normalize(column["name"]): column.get("semantic_role") for column in semantic["columns"]}

    for chart in payload["charts"]:
        dimension = chart["dimension"]
        if dimension:
            assert roles.get(normalize(dimension)) not in {"identifier", "internal_metadata"}
        assert not re.search(r"__agent_|_source_", " ".join([chart["title"], *chart["labels"]]), re.I)
    descriptive = pd.read_csv(run / "advanced_metrics.csv")
    for metric in descriptive.loc[descriptive["analysis_type"] == "descriptive", "metric"]:
        assert roles.get(normalize(metric)) not in {"identifier", "internal_metadata"}

    public_outputs = (
        "analysis_summary.json",
        "executive_insight_report.md",
        "executive_insight_report.pdf",
        "executive_presentation.pptx",
        "interactive_dashboard.html",
        "dashboard_payload.json",
        "analysis_queries.sql",
        "master_join_query.sql",
    )
    for name in public_outputs:
        path = run / name
        if path.is_file():
            assert not re.search(r"__agent_|_source_", _text(path), re.I), f"internal metadata leaked into {name}"


# ====================================================================================================
# Archetype 3 - multi-table star schema
# ====================================================================================================
@pytest.fixture(scope="module")
def star_tables():
    return F.star_schema()


@pytest.fixture(scope="module")
def star_run(tmp_path_factory, star_tables):
    def write(src):
        for name, frame in star_tables.items():
            frame.to_csv(src / f"{name}.csv", index=False)
    return _run(tmp_path_factory, "star", write)


def test_star_schema_runs_and_discovers_relationships(star_run):
    st = _status(star_run)
    assert st["status"] == "completed" and not st.get("failed")
    schema = json.loads((star_run / "model_schema.json").read_text(encoding="utf-8"))
    rels = schema.get("relationships") or schema.get("validated_relationships") or []
    assert len(rels) >= 2


def test_star_schema_totals_tie_to_the_fact_table(star_run, star_tables):
    fact = star_tables["fact_sales"]
    sign = pd.read_csv(star_run / "metric_reconciliation_signoff.csv").iloc[0]
    assert sign["reconciliation_status"] in {"PASS", "NOT_VERIFIED"}
    recon = pd.read_csv(star_run / "reconciliation_report.csv")
    assert not (recon["status"] == "FAIL").any()
    master = pd.read_csv(star_run / "final_analytics_dataset.csv")
    amount_col = next(c for c in master.columns if c.lower() in {"sales_amount", "revenue"})
    assert master[amount_col].sum() == pytest.approx(float(fact["sales_amount"].sum()), rel=1e-6)


def test_star_schema_dashboard_cube_ties_to_source_and_is_unaffected_by_returns_logic(star_run, star_tables):
    q = json.loads((star_run / "quality_report.json").read_text(encoding="utf-8"))
    assert all("returns_netting" not in t for t in q["tables"].values())
    model = load_dashboard_model(star_run)
    assert model["available"]
    cube = model["cube"]
    total = sum(r[-3] for r in cube["rows"]) + sum(r[-3] for r in cube["undated_rows"])
    assert total == pytest.approx(float(star_tables["fact_sales"]["sales_amount"].sum()), rel=1e-6)


# ====================================================================================================
# Archetype 4 - messy survey / CRM export with PII and mixed date formats
# ====================================================================================================
@pytest.fixture(scope="module")
def survey():
    return F.survey_crm_pii()


@pytest.fixture(scope="module")
def survey_run(tmp_path_factory, survey):
    return _run(tmp_path_factory, "survey", lambda src: survey.to_csv(src / "survey.csv", index=False))


def test_survey_completes_and_parses_every_mixed_format_date(survey_run):
    st = _status(survey_run)
    assert st["status"] == "completed" and not st.get("failed")
    cleaned = pd.read_csv(survey_run / "final_analytics_dataset.csv")
    date_col = next(c for c in cleaned.columns if "date" in c.lower())
    assert int(cleaned[date_col].isna().sum()) == 0


def test_survey_pii_is_masked_everywhere_including_profile_dictionary_charts_and_free_text(survey_run, survey):
    hits = _leaks(survey_run, set(survey["email_id"]), set(survey["Customer Name"]), {str(p) for p in survey["Phone No"]})
    assert hits == {}, f"PII leaked into: {hits}"
    assert "99999 88888" not in (survey_run / "final_analytics_dataset.csv").read_text(encoding="utf-8")
    assert not list(survey_run.glob("cleaned_*.csv"))


def test_survey_pii_audit_lists_every_pii_column(survey_run):
    audit = pd.read_csv(survey_run / "Privacy_&_PII_Audit.csv")
    cols = set(audit["column"].str.lower())
    assert {"email_id", "customer_name", "phone_no"} <= cols
    assert (audit.loc[audit["column"].str.lower().isin({"email_id", "customer_name", "phone_no"}), "action"] == "masked_or_hashed").all()
    profile = json.loads((survey_run / "profile.json").read_text(encoding="utf-8"))
    entry = next(c for c in profile["tables"]["survey"]["columns"] if c["name"] == "email_id")
    assert entry["min"] == "[redacted: PII]" and entry.get("pii_redacted") is True


def test_survey_non_pii_analysis_columns_are_preserved(survey_run, survey):
    master = pd.read_csv(survey_run / "final_analytics_dataset.csv")
    income = next(c for c in master.columns if "income" in c.lower())
    # Financial amounts are never fabricated: missing incomes stay NULL (the total equals the source total exactly) and
    # the shortfall is disclosed through completeness rather than hidden behind an imputed median.
    missing = int(survey["Annual Income"].isna().sum())
    assert missing > 0
    assert master[income].sum() == pytest.approx(float(survey["Annual Income"].sum()), rel=1e-9)
    assert int(master[income].isna().sum()) == missing
    scorecard = pd.read_csv(survey_run / "data_quality_scorecard.csv").iloc[0]
    assert float(scorecard["completeness_after"]) < 1.0
    masked_cities = set(master[next(c for c in master.columns if c.lower() == "city")].dropna().astype(str))
    assert set(survey["City"]).isdisjoint(masked_cities)
    assert all(value.startswith("sha256:") for value in masked_cities)
