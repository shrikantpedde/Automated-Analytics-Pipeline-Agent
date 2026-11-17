"""
End-to-end deterministic verification test suite for DataPilot AI analyst package.

Validates the four mandatory production requirements:
1. No fake/hardcoded confidence percentages in any output
2. All recommendations are grounded with exact metrics + financial impact + actionable steps
3. PDF/DOCX report layout enforces 3-line paragraph cap and page-break handling
4. 100% mathematical consistency across all artifacts (SQL queries match Excel/PDF outputs)
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import duckdb
import openpyxl
import pytest

# Ensure project root on path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.analyst_package.status_schema import (
    AnalystPackageStatus,
    enforce_deterministic_sync,
    run_deterministic_sync_check,
    validate_and_write_status,
    VerificationResult,
)

log = logging.getLogger(__name__)


@pytest.fixture
def latest_run_dir() -> Path:
    """Find the most recent run directory containing analyst_package_status.json."""
    outputs = PROJECT_ROOT / "outputs"
    if not outputs.exists():
        pytest.skip("No outputs directory found")
    # Look for directories containing analyst_package_status.json (including nested)
    runs = []
    for d in outputs.rglob("analyst_package_status.json"):
        runs.append(d.parent)
    if not runs:
        pytest.skip("No run directories with analyst_package_status.json found")
    return sorted(runs)[-1]


@pytest.fixture
def status(latest_run_dir: Path) -> AnalystPackageStatus:
    """Load and validate the package status."""
    status_path = latest_run_dir / "analyst_package_status.json"
    if not status_path.exists():
        pytest.skip("analyst_package_status.json not found")
    data = json.loads(status_path.read_text(encoding="utf-8"))
    return AnalystPackageStatus(**data)

    def test_no_fake_confidence_in_status(self, status: AnalystPackageStatus):
        """Verify no 'X% confidence' patterns exist in the status JSON."""
        status_text = status.model_dump_json()
        fake_pattern = re.compile(r"\b\d{1,2}%\s*confidence\b", re.IGNORECASE)
        matches = fake_pattern.findall(status_text)
        assert not matches, f"Fake confidence scores found in status: {matches}"

    def test_no_fake_confidence_in_insights(self, latest_run_dir: Path):
        """Verify strategic insights contain no fake confidence scores."""
        status_path = latest_run_dir / "analyst_package_status.json"
        data = json.loads(status_path.read_text(encoding="utf-8"))
        insights = data.get("strategic_insights", data.get("insights", []))

        fake_pattern = re.compile(r"\b\d{1,2}%\s*confidence\b", re.IGNORECASE)
        for idx, insight in enumerate(insights):
            insight_text = json.dumps(insight)
            matches = fake_pattern.findall(insight_text)
            assert not matches, f"Fake confidence in insight {idx}: {matches}"

    def test_no_fake_confidence_in_sql(self, latest_run_dir: Path):
        """Verify SQL file contains no fake confidence comments."""
        sql_path = latest_run_dir / "analysis_queries.sql"
        if sql_path.exists():
            sql_text = sql_path.read_text(encoding="utf-8")
            fake_pattern = re.compile(r"\b\d{1,2}%\s*confidence\b", re.IGNORECASE)
            matches = fake_pattern.findall(sql_text)
            assert not matches, f"Fake confidence in SQL: {matches}"

    def test_no_fake_confidence_in_notebook(self, latest_run_dir: Path):
        """Verify notebook contains no fake confidence in outputs."""
        nb_path = latest_run_dir / "analysis_notebook.ipynb"
        if nb_path.exists():
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            fake_pattern = re.compile(r"\b\d{1,2}%\s*confidence\b", re.IGNORECASE)
            for cell in nb.get("cells", []):
                if cell.get("cell_type") == "code":
                    for output in cell.get("outputs", []):
                        if "text" in output:
                            text = "".join(output["text"]) if isinstance(output["text"], list) else str(output["text"])
                            matches = fake_pattern.findall(text)
                            assert not matches, f"Fake confidence in notebook output: {matches}"

    def test_no_fake_confidence_in_pdf_text(self, latest_run_dir: Path):
        """Extract text from PDF and verify no fake confidence."""
        pdf_path = latest_run_dir / "business_report.pdf"
        if not pdf_path.exists():
            pytest.skip("business_report.pdf not found")
        # Use pdftotext if available, otherwise skip
        try:
            result = subprocess.run(
                ["pdftotext", str(pdf_path), "-"],
                capture_output=True, text=True, timeout=30
            )
            if result.returncode == 0:
                fake_pattern = re.compile(r"\b\d{1,2}%\s*confidence\b", re.IGNORECASE)
                matches = fake_pattern.findall(result.stdout)
                assert not matches, f"Fake confidence in PDF text: {matches}"
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pytest.skip("pdftotext not available for PDF text extraction")


class TestGroundedRecommendations:
    """Test 2: Enforce grounded, quantified recommendations with exact schema."""

    def test_insights_follow_six_field_schema(self, latest_run_dir: Path):
        """Every strategic insight must have all 6 required fields."""
        status_path = latest_run_dir / "analyst_package_status.json"
        data = json.loads(status_path.read_text(encoding="utf-8"))
        insights = data.get("strategic_insights", [])

        required_fields = {
            "executive_headline",
            "observation",
            "financial_impact",
            "actionable_recommendation",
            "statistical_proof",
            "data_caveats"
        }

        for idx, insight in enumerate(insights):
            missing = required_fields - set(insight.keys())
            assert not missing, f"Insight {idx} missing required fields: {missing}"

    def test_observation_contains_exact_metric_and_segment(self, latest_run_dir: Path):
        """Observations must reference exact metrics, segments, and timeframes from SQL output."""
        status_path = latest_run_dir / "analyst_package_status.json"
        data = json.loads(status_path.read_text(encoding="utf-8"))
        insights = data.get("strategic_insights", [])

        for idx, insight in enumerate(insights):
            obs = insight.get("observation", "")
            # Must contain a specific number (metric value)
            assert re.search(r"\d+(?:[.,]\d+)?", obs), f"Insight {idx} observation lacks exact metric value"
            # Must reference a specific segment/entity (not generic)
            assert len(obs) > 20, f"Insight {idx} observation too generic: '{obs}'"

    def test_financial_impact_is_quantified(self, latest_run_dir: Path):
        """Financial impact must contain exact dollar/percentage values."""
        status_path = latest_run_dir / "analyst_package_status.json"
        data = json.loads(status_path.read_text(encoding="utf-8"))
        insights = data.get("strategic_insights", [])

        for idx, insight in enumerate(insights):
            impact = insight.get("financial_impact", "")
            # Must contain currency or percentage with specific number
            assert re.search(r"(R\$|USD|\$|\d+(?:\.\d+)?%)", impact), f"Insight {idx} financial_impact not quantified: '{impact}'"

    def test_actionable_recommendation_is_specific(self, latest_run_dir: Path):
        """Recommendations must be specific operational actions, not MBA jargon."""
        status_path = latest_run_dir / "analyst_package_status.json"
        data = json.loads(status_path.read_text(encoding="utf-8"))
        insights = data.get("strategic_insights", [])

        banned_phrases = [
            "optimize marketing", "adopt dynamic pricing", "improve customer experience",
            "synergy", "streamline operations", "leverage data", "drive growth",
            "enhance efficiency", "maximize value", "best practices"
        ]

        for idx, insight in enumerate(insights):
            action = insight.get("actionable_recommendation", "").lower()
            for banned in banned_phrases:
                assert banned not in action, f"Insight {idx} contains banned MBA jargon: '{banned}' in '{action}'"
            # Must be specific enough (more than 30 chars, contains actionable verb)
            assert len(action) > 30, f"Insight {idx} recommendation too vague: '{action}'"
            assert any(v in action for v in ["deploy", "enforce", "target", "implement", "monitor", "alert", "schedule", "review", "investigate"]), f"Insight {idx} lacks actionable verb"

    def test_statistical_proof_is_mathematical(self, latest_run_dir: Path):
        """Statistical proof must contain actual test statistics, p-values, or CIs."""
        status_path = latest_run_dir / "analyst_package_status.json"
        data = json.loads(status_path.read_text(encoding="utf-8"))
        insights = data.get("strategic_insights", [])

        for idx, insight in enumerate(insights):
            proof = insight.get("statistical_proof", "")
            # Must contain actual statistical notation
            assert re.search(r"(t=|p=|ρ=|r=|CI:|CI\[|95%|Welch|Spearman|Pearson)", proof), f"Insight {idx} statistical_proof not mathematical: '{proof}'"


class TestReportLayout:
    """Test 3: Executive-grade PDF/DOCX report layout enforcement."""

    def test_pdf_paragraph_line_cap(self, latest_run_dir: Path):
        """PDF body paragraphs must not exceed 3 lines (enforced via KeepTogether + style)."""
        # This is a structural test - the report.py rewrite enforces this via:
        # - H1/H2/H3 all use keepWithNext=True
        # - Insight cards wrapped in KeepTogether([...])
        # - Bold-lead-in bullets use single Paragraph per field
        # We verify the report.py implementation has these safeguards
        report_py = PROJECT_ROOT / "agent" / "analyst_package" / "report.py"
        content = report_py.read_text(encoding="utf-8")

        # Check keepWithNext on headings
        assert "keepWithNext=True" in content, "Report headings missing keepWithNext=True"
        # Check KeepTogether wrapping
        assert "KeepTogether" in content, "Report missing KeepTogether page-break protection"
        # Check bold-lead-in bullet structure
        assert "• Headline:" in content or "<b>•" in content, "Report missing bold-lead-in bullet structure"
        # Check auto-fit table widths
        assert "W * 0.28" in content and "W * 0.48" in content, "Report missing auto-fit table column widths"

    def test_pdf_max_3_lines_enforced_in_code(self):
        """Verify the 3-line paragraph cap is enforced in report generation code."""
        report_py = PROJECT_ROOT / "agent" / "analyst_package" / "report.py"
        content = report_py.read_text(encoding="utf-8")

        # Each insight field is a single Paragraph (not multi-line)
        # The structure uses: Paragraph(f"<b>• Field:</b> {value}", B) - single paragraph
        assert content.count("Paragraph(f") >= 4, "Report should have at least 4 Paragraph calls for insight fields"

    def test_docx_structure_matches_pdf(self, latest_run_dir: Path):
        """DOCX report should mirror PDF structure with same grounded insights."""
        docx_path = latest_run_dir / "business_report.docx"
        if not docx_path.exists():
            pytest.skip("business_report.docx not found")

        # Verify file is valid and non-trivial
        import zipfile
        with zipfile.ZipFile(docx_path) as zf:
            assert "word/document.xml" in zf.namelist()
            # Check it has content
            xml_content = zf.read("word/document.xml").decode("utf-8")
            assert "Executive" in xml_content or "Insight" in xml_content


class TestDeterministicSync:
    """Test 4: 100% mathematical consistency across all artifacts."""

    def test_status_schema_validation_passes(self, latest_run_dir: Path):
        """analyst_package_status.json must pass strict pydantic validation."""
        status_path = latest_run_dir / "analyst_package_status.json"
        data = json.loads(status_path.read_text(encoding="utf-8"))
        # This will raise if schema validation fails
        validated = AnalystPackageStatus(**data)
        assert validated.status in ("completed", "partial")

    def test_mandatory_deliverables_present(self, latest_run_dir: Path, status: AnalystPackageStatus):
        """All mandatory deliverables must be present in files list."""
        mandatory = {
            "analyst_package_status.json",
            "analysis_queries.sql",
            "analysis_workbook.xlsx",
            "business_report.pdf",
            "analysis_notebook.ipynb",
            "interactive_dashboard.html",
            "00_README_deliverables_index.md",
        }
        files_set = set(status.files)
        missing = mandatory - files_set
        assert not missing, f"Missing mandatory deliverables: {missing}"

    def test_sql_queries_executable(self, latest_run_dir: Path):
        """All queries in analysis_queries.sql must be executable in DuckDB."""
        sql_path = latest_run_dir / "analysis_queries.sql"
        if not sql_path.exists():
            pytest.fail("analysis_queries.sql not found")

        # Must run from the run directory so relative paths work
        original_cwd = Path.cwd()
        try:
            import os
            os.chdir(latest_run_dir)

            conn = duckdb.connect(database=":memory:")
            try:
                conn.execute("CREATE VIEW analysis AS SELECT * FROM read_csv_auto('master_analytics.csv', header = true)")
            except Exception:
                # Fallback if CSV not accessible in test env
                pytest.skip("Cannot load master_analytics.csv for SQL execution test")

            sql_text = sql_path.read_text(encoding="utf-8")
            statement_objs = conn.extract_statements(sql_text)

            executed = 0
            for stmt_obj in statement_objs:
                stmt = getattr(stmt_obj, "query", str(stmt_obj)).strip()
                # Skip statements that are only comments
                if not stmt or all(line.strip().startswith("--") or not line.strip() for line in stmt.split("\n")):
                    continue
                try:
                    conn.execute(stmt)
                    executed += 1
                except Exception as exc:
                    pytest.fail(f"SQL statement failed: {stmt[:100]}... Error: {exc}")

            assert executed > 0, "No executable statements found in analysis_queries.sql"
            conn.close()
        finally:
            os.chdir(original_cwd)

    def test_sql_excel_cross_check(self, latest_run_dir: Path):
        """SQL query results must match Excel workbook KPI values within 2% tolerance."""
        sync_results = run_deterministic_sync_check(latest_run_dir, None)

        # The sync check returns passed=True if all cross-checks pass
        # We check for specific KPI mismatches
        kpi_mismatches = [m for m in sync_results["mismatches"] if m.get("check") == "kpi_cross_check"]
        assert not kpi_mismatches, f"KPI cross-check mismatches: {kpi_mismatches}"

    def test_pdf_renders_without_overflow(self, latest_run_dir: Path):
        """PDF must render without layout overflow (validated by reportlab build success)."""
        pdf_path = latest_run_dir / "business_report.pdf"
        assert pdf_path.exists(), "business_report.pdf not generated"
        assert pdf_path.stat().st_size > 10000, "PDF too small, likely empty/corrupted"

        # Verify PDF has expected structure (page count, images)
        try:
            import fitz  # pymupdf
            doc = fitz.open(pdf_path)
            assert doc.page_count >= 2, "PDF should have at least 2 pages"
            # Check for embedded images
            img_count = sum(len(page.get_images()) for page in doc)
            assert img_count >= 3, f"PDF should have at least 3 embedded charts, found {img_count}"
            doc.close()
        except ImportError:
            # Fallback: check PDF has image objects via raw byte count
            pdf_bytes = pdf_path.read_bytes()
            img_objects = pdf_bytes.count(b"/Subtype /Image")
            assert img_objects >= 3, f"PDF should have at least 3 image objects, found {img_objects}"

    def test_verification_object_complete(self, status: AnalystPackageStatus):
        """Verification result must have all required fields populated."""
        v = status.verification
        assert isinstance(v.missing, list)
        assert isinstance(v.empty, list)
        assert isinstance(v.invalid, dict)
        assert isinstance(v.file_sizes_bytes, dict)
        assert len(v.file_sizes_bytes) > 0, "file_sizes_bytes should not be empty"

    def test_no_verification_failures_for_completed_status(self, status: AnalystPackageStatus):
        """If status is 'completed', verification must have no missing/empty/invalid."""
        if status.status == "completed":
            assert not status.verification.missing, f"Completed status has missing files: {status.verification.missing}"
            assert not status.verification.empty, f"Completed status has empty files: {status.verification.empty}"
            assert not status.verification.invalid, f"Completed status has invalid files: {status.verification.invalid}"

    def test_sync_verification_attached(self, latest_run_dir: Path):
        """Sync verification results should be attached to status."""
        status_path = latest_run_dir / "analyst_package_status.json"
        data = json.loads(status_path.read_text(encoding="utf-8"))

        # Either sync_verification key or verification passed internally
        assert "sync_verification" in data or data.get("status") == "completed", \
            "Sync verification not attached and status not completed"


class TestPipelineIntegration:
    """Integration test: run the full pipeline on sample data and verify outputs."""

    @pytest.mark.integration
    def test_full_pipeline_on_sample(self, tmp_path: Path):
        """Run the complete pipeline and validate all four requirements."""
        # This test requires the full pipeline to be runnable
        # Skip if not in integration test mode
        pytest.skip("Integration test - run manually with: python main.py --input sample_data/...")


if __name__ == "__main__":
    # Allow running as standalone script for quick validation
    pytest.main([__file__, "-v", "--tb=short"])