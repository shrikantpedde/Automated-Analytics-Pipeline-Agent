from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import pandas as pd

class DataQualityAuditor:
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.audit_results: dict[str, Any] = {
            "total_records_ingested": 0,
            "records_passed": 0,
            "records_quarantined": 0,
            "quality_score_pct": 100.0,
            "checks": []
        }

    def run_checks(self, df: pd.DataFrame, table_name: str = "dataset") -> dict[str, Any]:
        total = len(df)
        self.audit_results["total_records_ingested"] += total

        checks = []
        # Null constraint check
        null_counts = df.isna().sum().to_dict()
        total_missing = sum(null_counts.values())
        total_cells = max(1, df.shape[0] * df.shape[1])
        missing_pct = (total_missing / total_cells) * 100

        checks.append({
            "check_name": "Null Constraint & Missingness",
            "status": "PASS" if missing_pct < 20 else "WARNING",
            "details": f"Missing cells: {total_missing:,} ({missing_pct:.2f}%)"
        })

        # Duplicate check
        dupes = int(df.duplicated().sum())
        checks.append({
            "check_name": "Duplicate Detection",
            "status": "PASS" if dupes == 0 else "WARNING",
            "details": f"Found {dupes:,} exact duplicate rows"
        })

        # Range / Outlier check for numeric columns (distribution-aware for skewed vs symmetric data)
        import math as _math
        numeric_cols = df.select_dtypes(include="number").columns
        for col in numeric_cols:
            s = pd.to_numeric(df[col], errors="coerce").replace([float("inf"), float("-inf")], pd.NA).dropna()
            if len(s) == 0:
                continue
            q25, q75 = float(s.quantile(0.25)), float(s.quantile(0.75))
            iqr = q75 - q25
            skew = float(s.skew()) if len(s) >= 8 and s.nunique() > 2 else 0.0
            if not _math.isfinite(skew):
                skew = 0.0
            s_min = float(s.min())
            if skew > 1.0 and s_min >= 0.0 and len(s) >= 8:
                log_s = (s + 1.0).map(_math.log)
                log_med = float(log_s.median())
                log_mad = float((log_s - log_med).abs().median())
                p995 = float(s.quantile(0.995))
                if log_mad > 0.0:
                    upper = max(p995, _math.expm1(min(700.0, log_med + 3.5 * log_mad / 0.6745)))
                else:
                    upper = p995
                outliers = int((s > upper).sum())
                method = f"upper-tail log-MAD / P99.5 (skewness {skew:.2f})"
                bounds_note = f"upper={upper:,.2f}, zero lower-bound flags"
            elif abs(skew) > 1.0 and len(s) >= 8:
                med = float(s.median())
                mad = float((s - med).abs().median())
                if mad > 0.0:
                    half = 3.5 * mad / 0.6745
                    lower, upper = med - half, med + half
                else:
                    lower, upper = float(s.quantile(0.005)), float(s.quantile(0.995))
                outliers = int(((s < lower) | (s > upper)).sum())
                method = f"MAD 3.5 (skewness {skew:.2f})"
                bounds_note = f"bounds=[{lower:,.2f}, {upper:,.2f}]"
            else:
                lower, upper = q25 - 1.5 * iqr, q75 + 1.5 * iqr
                outliers = int(((s < lower) | (s > upper)).sum())
                method = "IQR 1.5x"
                bounds_note = f"bounds=[{lower:,.2f}, {upper:,.2f}]"
            flag_rate_pct = round(outliers * 100.0 / len(s), 3)
            if outliers > 0:
                checks.append({
                    "check_name": f"Outlier Check: {col}",
                    "status": "INFO",
                    "method": method,
                    "skewness": round(skew, 3),
                    "flagged_count": outliers,
                    "flag_rate_pct": flag_rate_pct,
                    "details": f"Flagged {outliers:,} ({flag_rate_pct:.2f}%) via {method} ({bounds_note})",
                })

        passed = total - dupes
        self.audit_results["records_passed"] += passed
        self.audit_results["records_quarantined"] += dupes
        self.audit_results["quality_score_pct"] = round((passed / total) * 100, 2) if total > 0 else 0.0
        self.audit_results["checks"].extend(checks)

        # Write reports
        json_path = self.run_dir / "data_quality_report.json"
        json_path.write_text(json.dumps(self.audit_results, indent=2), encoding="utf-8")

        html_path = self.run_dir / "data_quality_report.html"
        html_content = self._generate_html(table_name)
        html_path.write_text(html_content, encoding="utf-8")

        return self.audit_results

    def _generate_html(self, table_name: str) -> str:
        checks_html = "".join(
            f"<tr><td>{c['check_name']}</td><td><span class='badge {c['status']}'>{c['status']}</span></td><td>{c['details']}</td></tr>"
            for c in self.audit_results["checks"]
        )
        return f"""<!DOCTYPE html>
<html>
<head>
<title>Data Quality Audit Report - {table_name}</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 20px; color: #333; }}
h1 {{ color: #1E3A8A; }}
.summary {{ background: #F3F4F6; padding: 15px; border-radius: 8px; margin-bottom: 20px; }}
table {{ width: 100%; border-collapse: collapse; margin-top: 10px; }}
th, td {{ padding: 10px; border: 1px solid #D1D5DB; text-align: left; }}
th {{ background: #1E3A8A; color: white; }}
.badge {{ padding: 4px 8px; border-radius: 4px; font-weight: bold; font-size: 12px; }}
.PASS {{ background: #D1FAE5; color: #065F46; }}
.WARNING {{ background: #FEF3C7; color: #92400E; }}
.INFO {{ background: #E0E7FF; color: #3730A3; }}
</style>
</head>
<body>
<h1>Data Quality & Audit Report</h1>
<div class="summary">
    <p><b>Table Name:</b> {table_name}</p>
    <p><b>Total Records Ingested:</b> {self.audit_results['total_records_ingested']:,}</p>
    <p><b>Records Passed:</b> {self.audit_results['records_passed']:,}</p>
    <p><b>Records Quarantined:</b> {self.audit_results['records_quarantined']:,}</p>
    <p><b>Quality Score:</b> {self.audit_results['quality_score_pct']}%</p>
</div>
<h2>Validation Checks</h2>
<table>
<tr><th>Check Name</th><th>Status</th><th>Details</th></tr>
{checks_html}
</table>
</body>
</html>
"""
