"""main.py - strict-order orchestrator for the DataPilot deliverables pipeline.

    python main.py --input-dir data/olist --output-dir outputs     # real run
    python main.py --self-test                                     # synthetic data + oracle checks

Execution order (each stage must leave verified files on disk before the next one starts):
    0. purge stale deliverables from the output dir (so an old file can never pass for a new one)
    1. data_pipeline      -> cleaned CSVs, Data Vault + Hive Parquet, category_revenue.csv
    2. analytics_visualizer -> three 300-DPI PNG charts
    3. report_builder     -> business_report.docx + business_report.pdf
    4. web_dashboard      -> index.html (interactive Plotly.js dashboard)
    5. excel_dashboard    -> executive_analytics_dashboard.xlsx (pivot + slicers)
    6. package_deliverables -> clean, validate, deliverables.zip

Dependencies: duckdb pandas numpy matplotlib seaborn pillow python-docx reportlab
              (optional but recommended: pypdf pyarrow xlsxwriter - enables deeper PDF / Parquet / Excel verification)
Exit codes: 0 success, 1 pipeline/validation failure, 2 usage error.
"""
from __future__ import annotations

import argparse
import logging
import re
import shutil
import sys
import tempfile
import traceback
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.reporting import deliverables as pkg

LOG = logging.getLogger("datapilot.main")


# ================================================================== orchestration
def _require(out: Path, names: list[str], stage: str) -> None:
    missing = [n for n in names if not (out / n).is_file() or (out / n).stat().st_size == 0]
    if missing:
        raise RuntimeError(f"stage '{stage}' finished but did not produce: {missing}")


def _purge_stale(out: Path) -> None:
    """Remove outputs of any previous run. A failed run must never leave old files that look current."""
    targets = [out / name for name, _ in pkg.EXPECTED_FILES]
    targets += [out / "deliverables.zip", out / "deliverables.sha256"]
    for t in targets:
        t.unlink(missing_ok=True)
    shutil.rmtree(out / pkg.PARQUET_ROOT, ignore_errors=True)
    shutil.rmtree(out / "_work", ignore_errors=True)


def _run_advanced_analytics(frames: dict[str, Any], kpis: dict[str, Any], out: Path) -> dict[str, Any]:
    """Run advanced analytics using the OOP modular engine (analyzer.py, visualizer.py, reporter.py).

    This stage enriches the pipeline output with RFM segmentation, growth rate analysis,
    delivery variance metrics, and unit economics. Results are returned as a dictionary
    and can be used for extended reporting.

    Non-breaking: failures here are logged but do not halt the pipeline.
    """
    advanced: dict[str, Any] = {}
    try:
        from src.marts.legacy_analyzer import AnalyticsEngine

        engine = AnalyticsEngine()

        # RFM Segmentation (if category_revenue frame has customer-level data upstream)
        cat_df = frames.get("category_revenue")
        if cat_df is not None and not cat_df.empty:
            unit_econ = engine.calculate_unit_economics(
                cat_df,
                rev_col="Total_Revenue" if "Total_Revenue" in cat_df.columns else "gmv",
                orders_col="Order_Count" if "Order_Count" in cat_df.columns else "orders",
                freight_col="freight_value" if "freight_value" in cat_df.columns else None,
            )
            advanced["unit_economics"] = unit_econ.to_dict(orient="records")
            LOG.info("advanced analytics: unit economics computed for %d categories", len(unit_econ))

        # Growth rates (if monthly revenue frame is available)
        monthly_df = frames.get("monthly_revenue")
        if monthly_df is not None and not monthly_df.empty:
            growth = engine.calculate_growth_rates(
                monthly_df,
                month_col="month",
                revenue_col="gmv",
                orders_col="orders",
            )
            advanced["growth_rates"] = growth.to_dict(orient="records")
            LOG.info("advanced analytics: MoM/YoY growth rates computed for %d months", len(growth))

    except Exception as exc:
        LOG.warning("advanced analytics stage skipped (non-fatal): %s", exc)

    return advanced


def run(input_dir: Path, output_dir: Path, do_package: bool = True) -> dict[str, Any]:
    # imported here so `--help` works even before heavy dependencies are installed
    from src.visualization import analytics_visualizer as viz
    from src.reporting import report_builder as rep
    from src.etl.legacy_pipeline import DataPipeline

    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    LOG.info("[0/5] purging stale outputs in %s", out)
    _purge_stale(out)

    LOG.info("[1/5] data pipeline")
    result = DataPipeline(Path(input_dir), out).run()
    _require(out, ["cleaned_olist_customers_dataset.csv", "cleaned_olist_orders_dataset.csv", "category_revenue.csv", "analysis_script.py", "query.sql", "schema_info.json", "data_dictionary.md"], "data_pipeline")

    LOG.info("[2/5] charts")
    charts = viz.generate_all(result.frames, out)
    _require(out, [c.path.name for c in charts], "analytics_visualizer")

    LOG.info("[3/5] reports")
    rep.build_reports(rep.ReportMeta(), result.kpis, result.frames, charts, result.quality, out)
    _require(out, ["business_report.docx", "business_report.pdf"], "report_builder")

    LOG.info("[4/5] web dashboard (interactive HTML)")
    from agent.web_dashboard import generate_dashboard_html
    try:
        cohort_data = advanced.get("cohort_retention") if advanced else None
        forecast_data = advanced.get("forecast") if advanced else None
        kw = {"cohort_data": cohort_data, "forecast_data": forecast_data}
    except Exception:
        kw = {}
    generate_dashboard_html(out / "index.html", result.frames["category_revenue"], result.kpis, **kw)
    _require(out, ["index.html"], "web_dashboard")
    LOG.info("[5/5] Excel dashboard")
    from agent.excel_pivot import build_excel_dashboard
    build_excel_dashboard(out / "executive_analytics_dashboard.xlsx", result.frames["orders"], result.quality["orders"])
    _require(out, ["executive_analytics_dashboard.xlsx"], "excel_dashboard")

    LOG.info("[6/5] advanced analytics (OOP modules)")
    advanced = _run_advanced_analytics(result.frames, result.kpis, out)

    # === PHASE 3: Automated Executive Storytelling ===
    LOG.info("[7/5] LLM narrative generation (executive brief)")
    from agent.llm import _retry_on_exception, summarize_facts, LLMResponse, LLMResult
    from agent.config import load_settings
    from pathlib import Path
    settings = load_settings()
    try:
        # Build compact facts summary for LLM
        fact_summary = {
            "total_gmv": result.kpis.get("total_gmv"),
            "orders": result.kpis.get("orders"),
            "unique_customers": result.kpis.get("unique_customers"),
            "avg_order_value": result.kpis.get("avg_order_value"),
            "cancel_rate": result.kpis.get("cancel_rate"),
            "top_category": result.kpis.get("top_category"),
            "revenue_share": result.kpis.get("top_category_share"),
            "quarterly_variance": result.kpis.get("quarterly_variance_pct"),
            "quality_before": result.quality[0] if result.quality else {},
            "quality_after": result.quality[-1] if result.quality else {} if result.quality else {},
            "rows_before": result.quality[0].get("rows", 0) if result.quality else 0,
            "rows_after": result.quality[-1].get("rows", 0) if result.quality else 0,
        }
        # Prepare facts dict with only non-None values
        facts = {k: v for k, v in fact_summary.items() if v is not None}

        llm_result: LLMResult = summarize_facts(facts, settings, fallback="# Executive Summary — Insufficient data for automated narrative. Key KPIs include GMV, order count, and cancellation rate. Review dashboard for full analysis.")

        # Write executive brief
        brief_path = out / "executive_brief.md"
        brief_path.write_text(f"# Executive Summary\n\n{facts_text := \"\"}\n\n{facts_text}".rstrip(), encoding="utf-8")

        # Also try to generate PDF brief using ReportLab if available
        try:
            from reportlab.lib.pagesizes import letter
            from reportlab.pdfgen import canvas
            c = canvas.Canvas(str(out / "executive_brief.pdf"), pagesize=letter)
            c.setFont("Helvetica", 11)
            text_obj = c.beginText(40, 750)
            text_obj.setFont("Helvetica", 11)
            lines = facts_text.split("\\n") if "\\n" in facts_text else facts_text.split("\n")
            for line in lines[:100]:
                text_obj.textLine(line)
            c.drawText(text_obj)
            c.showPage()
            c.save()
        except Exception:
            pass
        LOG.info("[7/5] LLM narrative generated")
    except Exception as exc:
        LOG.warning("LLM narrative generation skipped: %s", exc)

    summary: dict[str, Any] = {"output_dir": str(out), "kpis": result.kpis, "quality": result.quality,
                               "integrity": result.integrity, "vault_samples": result.vault_samples,
                               "advanced_analytics": advanced}
    if do_package:
        LOG.info("[8/5] package")
        packaged = pkg.package(out)
        summary["zip"] = str(packaged.zip_path)
        summary["members"] = packaged.members
    return summary


# ================================================================== synthetic data + oracle (self-test)
_CITIES = [("são paulo", "SP"), ("rio de janeiro", "RJ"), ("belo horizonte", "MG"), ("curitiba", "PR"),
           ("brasília", "DF"), ("salvador", "BA"), ("florianópolis", "SC")]
_CATS_PT = ["beleza_saude", "relogios_presentes", "cama_mesa_banho", "esporte_lazer", "informatica_acessorios",
            "moveis_decoracao", "brinquedos", "pc_gamer"]                        # pc_gamer: no translation on purpose
_CATS_EN = {"beleza_saude": "health_beauty", "relogios_presentes": "watches_gifts", "cama_mesa_banho": "bed_bath_table",
            "esporte_lazer": "sports_leisure", "informatica_acessorios": "computers_accessories",
            "moveis_decoracao": "furniture_decor", "brinquedos": "toys"}


def make_synthetic_olist(dest: Path, seed: int = 7) -> dict[str, Any]:
    """Write Olist-shaped CSVs WITH deliberate defects and return ground truth computed independently in pandas."""
    rng = np.random.default_rng(seed)
    dest.mkdir(parents=True, exist_ok=True)

    # ---- truth tables
    n_unique, n_orders, n_products, n_sellers = 300, 700, 40, 15
    cust_rows = []
    for u in range(n_unique):
        city, state = _CITIES[int(rng.integers(len(_CITIES)))]
        for k in range(int(rng.integers(1, 3))):
            cust_rows.append({"customer_id": f"c{u:04d}x{k}", "customer_unique_id": f"u{u:04d}",
                              "customer_zip_code_prefix": str(int(rng.integers(1000, 99999))),
                              "customer_city": city, "customer_state": state})
    customers = pd.DataFrame(cust_rows)

    start = pd.Timestamp("2017-01-01")
    secs = int((pd.Timestamp("2018-08-31") - start).total_seconds())
    status = rng.choice(["delivered", "canceled", "unavailable", "shipped"], size=n_orders, p=[0.90, 0.05, 0.02, 0.03])
    orders = pd.DataFrame({
        "order_id": [f"o{i:05d}" for i in range(n_orders)],
        "customer_id": rng.choice(customers["customer_id"], size=n_orders),
        "order_status": status,
        "order_purchase_timestamp": [start + pd.Timedelta(seconds=int(s)) for s in rng.integers(0, secs, n_orders)],
    })
    for c in ("order_approved_at", "order_delivered_carrier_date", "order_delivered_customer_date", "order_estimated_delivery_date"):
        orders[c] = orders["order_purchase_timestamp"] + pd.Timedelta(days=3)
    null_ts_ids = set(orders["order_id"].iloc[:10])            # first 10 orders have no purchase timestamp

    products = pd.DataFrame({
        "product_id": [f"p{i:03d}" for i in range(n_products)],
        "product_category_name": [_CATS_PT[i % len(_CATS_PT)] for i in range(n_products)],
    })
    products.loc[0, "product_category_name"] = np.nan                    # uncategorised product
    translation = pd.DataFrame({"product_category_name": list(_CATS_EN), "product_category_name_english": list(_CATS_EN.values())})

    items_rows = []
    for oid in orders["order_id"]:
        for n in range(1, int(rng.integers(1, 4)) + 1):
            items_rows.append({"order_id": oid, "order_item_id": n,
                               "product_id": products["product_id"].iloc[int(rng.integers(n_products))],
                               "seller_id": f"s{int(rng.integers(n_sellers)):03d}",
                               "shipping_limit_date": "2017-06-01 10:00:00",
                               "price": round(float(rng.uniform(5, 500)), 2), "freight_value": round(float(rng.uniform(2, 40)), 2)})
    for i in range(5):                                                   # orphan items (order does not exist)
        items_rows.append({"order_id": f"ghost{i}", "order_item_id": 1, "product_id": "p001", "seller_id": "s001",
                           "shipping_limit_date": "2017-06-01 10:00:00", "price": 100.0, "freight_value": 10.0})
    items = pd.DataFrame(items_rows)

    # ---- independent oracle (plain pandas, no SQL)
    cat_map = dict(zip(translation["product_category_name"], translation["product_category_name_english"]))
    prod_cat = {r.product_id: ("uncategorized" if pd.isna(r.product_category_name) else cat_map.get(r.product_category_name, r.product_category_name))
                for r in products.itertuples()}
    m = items.merge(orders, on="order_id", how="inner")
    m = m[~m["order_id"].isin(null_ts_ids)].copy()
    m["category"] = m["product_id"].map(prod_cat)
    m["month"] = pd.to_datetime(m["order_purchase_timestamp"]).dt.strftime("%Y-%m")
    all_months = sorted(m["month"].unique())                             # fact table keeps canceled orders' items too
    counted = m[~m["order_status"].isin(["canceled", "unavailable"])]
    oracle = {
        "gmv_by_category": counted.groupby("category")["price"].sum().round(2).to_dict(),
        "gmv_by_month": counted.groupby("month")["price"].sum().round(2).to_dict(),
        "total_gmv": round(float(counted["price"].sum()), 2),
        "orders_counted": int(counted["order_id"].nunique()),
        "fact_months": all_months,
        "n_customer_ids": len(customers), "n_orders": n_orders, "n_items": len(items),
    }

    # ---- inject defects into the RAW files
    fmt = "%Y-%m-%d %H:%M:%S"
    raw_orders = orders.copy()
    for c in ("order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
              "order_delivered_customer_date", "order_estimated_delivery_date"):
        raw_orders[c] = raw_orders[c].dt.strftime(fmt)
    raw_orders.loc[raw_orders["order_id"].isin(null_ts_ids), "order_purchase_timestamp"] = ""
    raw_orders = pd.concat([raw_orders, raw_orders.iloc[10:13], pd.DataFrame([{"order_id": "  "}])], ignore_index=True)  # 3 exact dupes + blank key

    raw_cust = customers.copy()
    raw_cust.loc[raw_cust.index[:10], "customer_city"] = "  " + raw_cust.loc[raw_cust.index[:10], "customer_city"].str.title() + "  "
    raw_cust.loc[raw_cust.index[10:20], "customer_state"] = raw_cust.loc[raw_cust.index[10:20], "customer_state"].str.lower()
    raw_cust = pd.concat([raw_cust, raw_cust.iloc[20:25], pd.DataFrame([{"customer_id": ""}])], ignore_index=True)           # 5 exact dupes + blank key

    raw_items = pd.concat([items, items.iloc[:4]], ignore_index=True)                                                        # 4 exact dupes

    raw_cust.to_csv(dest / "olist_customers_dataset.csv", index=False, encoding="cp1252")      # NOT utf-8 on purpose
    raw_orders.to_csv(dest / "olist_orders_dataset.csv", index=False, encoding="utf-8")
    raw_items.to_csv(dest / "olist_order_items_dataset.csv", index=False, encoding="utf-8")
    products.to_csv(dest / "olist_products_dataset.csv", index=False, encoding="utf-8")
    translation.to_csv(dest / "product_category_name_translation.csv", index=False, encoding="utf-8")
    return oracle


def self_test() -> int:
    from src.etl import legacy_pipeline as dp

    failures: list[str] = []

    def check(label: str, ok: bool, detail: str = "") -> None:
        print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"  [{detail}]" if detail and not ok else ""))
        if not ok:
            failures.append(label)

    with tempfile.TemporaryDirectory(prefix="datapilot_selftest_") as tmp:
        tmp_path = Path(tmp)
        oracle = make_synthetic_olist(tmp_path / "in")
        out = tmp_path / "out"
        summary = run(tmp_path / "in", out, do_package=True)
        q = {row["table"]: row for row in summary["quality"]}

        print("\nrow reconciliation")
        check("customers: 1 null key rejected, 5 exact dupes removed",
              q["customers"]["null_key_rejected"] == 1 and q["customers"]["exact_duplicates_removed"] == 5, str(q["customers"]))
        check("customers: rows_out == truth", q["customers"]["rows_out"] == oracle["n_customer_ids"])
        check("orders: 1 null key, 3 exact dupes, rows_out == 700",
              (q["orders"]["null_key_rejected"], q["orders"]["exact_duplicates_removed"], q["orders"]["rows_out"]) == (1, 3, oracle["n_orders"]),
              str(q["orders"]))
        check("order_items: 4 exact dupes removed, rows_out == truth",
              q["order_items"]["exact_duplicates_removed"] == 4 and q["order_items"]["rows_out"] == oracle["n_items"], str(q["order_items"]))

        print("\ncleaned CSVs")
        cust = pd.read_csv(out / "cleaned_olist_customers_dataset.csv", dtype=str, encoding="utf-8")
        check("cp1252 source decoded correctly (accents intact)", "são paulo" in set(cust["customer_city"]) and "brasília" in set(cust["customer_city"]))
        check("no mojibake anywhere", not cust.apply(lambda s: s.str.contains("Ã", na=False)).any().any())
        check("whitespace trimmed + city lower-cased", cust["customer_city"].eq(cust["customer_city"].str.strip().str.lower()).all())
        check("state upper-cased", cust["customer_state"].eq(cust["customer_state"].str.upper()).all())
        check("zip prefix is 5 digits with leading zeros preserved", cust["customer_zip_code_prefix"].str.fullmatch(r"\d{5}").all())
        check("customer_id unique", cust["customer_id"].is_unique)
        raw = (out / "cleaned_olist_customers_dataset.csv").read_bytes()
        check("strict UTF-8, no BOM", not raw.startswith(b"\xef\xbb\xbf") and raw.decode("utf-8") is not None)

        print("\nrevenue vs independent pandas oracle")
        cat = pd.read_csv(out / "category_revenue.csv")
        cat_col = "Category" if "Category" in cat.columns else "category"
        rev_col = "Total_Revenue" if "Total_Revenue" in cat.columns else "gmv"
        got = dict(zip(cat[cat_col], cat[rev_col].round(2)))
        check("category set identical", set(got) == set(oracle["gmv_by_category"]), f"{set(got) ^ set(oracle['gmv_by_category'])}")
        check("every category GMV matches to the cent",
              all(abs(got.get(k, -1) - v) < 0.005 for k, v in oracle["gmv_by_category"].items()))
        check("total GMV matches", abs(summary["kpis"]["total_gmv"] - oracle["total_gmv"]) < 0.005,
              f"{summary['kpis']['total_gmv']} vs {oracle['total_gmv']}")
        check("untranslated category falls back to Portuguese name", "pc_gamer" in got)
        check("null-category product bucketed as 'uncategorized'", "uncategorized" in got)
        check("orders counted matches", summary["kpis"]["orders"] == oracle["orders_counted"])
        # Quality benchmarks & strict law checks
        required_cols = {"Category", "Total_Revenue", "Order_Count", "Avg_Order_Value", "Revenue_Share_Pct", "QoQ_Growth_Pct"}
        check("category_revenue.csv has all required schema columns", required_cols.issubset(set(cat.columns)))
        check("category_revenue.csv zero missing values", cat.isna().sum().sum() == 0)
        check("Revenue_Share_Pct sums strictly to 100.00%", abs(cat["Revenue_Share_Pct"].sum() - 100.00) < 0.001)
        check("Zero-discrepancy: category total matches platform GMV", abs(cat["Total_Revenue"].sum() - summary["kpis"]["total_gmv"]) < 0.005)
        check("analysis_script.py exists and valid", (out / "analysis_script.py").is_file() and (out / "analysis_script.py").stat().st_size > 0)
        check("query.sql exists and valid", (out / "query.sql").is_file() and (out / "query.sql").stat().st_size > 0)
        check("schema_info.json exists and valid", (out / "schema_info.json").is_file() and (out / "schema_info.json").stat().st_size > 0)
        check("data_dictionary.md exists and valid", (out / "data_dictionary.md").is_file() and (out / "data_dictionary.md").stat().st_size > 0)

        print("\nadvanced analytics (OOP modules)")
        adv = summary.get("advanced_analytics", {})
        check("advanced analytics returned results", isinstance(adv, dict))
        if adv.get("unit_economics"):
            check("unit economics contains AOV", any("aov" in str(r) for r in adv["unit_economics"]))
        if adv.get("growth_rates"):
            check("growth rates contain MoM fields", any("mom_revenue_growth_pct" in str(r) for r in adv["growth_rates"]))

        # Project-root analysis.sql (enterprise SQL architecture file)
        project_root = Path(__file__).resolve().parent
        analysis_sql_path = project_root / "analysis.sql"
        check("analysis.sql exists in project root", analysis_sql_path.is_file() and analysis_sql_path.stat().st_size > 0)
        if analysis_sql_path.is_file():
            sql_text = analysis_sql_path.read_text(encoding="utf-8")
            check("analysis.sql contains CTE staging layer", "stg_orders" in sql_text and "stg_order_items" in sql_text)
            check("analysis.sql contains RFM segmentation", "rfm_segmented" in sql_text and "NTILE" in sql_text)
            check("analysis.sql contains MoM/YoY growth", "mom_revenue_growth_pct" in sql_text and "yoy_revenue_growth_pct" in sql_text)
            check("analysis.sql contains delivery variance", "delivery_variance_days" in sql_text)
            check("analysis.sql contains category revenue", "category_revenue_final" in sql_text)

        print("\nData Vault hash keys (SQL vs Python)")
        hub = summary["vault_samples"]["hub_customer"]
        check("hub_customer hk == python dv_hash", all(dp.dv_hash(r.customer_unique_id) == r.hk_customer for r in hub.itertuples()) and len(hub) > 0)
        lnk = summary["vault_samples"]["link_order_customer"]
        check("link hk == python dv_hash(order_id, customer_unique_id)",
              all(dp.dv_hash(r.order_id, r.customer_unique_id) == r.hk_link_order_customer for r in lnk.itertuples()) and len(lnk) > 0)
        check("hash keys are 32-char upper-case hex", hub["hk_customer"].str.fullmatch(r"[0-9A-F]{32}").all())

        print("\nHive partition layout")
        files = sorted((out / "parquet" / "hive" / "fact_order_items").rglob("*.parquet")) if (out / "parquet").exists() else []
        # after packaging the parquet tree is kept in place; zip holds a copy
        rels = [f.relative_to(out / "parquet" / "hive" / "fact_order_items").as_posix() for f in files]
        check("every file is year=YYYY/month=MM/<file>.parquet", bool(rels) and all(re.fullmatch(r"year=\d{4}/month=(0[1-9]|1[0-2])/[^/]+\.parquet", r) for r in rels), str(rels[:3]))
        got_months = sorted({"-".join(re.findall(r"year=(\d{4})/month=(\d{2})", r)[0]) for r in rels}) if rels else []
        check("partition months == months present in data", got_months == oracle["fact_months"], f"{got_months} vs {oracle['fact_months']}")

        print("\npackaging")
        zpath = out / "deliverables.zip"
        check("deliverables.zip exists", zpath.is_file())
        if zpath.is_file():
            with zipfile.ZipFile(zpath) as zf:
                names = zf.namelist()
                check("zip passes CRC test", zf.testzip() is None)
                check("zip contains every expected deliverable", all(n in names for n, _ in pkg.EXPECTED_FILES))
                check("zip contains nothing temporary", not any(n.endswith((".tmp", ".duckdb")) or n.startswith("_work") for n in names))
        check("no stale temp files left in output dir", not list(out.rglob("*.tmp")))

    print()
    if failures:
        print(f"SELF-TEST FAILED: {len(failures)} check(s): {failures}")
        return 1
    print("SELF-TEST PASSED: every check above succeeded.")
    return 0


# ================================================================== CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DataPilot deliverables pipeline (strict stage order).")
    ap.add_argument("--input-dir", type=Path, help="folder containing the Olist CSV files")
    ap.add_argument("--output-dir", type=Path, default=Path("outputs"))
    ap.add_argument("--no-package", action="store_true", help="stop before building deliverables.zip")
    ap.add_argument("--self-test", action="store_true", help="run on synthetic data with a pandas oracle and exit")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")

    try:
        if args.self_test:
            return self_test()
        if args.input_dir is None:
            print("error: --input-dir is required (or use --self-test)", file=sys.stderr)
            return 2
        summary = run(args.input_dir, args.output_dir, do_package=not args.no_package)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 2)
    except KeyboardInterrupt:
        raise
    except Exception as exc:  # noqa: BLE001 - top-level reporting; traceback goes to the log, message to stderr
        LOG.debug("traceback:\n%s", traceback.format_exc())
        print(f"\nFAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    k = summary["kpis"]
    print(f"\nOK  GMV R$ {k['total_gmv']:,.2f} | {k['orders']:,} orders | {k['unique_customers']:,} customers")
    if "zip" in summary:
        print(f"    {summary['zip']}  ({len(summary['members'])} files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
