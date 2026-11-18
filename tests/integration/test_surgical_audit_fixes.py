from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from agent.multi_pipeline import make_clean_table, register_sources


def _line(invoice: str, date: str, stock_code: str, customer: str, price: float) -> dict[str, object]:
    return {
        "Invoice": invoice,
        "Invoice Date": date,
        "Stock Code": stock_code,
        "Customer ID": customer,
        "Quantity": 1,
        "Unit Price": price,
    }


def test_temporal_sheets_union_and_global_dedup_keeps_source_sheet(tmp_path: Path):
    source = tmp_path / "retail.xlsx"
    left = pd.DataFrame([
        _line(f"I-{index:04d}", (pd.Timestamp("2020-12-01") + pd.Timedelta(days=index % 30)).strftime("%Y-%m-%d %H:%M:%S"),
              f"SKU-{index % 18:02d}", f"C-{index % 60:03d}", 10.0 + index % 7)
        for index in range(120)
    ])
    shared = left.iloc[119].to_dict()
    left = pd.concat([left, pd.DataFrame([left.iloc[5].to_dict(), shared])], ignore_index=True)
    right = pd.DataFrame([shared, shared] + [
        _line(f"I-{index:04d}", (pd.Timestamp("2021-01-01") + pd.Timedelta(days=index % 30)).strftime("%Y-%m-%d %H:%M:%S"),
              f"SKU-{index % 18:02d}", f"C-{index % 60:03d}", 12.0 + index % 9)
        for index in range(120, 200)
    ])
    with pd.ExcelWriter(source, engine="openpyxl") as writer:
        left.to_excel(writer, sheet_name="Year 2020-2021", index=False)
        right.to_excel(writer, sheet_name="Year 2021-2022", index=False)

    con = duckdb.connect(":memory:")
    try:
        registry, _metadata, decisions = register_sources(con, [source], tmp_path / "stage", return_metadata=True)
        assert decisions[0]["action"] == "union"
        assert decisions[0]["schema_match"] == 1.0
        raw_table = next(iter(registry.values()))
        assert con.execute(f'SELECT COUNT(*) FROM "{raw_table}"').fetchone()[0] == 204
        assert con.execute(f'SELECT COUNT(DISTINCT "_source_sheet") FROM "{raw_table}"').fetchone()[0] == 2

        result = make_clean_table(con, raw_table, "clean_retail")
        assert result["duplicate_rows_removed"] == 4
        assert result["cross_sheet_duplicate_rows_removed"] == 1
        assert result["within_sheet_duplicate_rows_removed"] == 3
        assert result["cleaned_rows"] == 200
        assert con.execute('SELECT COUNT(*) FROM clean_retail WHERE "_source_sheet" IS NOT NULL').fetchone()[0] == 200
        assert con.execute('SELECT COUNT(*) FROM clean_retail WHERE "Invoice Date" IS NOT NULL').fetchone()[0] == 200
    finally:
        con.close()


def test_special_stock_codes_reconcile_separate_from_merchandise_revenue():
    con = duckdb.connect(":memory:")
    try:
        con.execute('''CREATE TABLE raw_lines (
            "Invoice" VARCHAR, "Invoice Date" VARCHAR, "Stock Code" VARCHAR,
            "Customer ID" VARCHAR, "Quantity" INTEGER, "Unit Price" DOUBLE,
            "__agent_source_row__" BIGINT
        )''')
        codes = ["POST", "DOT", "M", "D", "C2", "S", "BANK CHARGES", "ADJUST", "ADJUST2", "AMAZONFEE", "CRUK", "B", "SAMPLES", "sku-4", "POSTAGE"]
        con.executemany(
            'INSERT INTO raw_lines VALUES (?, ?, ?, ?, ?, ?, ?)',
            [
                (f"I-{index:04d}", f"2024-01-{index % 28 + 1:02d} 10:00:00", code, f"C-{index:04d}", index % 3 + 1, price, index)
                for index, (code, price) in enumerate(
                    [(code, float(code_index + 1)) for code_index, code in enumerate(codes)] * 10,
                    start=1,
                )
            ],
        )
        result = make_clean_table(con, "raw_lines", "clean_lines")
        class_column = result["revenue_class_column"]
        assert class_column == "__agent_revenue_class"
        merchandise, charges, charge_rows, total = con.execute(
            f'''SELECT
                SUM("Quantity" * "Unit Price") FILTER (WHERE "{class_column}" = 'merchandise'),
                SUM("Quantity" * "Unit Price") FILTER (WHERE "{class_column}" = 'non_merchandise_charge'),
                COUNT(*) FILTER (WHERE "{class_column}" = 'non_merchandise_charge'),
                SUM("Quantity" * "Unit Price")
                FROM clean_lines'''
        ).fetchone()
        assert merchandise == 570.0
        assert charges == 1780.0
        assert charge_rows == 130
        assert total == merchandise + charges == 2350.0
    finally:
        con.close()


def test_rfm_infers_invoice_as_transaction_grain():
    from src.marts.rfm_analysis import RFMMart

    frame = pd.DataFrame({
        "Customer ID": [f"C{customer:03d}" for customer in range(100) for _ in range(2)],
        "Invoice": [f"I{customer:03d}-A" if line == 0 else f"I{customer:03d}-B" for customer in range(100) for line in range(2)],
        "InvoiceDate": pd.date_range("2024-01-01", periods=200, freq="D"),
        "revenue": [10.0] * 200,
    })
    semantic = {
        "primary_metric": "revenue",
        "primary_event_timestamp": "InvoiceDate",
        "entity_ids": ["Customer ID"],
        "columns": [{"name": "revenue", "unit": "currency"}],
    }
    verification = {"reportable": True, "metric_name": "revenue", "unit": "currency"}
    definition = {"metric_name": "revenue", "result_unit": "currency", "exact_expression": "SUM(revenue)"}
    result = RFMMart().build_customer_cohort_payload(
        frame, semantic_profile=semantic, metric_verification=verification, metric_definition=definition
    )
    assert result["status"] == "ok"
    assert result["columns"]["transaction_id"] == "Invoice"
    assert result["rfm"]["summary"]["order_count"] == 200
    assert set(result["rfm"]["summary"]["segment_counts"]) == {
        "Champions", "Loyal", "At Risk", "Hibernating", "New/Promising"
    }
