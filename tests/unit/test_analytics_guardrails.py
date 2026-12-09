import pandas as pd
import duckdb

from agent.analyst_package.context import PackageContext
from agent.analyst_package.dashboard_html import build_cube as build_html_cube
from agent.analyst_package.engine import Fields, analyze, build_timeseries
from agent.analyst_package.excel_dashboard import build_cube as build_excel_cube
from src.analytics_guardrails import classify_column_role, detect_boundary_cutoffs, is_derived_pair
from src.cleaning import detect_iqr_outliers


def test_semantic_column_roles_protect_text_geo_ratings_and_status():
    assert classify_column_role("review_comment_message") == "free_text"
    assert classify_column_role("geolocation_lat") == "geolocation_coordinate"
    assert classify_column_role("customer_zip_code_prefix") == "geographic_identifier"
    assert classify_column_role("review_score") == "bounded_ordinal"
    assert classify_column_role("order_status", ["delivered", "canceled", "pending"]) == "lifecycle_status"
    assert classify_column_role("customer_state", ["SP", "RJ", "MG"]) == "geography"


def test_boundary_volume_cutoffs_mark_both_edges():
    flags, reasons = detect_boundary_cutoffs(
        ["2024-01", "2024-02", "2024-03", "2024-04", "2024-05"],
        [1, 100, 100, 100, 1],
    )
    assert flags == [True, False, False, False, True]
    assert all("below 20%" in reasons[index] for index in (0, 4))


def test_derived_delivery_measures_are_excluded_from_experiment_suggestions():
    assert is_derived_pair("delivery_delay_days", "delivery_days")[0]
    assert is_derived_pair("delivery_delay_days", "estimated_delivery_days")[0]
    assert is_derived_pair("revenue", "order_count", 0.999)[0]


def test_timeseries_marks_low_volume_boundary_and_excludes_growth():
    dates = pd.date_range("2024-01-01", periods=7, freq="MS")
    rows = []
    for index, date in enumerate(dates):
        count = 1 if index == len(dates) - 1 else 10
        rows.extend({"order_id": f"{index}-{row}", "order_date": date, "revenue": 100.0} for row in range(count))
    result = build_timeseries(pd.DataFrame(rows), Fields(metric="revenue", date="order_date", order="order_id"))
    series = result["series"]
    assert bool(series.iloc[-1]["excluded_from_growth"])
    assert pd.isna(series.iloc[-1]["mom_pct"])
    assert series.iloc[-1]["period_status"] == "Incomplete / Cutoff Period"


def test_lifecycle_status_is_not_a_segment_or_concentration_dimension():
    frame = pd.DataFrame({
        "revenue": [10.0, 15.0, 8.0, 12.0, 9.0, 11.0],
        "order_status": ["delivered", "pending", "canceled", "delivered", "pending", "delivered"],
        "product_category": ["A", "A", "B", "B", "C", "C"],
    })
    analysis = analyze(frame)
    assert all(segment["dim"] != "order_status" for segment in analysis.segments)
    assert any("order_status" in note and "suppressed" in note for note in analysis.notes)
    assert all("order_status" not in item.get("title", "") for item in analysis.recommendations)


def test_interactive_dashboard_exposes_lifecycle_status_as_a_filter_not_a_statistical_segment(tmp_path):
    frame = pd.DataFrame({
        "order_id": [f"o{i}" for i in range(60)],
        "order_date": pd.date_range("2024-01-01", periods=60, freq="D"),
        "revenue": [float(i + 1) for i in range(60)],
        "order_status": ["delivered", "pending", "canceled"] * 20,
        "payment_type": ["card", "cash"] * 30,
        "customer_state": ["SP", "RJ", "MG"] * 20,
        "product_category": ["A", "B", "C"] * 20,
    })
    analysis = analyze(frame)
    analysis.fields.dims = ["order_status", "customer_state", "payment_type", "product_category"]
    context = PackageContext(
        run_dir=tmp_path, run_id="dashboard-test", generated_at="2026-11-12 00:00",
        input_files=[], analysis=analysis, frame=frame, safe_columns=list(frame.columns),
    )

    html_dims = [item["key"] for item in build_html_cube(context)["dims"]]
    excel_dims = [item["label"] for item in build_excel_cube(context)["dims"] if item]
    assert "order_status" in html_dims
    assert all("status" not in item.casefold() for item in excel_dims)
    assert "order_status" not in {analysis.cross.get("d1"), analysis.cross.get("d2")} if analysis.cross else True


def test_outlier_checks_skip_text_and_ids_but_flag_coordinate_and_rating_bounds(tmp_path):
    con = duckdb.connect(":memory:")
    con.execute("""CREATE TABLE sample_data (
        __agent_source_row__ INTEGER, review_comment_message VARCHAR,
        geolocation_lat DOUBLE, review_score DOUBLE, customer_zip_code_prefix INTEGER,
        revenue DOUBLE, order_status VARCHAR
    )""")
    con.executemany("INSERT INTO sample_data VALUES (?, ?, ?, ?, ?, ?, ?)", [
        (1, "123", 0.0, 1.0, 11, 10.0, "delivered"),
        (2, "456", 1.0, 2.0, 12, 11.0, "pending"),
        (3, "789", 2.0, 3.0, 13, 12.0, "canceled"),
        (4, "000", 3.0, 5.0, 14, 13.0, "delivered"),
        (5, "999", 91.0, 6.0, 15, 1000.0, "delivered"),
    ])
    columns = [{"name": name, "type": dtype} for name, dtype in [
        ("review_comment_message", "VARCHAR"), ("geolocation_lat", "DOUBLE"),
        ("review_score", "DOUBLE"), ("customer_zip_code_prefix", "INTEGER"),
        ("revenue", "DOUBLE"), ("order_status", "VARCHAR"),
    ]]
    summary = detect_iqr_outliers(con, {"sample": "sample_data"}, {"sample": {"columns": columns}}, tmp_path / "outliers.csv")
    methods = {item["column"]: item["method"] for item in summary["columns"]}
    assert "review_comment_message" not in methods
    assert "customer_zip_code_prefix" not in methods
    assert methods["geolocation_lat"] == "valid range [-90, 90]"
    assert methods["review_score"] == "bounded ordinal [1, 5]"
    assert "order_status" not in methods
    assert summary["flagged_rows"] >= 3


def test_dynamic_statistical_uniqueness_and_sequence_detection_without_hardcoded_names():
    # Dynamic consecutive integer sequence with >95% uniqueness -> identifier
    seq = list(range(1, 101))
    assert classify_column_role("custom_row_counter", seq, dtype="BIGINT") == "identifier"

    # Aggregated measure with low uniqueness or metric distribution -> numeric_measure
    repeated_counts = [5, 10, 15, 20, 25, 10, 15, 20, 5, 10, 15, 20, 25, 30, 35, 10, 15, 20]
    assert classify_column_role("total_customers", repeated_counts, dtype="INTEGER") == "numeric_measure"

