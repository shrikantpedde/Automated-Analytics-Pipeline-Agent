"""Auto-triggered domain-agnostic geospatial, free-text TF-IDF, ledger reconciliation, and temporal anomaly modules."""
from __future__ import annotations

import csv
import json
import logging
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analytics_guardrails import infer_geo_bounding_box

from .config import Settings
from .governance import is_pii_column_name, scrub_pii_text
from .llm_router import complete_prompt_task_sync

logger = logging.getLogger(__name__)

_MULTILINGUAL_STOPWORDS = frozenset({
    # English
    "the", "and", "for", "that", "this", "with", "was", "were", "are", "have", "has", "had",
    "not", "but", "you", "your", "our", "they", "from", "been", "very", "all", "can", "will",
    "just", "about", "there", "when", "out", "what", "which", "who", "how", "more", "some",
    "only", "into", "than", "then", "also", "too", "did", "does", "get", "got", "been",
    # Portuguese (common in Brazilian/LATAM e-commerce datasets like Olist)
    "que", "nao", "não", "para", "com", "uma", "por", "mais", "como", "mas", "foi", "dos",
    "das", "nos", "nas", "seu", "sua", "meu", "minha", "muito", "muita", "pelo", "pela",
    "esta", "está", "este", "isso", "isto", "esse", "essa", "ele", "ela", "eles", "elas",
    "tem", "têm", "ter", "ser", "são", "sao", "ainda", "sem", "até", "ate", "sobre", "tudo",
    "todo", "toda", "bom", "boa", "bem", "dia", "dias", "loja", "produto", "produtos",
})


def _qi(identifier: str) -> str:
    return '"' + str(identifier).replace('"', '""') + '"'


def _table_columns(con: Any, table_name: str) -> list[dict[str, str]]:
    try:
        rows = con.execute(f"DESCRIBE {_qi(table_name)}").fetchall()
    except Exception:
        return []
    return [
        {"name": str(r[0]), "type": str(r[1]).upper()}
        for r in rows
        if r and not str(r[0]).startswith("_")
    ]


# ---------------------------------------------------------------------------
# 1. Geospatial Haversine Enrichment
# ---------------------------------------------------------------------------

def compute_geospatial_haversine(
    con: Any,
    run_dir: Path,
    clean_tables: dict[str, str],
    analysis_table: str,
) -> dict[str, Any]:
    """Compute Haversine distance (km) when paired coords or postal lat/lng lookup exist."""
    result: dict[str, Any] = {"available": False, "rows_computed": 0, "correlations": {}, "bands": [], "insights": []}
    try:
        master_cols = _table_columns(con, analysis_table)
        master_names = [c["name"] for c in master_cols]

        origin_sql = ""
        dest_sql = ""
        source_desc = ""
        geo_box: dict[str, Any] = {
            "country": "Global",
            "lat_min": -90.0,
            "lat_max": 90.0,
            "lng_min": -180.0,
            "lng_max": 180.0,
            "max_distance_km": 20004.0,
            "detection_method": "global_default",
        }
        oob_coords_filtered = 0

        # Case A: direct lat/lng pairs in analysis_table
        lat_cols = [c for c in master_names if re.search(r"(?:^|_)(?:lat|latitude)(?:$|_)", c, re.I)]
        lng_cols = [c for c in master_names if re.search(r"(?:^|_)(?:lng|lon|longitude)(?:$|_)", c, re.I)]
        if len(lat_cols) >= 2 and len(lng_cols) >= 2:
            lat1, lat2 = lat_cols[0], lat_cols[1]
            lng1, lng2 = lng_cols[0], lng_cols[1]
            geo_box = infer_geo_bounding_box(con, _qi(analysis_table), _qi(lat1), _qi(lng1))
            lat_lo, lat_hi = float(geo_box["lat_min"]), float(geo_box["lat_max"])
            lng_lo, lng_hi = float(geo_box["lng_min"]), float(geo_box["lng_max"])
            oob_row = con.execute(
                f"SELECT COUNT(*) FROM {_qi(analysis_table)} "
                f"WHERE (TRY_CAST({_qi(lat1)} AS DOUBLE) IS NOT NULL AND TRY_CAST({_qi(lng1)} AS DOUBLE) IS NOT NULL "
                f"       AND (TRY_CAST({_qi(lat1)} AS DOUBLE) NOT BETWEEN {lat_lo} AND {lat_hi} "
                f"            OR TRY_CAST({_qi(lng1)} AS DOUBLE) NOT BETWEEN {lng_lo} AND {lng_hi})) "
                f"   OR (TRY_CAST({_qi(lat2)} AS DOUBLE) IS NOT NULL AND TRY_CAST({_qi(lng2)} AS DOUBLE) IS NOT NULL "
                f"       AND (TRY_CAST({_qi(lat2)} AS DOUBLE) NOT BETWEEN {lat_lo} AND {lat_hi} "
                f"            OR TRY_CAST({_qi(lng2)} AS DOUBLE) NOT BETWEEN {lng_lo} AND {lng_hi}))"
            ).fetchone()
            oob_coords_filtered = int((oob_row[0] if oob_row else 0) or 0)
            con.execute(
                f"CREATE OR REPLACE TEMP VIEW _geo_dist_base AS SELECT *, "
                f"CASE WHEN TRY_CAST({_qi(lat1)} AS DOUBLE) BETWEEN {lat_lo} AND {lat_hi} "
                f"      AND TRY_CAST({_qi(lng1)} AS DOUBLE) BETWEEN {lng_lo} AND {lng_hi} "
                f"     THEN TRY_CAST({_qi(lat1)} AS DOUBLE) ELSE NULL END AS _lat1, "
                f"CASE WHEN TRY_CAST({_qi(lat1)} AS DOUBLE) BETWEEN {lat_lo} AND {lat_hi} "
                f"      AND TRY_CAST({_qi(lng1)} AS DOUBLE) BETWEEN {lng_lo} AND {lng_hi} "
                f"     THEN TRY_CAST({_qi(lng1)} AS DOUBLE) ELSE NULL END AS _lng1, "
                f"CASE WHEN TRY_CAST({_qi(lat2)} AS DOUBLE) BETWEEN {lat_lo} AND {lat_hi} "
                f"      AND TRY_CAST({_qi(lng2)} AS DOUBLE) BETWEEN {lng_lo} AND {lng_hi} "
                f"     THEN TRY_CAST({_qi(lat2)} AS DOUBLE) ELSE NULL END AS _lat2, "
                f"CASE WHEN TRY_CAST({_qi(lat2)} AS DOUBLE) BETWEEN {lat_lo} AND {lat_hi} "
                f"      AND TRY_CAST({_qi(lng2)} AS DOUBLE) BETWEEN {lng_lo} AND {lng_hi} "
                f"     THEN TRY_CAST({_qi(lng2)} AS DOUBLE) ELSE NULL END AS _lng2 "
                f"FROM {_qi(analysis_table)}"
            )
            source_desc = f"direct coordinate pairs ({lat1}/{lng1} vs {lat2}/{lng2})"
        else:
            # Case B: Postal/Zip lookup table with lat/lng + two entities (e.g. seller/warehouse & customer/destination)
            geo_tbl = None
            geo_zip = geo_lat = geo_lng = None
            for logical_name, phys_name in clean_tables.items():
                cols = _table_columns(con, phys_name)
                names = [c["name"] for c in cols]
                z = next((n for n in names if re.search(r"(?:zip|postal|postcode|cep).*?(?:prefix|code)?$", n, re.I)), None)
                la = next((n for n in names if re.search(r"(?:lat|latitude)$", n, re.I)), None)
                ln = next((n for n in names if re.search(r"(?:lng|lon|longitude)$", n, re.I)), None)
                if z and la and ln:
                    geo_tbl, geo_zip, geo_lat, geo_lng = phys_name, z, la, ln
                    break
            if not geo_tbl:
                return result

            # Find zip1 (destination/customer in master or customers) and zip2 (origin/seller in items/sellers)
            dest_zip_col = next((n for n in master_names if re.search(r"(?:customer|dest|ship_to|buyer|recipient).*?(?:zip|postal|postcode)", n, re.I)), None)
            if not dest_zip_col:
                dest_zip_col = next((n for n in master_names if re.search(r"(?:zip|postal|postcode)", n, re.I)), None)

            orig_tbl = orig_key = orig_zip = None
            # Check sellers / warehouse / origin tables referencing zip + joinable to items -> orders
            join_key = next((n for n in master_names if re.search(r"(?:^|_)(?:order_id|shipment_id|transaction_id)$", n, re.I)), None)
            items_tbl = next((phys for lname, phys in clean_tables.items() if "item" in lname.casefold()), None)
            sellers_tbl = next((phys for lname, phys in clean_tables.items() if re.search(r"(?:seller|warehouse|facility|origin|vendor)", lname, re.I)), None)

            if dest_zip_col and sellers_tbl and items_tbl and join_key:
                s_cols = [c["name"] for c in _table_columns(con, sellers_tbl)]
                i_cols = [c["name"] for c in _table_columns(con, items_tbl)]
                s_id = next((n for n in s_cols if re.search(r"(?:seller_id|warehouse_id|vendor_id|facility_id)", n, re.I)), None)
                s_zip = next((n for n in s_cols if re.search(r"(?:zip|postal|postcode)", n, re.I)), None)
                i_ord = next((n for n in i_cols if n.casefold() == join_key.casefold()), None)
                i_sid = next((n for n in i_cols if s_id and n.casefold() == s_id.casefold()), None)
                if s_id and s_zip and i_ord and i_sid:
                    geo_box = infer_geo_bounding_box(con, _qi(geo_tbl), _qi(geo_lat), _qi(geo_lng))
                    lat_lo, lat_hi = float(geo_box["lat_min"]), float(geo_box["lat_max"])
                    lng_lo, lng_hi = float(geo_box["lng_min"]), float(geo_box["lng_max"])
                    oob_row = con.execute(
                        f"SELECT COUNT(*) FROM {_qi(geo_tbl)} "
                        f"WHERE TRY_CAST({_qi(geo_lat)} AS DOUBLE) IS NOT NULL AND TRY_CAST({_qi(geo_lng)} AS DOUBLE) IS NOT NULL "
                        f"AND (TRY_CAST({_qi(geo_lat)} AS DOUBLE) NOT BETWEEN {lat_lo} AND {lat_hi} "
                        f"     OR TRY_CAST({_qi(geo_lng)} AS DOUBLE) NOT BETWEEN {lng_lo} AND {lng_hi})"
                    ).fetchone()
                    oob_coords_filtered = int((oob_row[0] if oob_row else 0) or 0)
                    con.execute(
                        f"CREATE OR REPLACE TEMP TABLE _zip_centroids AS "
                        f"SELECT TRIM(CAST({_qi(geo_zip)} AS VARCHAR)) AS zip_key, "
                        f"MEDIAN(TRY_CAST({_qi(geo_lat)} AS DOUBLE)) AS lat, "
                        f"MEDIAN(TRY_CAST({_qi(geo_lng)} AS DOUBLE)) AS lng "
                        f"FROM {_qi(geo_tbl)} "
                        f"WHERE TRY_CAST({_qi(geo_lat)} AS DOUBLE) BETWEEN {lat_lo} AND {lat_hi} "
                        f"AND TRY_CAST({_qi(geo_lng)} AS DOUBLE) BETWEEN {lng_lo} AND {lng_hi} "
                        f"GROUP BY 1"
                    )
                    con.execute(
                        f"CREATE OR REPLACE TEMP TABLE _origin_coords_by_key AS "
                        f"SELECT CAST(i.{_qi(i_ord)} AS VARCHAR) AS _join_k, "
                        f"AVG(z.lat) AS _lat2, AVG(z.lng) AS _lng2 "
                        f"FROM {_qi(items_tbl)} i "
                        f"JOIN {_qi(sellers_tbl)} s ON CAST(i.{_qi(i_sid)} AS VARCHAR) = CAST(s.{_qi(s_id)} AS VARCHAR) "
                        f"JOIN _zip_centroids z ON TRIM(CAST(s.{_qi(s_zip)} AS VARCHAR)) = z.zip_key "
                        f"GROUP BY 1"
                    )
                    con.execute(
                        f"CREATE OR REPLACE TEMP VIEW _geo_dist_base AS "
                        f"SELECT m.*, zc.lat AS _lat1, zc.lng AS _lng1, oc._lat2, oc._lng2 "
                        f"FROM {_qi(analysis_table)} m "
                        f"LEFT JOIN _zip_centroids zc ON TRIM(CAST(m.{_qi(dest_zip_col)} AS VARCHAR)) = zc.zip_key "
                        f"LEFT JOIN _origin_coords_by_key oc ON CAST(m.{_qi(join_key)} AS VARCHAR) = oc._join_k"
                    )
                    source_desc = f"postal centroid lookup ({geo_tbl}) across origin/seller and destination/customer zips"
            if not source_desc:
                return result

        max_dist_km = float(geo_box.get("max_distance_km") or 20004.0)
        # Compute Haversine km deterministically in DuckDB and quarantine implausible intra-country outliers
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE _geo_distance_enriched AS
            SELECT *,
                CASE
                    WHEN _raw_distance_km IS NOT NULL AND _raw_distance_km <= {max_dist_km}
                    THEN _raw_distance_km
                    ELSE NULL
                END AS distance_km
            FROM (
                SELECT *,
                    CASE
                        WHEN _lat1 IS NOT NULL AND _lng1 IS NOT NULL AND _lat2 IS NOT NULL AND _lng2 IS NOT NULL
                        THEN 2.0 * 6371.0 * ASIN(LEAST(1.0, SQRT(
                            POWER(SIN(RADIANS((_lat2 - _lat1) / 2.0)), 2) +
                            COS(RADIANS(_lat1)) * COS(RADIANS(_lat2)) *
                            POWER(SIN(RADIANS((_lng2 - _lng1) / 2.0)), 2)
                        )))
                        ELSE NULL
                    END AS _raw_distance_km
                FROM _geo_dist_base
            ) _geo_raw
            """
        )
        stats = con.execute(
            f"SELECT COUNT(*), COUNT(distance_km), AVG(distance_km), MEDIAN(distance_km), MAX(distance_km), "
            f"COUNT(*) FILTER (WHERE _raw_distance_km IS NOT NULL AND _raw_distance_km > {max_dist_km}) "
            f"FROM _geo_distance_enriched"
        ).fetchone()
        valid_count = int(stats[1] or 0)
        quarantined_distances = int((stats[5] if stats and len(stats) > 5 else 0) or 0)
        if valid_count < 20:
            return result

        result["available"] = True
        result["rows_computed"] = valid_count
        result["mean_distance_km"] = round(float(stats[2]), 2) if stats[2] is not None else None
        result["median_distance_km"] = round(float(stats[3]), 2) if stats[3] is not None else None
        result["max_distance_km"] = round(float(stats[4]), 2) if stats[4] is not None else None
        result["source"] = source_desc
        result["geo_bounds"] = {
            "country": geo_box.get("country"),
            "lat_min": float(geo_box["lat_min"]),
            "lat_max": float(geo_box["lat_max"]),
            "lng_min": float(geo_box["lng_min"]),
            "lng_max": float(geo_box["lng_max"]),
            "max_distance_km": max_dist_km,
            "detection_method": geo_box.get("detection_method"),
        }
        result["out_of_bounds_coords_filtered"] = int(oob_coords_filtered)
        result["quarantined_distances"] = int(quarantined_distances)

        cost_col = next((n for n in master_names if re.search(r"(?:freight|shipping_cost|delivery_cost|cost)", n, re.I)), None)
        transit_col = next((n for n in master_names if re.search(r"(?:delivery_days|transit_days|duration_days|shipping_days)", n, re.I)), None)
        sla_col = next((n for n in master_names if re.search(r"(?:sla_breach|is_late|late_flag|breach)", n, re.I)), None)

        corrs: dict[str, float] = {}
        for label_k, target_col in (("freight_or_cost", cost_col), ("transit_days", transit_col), ("sla_breach", sla_col)):
            if not target_col:
                continue
            row = con.execute(
                f"SELECT CORR(distance_km, TRY_CAST({_qi(target_col)} AS DOUBLE)) "
                f"FROM _geo_distance_enriched WHERE distance_km IS NOT NULL AND TRY_CAST({_qi(target_col)} AS DOUBLE) IS NOT NULL"
            ).fetchone()
            if row and row[0] is not None and math.isfinite(float(row[0])):
                corrs[target_col] = round(float(row[0]), 4)
        result["correlations"] = corrs

        # Banded analysis
        freight_sel = f"AVG(TRY_CAST({_qi(cost_col)} AS DOUBLE)) AS avg_cost," if cost_col else "NULL::DOUBLE AS avg_cost,"
        transit_sel = f"AVG(TRY_CAST({_qi(transit_col)} AS DOUBLE)) AS avg_transit_days," if transit_col else "NULL::DOUBLE AS avg_transit_days,"
        sla_sel = f"AVG(TRY_CAST({_qi(sla_col)} AS DOUBLE)) AS sla_breach_rate" if sla_col else "NULL::DOUBLE AS sla_breach_rate"
        band_df = con.execute(
            f"""
            SELECT band, band_order, COUNT(*)::BIGINT AS records, AVG(distance_km) AS mean_km,
                   {freight_sel} {transit_sel} {sla_sel}
            FROM (
                SELECT *,
                    CASE
                        WHEN distance_km < 50 THEN '< 50 km (Local)'
                        WHEN distance_km < 250 THEN '50 - 250 km (Regional)'
                        WHEN distance_km < 1000 THEN '250 - 1,000 km (Interstate)'
                        ELSE '1,000+ km (Long-Haul)'
                    END AS band,
                    CASE
                        WHEN distance_km < 50 THEN 1
                        WHEN distance_km < 250 THEN 2
                        WHEN distance_km < 1000 THEN 3
                        ELSE 4
                    END AS band_order
                FROM _geo_distance_enriched
                WHERE distance_km IS NOT NULL
            ) b
            GROUP BY 1, 2 ORDER BY 2
            """
        ).fetchdf()
        if band_df is not None and not band_df.empty:
            band_df = band_df.drop(columns=["band_order"], errors="ignore")
            from src.analytics_guardrails import sanitize_csv_frame

            sanitize_csv_frame(band_df).to_csv(run_dir / "geospatial_distance_analysis.csv", index=False, encoding="utf-8-sig")
            result["bands"] = band_df.to_dict(orient="records")

            # Generate concise chart using thread-safe FigureCanvasAgg
            try:
                from matplotlib.backends.backend_agg import FigureCanvasAgg
                from matplotlib.figure import Figure

                fig = Figure(figsize=(8.5, 4.4), facecolor="white")
                FigureCanvasAgg(fig)
                ax = fig.subplots()
                x_labels = [str(x) for x in band_df["band"]]
                if cost_col and band_df["avg_cost"].notna().any():
                    vals = band_df["avg_cost"].fillna(0).astype(float).tolist()
                    ax.bar(x_labels, vals, color="#1f4e78", alpha=0.88)
                    ax.set_ylabel(f"Average {cost_col.replace('_', ' ').title()}")
                elif transit_col and band_df["avg_transit_days"].notna().any():
                    vals = band_df["avg_transit_days"].fillna(0).astype(float).tolist()
                    ax.bar(x_labels, vals, color="#1f4e78", alpha=0.88)
                    ax.set_ylabel(f"Average {transit_col.replace('_', ' ').title()}")
                ax.set_title(f"Haversine Distance Impact Across {valid_count:,} Fulfilled Routes (Median {result['median_distance_km']:,.0f} km)")
                ax.grid(axis="y", alpha=0.3, linewidth=0.5)
                ax.tick_params(axis="x", labelsize=8)
                fig.tight_layout()
                chart_path = run_dir / "geospatial_distance_impact.png"
                fig.savefig(chart_path, dpi=140, facecolor="white")
                result["chart_file"] = chart_path.name
            except Exception as exc:
                logger.debug("Geospatial chart skipped: %s", exc)

        # Canonical SLA driver permutation importance: reuse canonical delivery_feature_importance.csv /
        # delivery_driver_analysis.json when targeting sla_breach so every artifact reports one exact score.
        fi_results: list[dict[str, Any]] = []
        fi_target = sla_col or transit_col or cost_col
        reused_canonical = False
        if fi_target and fi_target == sla_col:
            driver_json_path = run_dir / "delivery_driver_analysis.json"
            fi_csv_path = run_dir / "delivery_feature_importance.csv"
            try:
                if driver_json_path.is_file():
                    import json as _json_fi
                    driver_doc = _json_fi.loads(driver_json_path.read_text(encoding="utf-8"))
                    if isinstance(driver_doc, dict):
                        reused_canonical = True
                        if not driver_doc.get("model_suppressed"):
                            for item in driver_doc.get("feature_importance", []) or []:
                                if isinstance(item, dict) and item.get("feature") == "distance_km":
                                    fi_results.append({
                                        "feature": "distance_km",
                                        "target": fi_target,
                                        "importance_metric": "roc_auc_drop",
                                        "importance": round(float(item.get("mean_roc_auc_drop") or 0.0), 5),
                                        "model_validation_auc": item.get("model_validation_auc"),
                                        "canonical_source": "delivery_feature_importance.csv",
                                    })
                elif fi_csv_path.is_file():
                    fi_csv_df = pd.read_csv(fi_csv_path)
                    if not fi_csv_df.empty and "feature" in fi_csv_df.columns:
                        reused_canonical = True
                        dist_rows = fi_csv_df[fi_csv_df["feature"].astype(str) == "distance_km"]
                        if not dist_rows.empty:
                            first = dist_rows.iloc[0]
                            val_auc = first.get("model_validation_auc")
                            if val_auc is None or float(val_auc) >= 0.60:
                                fi_results.append({
                                    "feature": "distance_km",
                                    "target": fi_target,
                                    "importance_metric": "roc_auc_drop",
                                    "importance": round(float(first.get("mean_roc_auc_drop") or 0.0), 5),
                                    "model_validation_auc": float(val_auc) if pd.notna(val_auc) else None,
                                    "canonical_source": "delivery_feature_importance.csv",
                                })
            except Exception as exc:
                logger.debug("Canonical SLA importance lookup skipped: %s", exc)
        if fi_target and not reused_canonical:
            try:
                from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
                from sklearn.inspection import permutation_importance
                from sklearn.metrics import r2_score, roc_auc_score
                from sklearn.model_selection import train_test_split

                covar_cols = [
                    n for n in master_names
                    if n not in {fi_target, cost_col, transit_col, sla_col}
                    and not n.startswith("_")
                    and not re.search(r"(?:_id$|date|timestamp|zip|postal|city|state|country|status)", n, re.I)
                ][:6]
                covar_sel = "".join(f", TRY_CAST({_qi(c)} AS DOUBLE) AS {_qi(c)}" for c in covar_cols)
                fi_df = con.execute(
                    f"SELECT distance_km, TRY_CAST({_qi(fi_target)} AS DOUBLE) AS _target{covar_sel} "
                    f"FROM _geo_distance_enriched WHERE distance_km IS NOT NULL "
                    f"AND TRY_CAST({_qi(fi_target)} AS DOUBLE) IS NOT NULL "
                    f"USING SAMPLE 4000 ROWS (reservoir, 42)"
                ).fetchdf()
                valid_covs = [c for c in covar_cols if c in fi_df.columns and fi_df[c].notna().sum() >= 30]
                feat_cols = ["distance_km", *valid_covs]
                if len(fi_df) >= 80 and len(feat_cols) >= 1:
                    X = fi_df[feat_cols].apply(pd.to_numeric, errors="coerce")
                    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)
                    y_raw = pd.to_numeric(fi_df["_target"], errors="coerce").dropna()
                    X = X.loc[y_raw.index]
                    is_binary_clf = fi_target == sla_col and set(y_raw.unique()) <= {0.0, 1.0} and y_raw.nunique() == 2
                    if len(X) >= 80:
                        if is_binary_clf and y_raw.value_counts().min() >= 5:
                            X_tr, X_val, y_tr, y_val = train_test_split(X, y_raw.astype(int), test_size=0.25, random_state=42, stratify=y_raw.astype(int))
                            est = RandomForestClassifier(n_estimators=30, max_depth=8, min_samples_leaf=10, class_weight="balanced_subsample", random_state=42, n_jobs=1)
                            est.fit(X_tr, y_tr)
                            holdout_score = float(roc_auc_score(y_val, est.predict_proba(X_val)[:, 1]))
                            strong_model = holdout_score >= 0.60
                            scoring_name, metric_name = "roc_auc", "roc_auc_drop"
                        else:
                            X_tr, X_val, y_tr, y_val = train_test_split(X, y_raw.astype(float), test_size=0.25, random_state=42)
                            est = RandomForestRegressor(n_estimators=30, max_depth=8, min_samples_leaf=10, random_state=42, n_jobs=1)
                            est.fit(X_tr, y_tr)
                            holdout_score = float(r2_score(y_val, est.predict(X_val)))
                            strong_model = holdout_score >= 0.15
                            scoring_name, metric_name = "r2", "r2_drop"
                        if strong_model:
                            perm = permutation_importance(est, X_val, y_val, scoring=scoring_name, n_repeats=2, random_state=42, n_jobs=1)
                            for idx_f, fname in enumerate(feat_cols):
                                fi_results.append({
                                    "feature": fname,
                                    "target": fi_target,
                                    "importance_metric": metric_name,
                                    "importance": round(float(perm.importances_mean[idx_f]), 5),
                                })
                            fi_results.sort(key=lambda r: -abs(r["importance"]))
            except Exception as exc:
                logger.debug("Geospatial feature importance skipped: %s", exc)
        result["feature_importance"] = fi_results

        # Structured insights
        corr_parts = [f"{col} (r={val:+.3f})" for col, val in corrs.items()]
        corr_txt = f" Correlations with Haversine distance_km: {', '.join(corr_parts)}." if corr_parts else ""
        dist_fi = next((f for f in fi_results if f.get("feature") == "distance_km"), None)
        fi_txt = (
            f" Permutation importance vs {dist_fi['target']} ({dist_fi['importance_metric']}): {dist_fi['importance']:+.4f}."
            if dist_fi is not None else ""
        )
        filter_parts = []
        if oob_coords_filtered > 0:
            filter_parts.append(f"{oob_coords_filtered:,} out-of-bounds coords filtered ({geo_box.get('country')})")
        if quarantined_distances > 0:
            filter_parts.append(f"{quarantined_distances:,} implausible >{max_dist_km:,.0f} km distances quarantined")
        filter_txt = f" [{'; '.join(filter_parts)}]" if filter_parts else ""
        result["insights"].append(
            f"Geospatial Haversine audit ({valid_count:,} matched routes): median distance is {result['median_distance_km']:,.1f} km "
            f"(mean {result['mean_distance_km']:,.1f} km, max {result['max_distance_km']:,.1f} km).{filter_txt}{corr_txt}{fi_txt}"
        )
    except Exception as exc:
        logger.debug("Geospatial enrichment skipped: %s", exc)
    return result


# ---------------------------------------------------------------------------
# 2. Free-Text / Review / Ticket Mining (TF-IDF + Root-Cause Clustering)
# ---------------------------------------------------------------------------

def mine_free_text_columns(
    con: Any,
    run_dir: Path,
    clean_tables: dict[str, str],
    analysis_table: str,
    *,
    use_ai: bool = True,
    settings: Settings | None = None,
    on_llm_pending: Any = None,
    pii_columns: set[str] | list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Run TF-IDF n-gram + segmented root-cause mining on free-text columns (>25 chars, >=50 rows)."""
    from .analyst_package.engine import is_sensitive

    result: dict[str, Any] = {"available": False, "analyzed_columns": [], "topics": [], "insights": []}
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError:
        return result

    pii_lower = {str(c).casefold() for c in (pii_columns or ()) if c}
    candidates: list[tuple[str, str, float, int]] = []  # (table_name, col_name, avg_len, nn_count)
    default_mart = "eligible_analytics_dataset" if (run_dir / "eligible_analytics_dataset.csv").is_file() else "final_analytics_dataset"
    tables_to_scan = [(default_mart, analysis_table), *list(clean_tables.items())]
    seen_col_keys: set[str] = set()
    for logical_name, phys_name in tables_to_scan:
        for col in _table_columns(con, phys_name):
            cname = col["name"]
            if "CHAR" not in col["type"] and "STRING" not in col["type"] and "TEXT" not in col["type"]:
                continue
            if (
                cname.casefold() in pii_lower
                or is_pii_column_name(cname)
                or is_sensitive(cname)
                or re.search(r"(?:_id$|url|email|phone|token|hash|key$|zip|postal|state$|city$|country$|status$)", cname, re.I)
            ):
                continue
            if cname.casefold() in seen_col_keys:
                continue
            try:
                sample_stats = con.execute(
                    f"SELECT COUNT(val), AVG(LENGTH(val)) FROM ("
                    f"SELECT NULLIF(TRIM(CAST({_qi(cname)} AS VARCHAR)), '') AS val "
                    f"FROM {_qi(phys_name)} LIMIT 2000"
                    f") WHERE val IS NOT NULL"
                ).fetchone()
                s_cnt = int(sample_stats[0] or 0) if sample_stats else 0
                s_avg = float(sample_stats[1] or 0.0) if sample_stats else 0.0
                if s_cnt < 1 or s_avg <= 15.0:
                    continue
                stats = con.execute(
                    f"SELECT COUNT(NULLIF(TRIM(CAST({_qi(cname)} AS VARCHAR)), '')), "
                    f"AVG(LENGTH(TRIM(CAST({_qi(cname)} AS VARCHAR)))) "
                    f"FROM {_qi(phys_name)} WHERE NULLIF(TRIM(CAST({_qi(cname)} AS VARCHAR)), '') IS NOT NULL"
                ).fetchone()
                cnt = int(stats[0] or 0)
                avg_len = float(stats[1] or 0.0)
                if cnt >= 50 and avg_len > 25.0:
                    seen_col_keys.add(cname.casefold())
                    candidates.append((phys_name, cname, avg_len, cnt))
            except Exception:
                continue

    if not candidates:
        if callable(on_llm_pending):
            on_llm_pending()
        return result

    _pending_ran = False
    topic_rows: list[dict[str, Any]] = []
    for phys_name, text_col, avg_len, nn_count in candidates[:3]:
        cols = [c["name"] for c in _table_columns(con, phys_name)]
        # Pick outcome score column on same table or linked analysis_table
        outcome_col = next((n for n in cols if re.search(r"(?:review_score|rating|csat|nps|score|sla_breach|is_late|default|churn)", n, re.I)), None)
        fetch_sql = (
            f"SELECT CAST({_qi(text_col)} AS VARCHAR) AS txt, TRY_CAST({_qi(outcome_col)} AS DOUBLE) AS outcome "
            f"FROM {_qi(phys_name)} WHERE NULLIF(TRIM(CAST({_qi(text_col)} AS VARCHAR)), '') IS NOT NULL LIMIT 5000"
            if outcome_col
            else f"SELECT CAST({_qi(text_col)} AS VARCHAR) AS txt, NULL::DOUBLE AS outcome "
                 f"FROM {_qi(phys_name)} WHERE NULLIF(TRIM(CAST({_qi(text_col)} AS VARCHAR)), '') IS NOT NULL LIMIT 5000"
        )
        df = con.execute(fetch_sql).fetchdf()
        if df is None or len(df) < 50:
            continue
        texts = [str(scrub_pii_text(t)) for t in df["txt"].astype(str)]
        df["txt"] = texts
        outcomes = pd.to_numeric(df["outcome"], errors="coerce") if outcome_col else pd.Series(np.nan, index=df.index)

        low_mask = pd.Series(False, index=df.index)
        high_mask = pd.Series(False, index=df.index)
        segment_desc = "all_records"
        if outcome_col and outcomes.notna().sum() >= 30:
            unique_vals = outcomes.dropna().unique()
            if set(unique_vals) <= {0.0, 1.0}:
                low_mask = outcomes == 1.0  # e.g. breach/churn/default=1
                high_mask = outcomes == 0.0
                segment_desc = f"{outcome_col}=1 (adverse) vs {outcome_col}=0 (healthy)"
            elif outcomes.max() <= 5.5 and outcomes.min() >= 0.5:
                low_mask = outcomes <= 2.0
                high_mask = outcomes >= 4.0
                segment_desc = f"{outcome_col} <= 2 (low) vs >= 4 (high)"
            else:
                q25, q75 = outcomes.quantile(0.25), outcomes.quantile(0.75)
                low_mask = outcomes <= q25
                high_mask = outcomes >= q75
                segment_desc = f"{outcome_col} bottom quartile vs top quartile"

        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=400,
            min_df=2,
            stop_words=sorted(_MULTILINGUAL_STOPWORDS),
            token_pattern=r"(?u)\b[A-Za-zÀ-ÿ]{3,}\b",
        )
        # Scrub synthetic hash/redaction tokens before counting TF-IDF terms
        tfidf_texts = [re.sub(r"\bsha256:[0-9a-f]+\b|\*\*\*\d+", " ", t) for t in texts]
        try:
            mat = vec.fit_transform(tfidf_texts)
            terms = np.array(vec.get_feature_names_out())
        except Exception:
            continue

        def _top_terms(mask: pd.Series, top_k: int = 10) -> list[tuple[str, float]]:
            idx = np.where(mask.to_numpy())[0]
            if len(idx) < 5:
                return []
            sub = mat[idx].mean(axis=0).A1
            top_idx = np.argsort(sub)[::-1][:top_k]
            return [(str(terms[i]), round(float(sub[i]), 4)) for i in top_idx if sub[i] > 0]

        low_terms = _top_terms(low_mask) if low_mask.any() else _top_terms(pd.Series(True, index=df.index))
        high_terms = _top_terms(high_mask) if high_mask.any() else []

        # Optional LLM root-cause clustering
        llm_themes: list[dict[str, Any]] = []
        if use_ai and (low_terms or high_terms):
            active_settings = settings or Settings()
            sample_low = [t[:140] for t in df.loc[low_mask, "txt"].head(6).tolist()] if low_mask.any() else [t[:140] for t in texts[:6]]
            prompt_payload = {
                "column": text_col,
                "non_null_rows": nn_count,
                "outcome_segmentation": segment_desc,
                "low_outcome_top_tfidf": low_terms[:10],
                "high_outcome_top_tfidf": high_terms[:8],
                "low_outcome_samples": sample_low,
            }
            try:
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(max_workers=1) as _tm_pool:
                    _tm_fut = _tm_pool.submit(
                        complete_prompt_task_sync,
                        "You analyze TF-IDF n-grams from customer reviews, support tickets, or case notes. "
                        "Return strict JSON: {\"themes\": [{\"theme\": string, \"sentiment\": \"negative\"|\"positive\", \"evidence_terms\": [string, ...], \"summary\": string}]} (2 to 4 concise themes).",
                        json.dumps(prompt_payload, ensure_ascii=False),
                        active_settings,
                        task="fast",
                        json_mode=True,
                        max_tokens=500,
                        timeout_seconds=3.5,
                        total_budget_seconds=6.0,
                        allow_ollama=True,
                        hedge_delay=0.5,
                    )
                    if callable(on_llm_pending) and not _pending_ran:
                        _pending_ran = True
                        on_llm_pending()
                    resp = _tm_fut.result()
                raw = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", str(resp.get("text") or ""), flags=re.I)
                parsed = json.loads(raw)
                if isinstance(parsed, dict) and isinstance(parsed.get("themes"), list):
                    llm_themes = [t for t in parsed["themes"] if isinstance(t, dict)][:4]
            except Exception:
                llm_themes = []
        elif callable(on_llm_pending) and not _pending_ran:
            _pending_ran = True
            on_llm_pending()

        for rank, (term, score) in enumerate(low_terms[:8], start=1):
            topic_rows.append({
                "column": text_col,
                "segment": "low_outcome" if low_mask.any() else "overall",
                "rank": rank,
                "ngram": term,
                "mean_tfidf": score,
                "non_null_rows": nn_count,
                "avg_char_len": round(avg_len, 1),
            })
        for rank, (term, score) in enumerate(high_terms[:5], start=1):
            topic_rows.append({
                "column": text_col,
                "segment": "high_outcome",
                "rank": rank,
                "ngram": term,
                "mean_tfidf": score,
                "non_null_rows": nn_count,
                "avg_char_len": round(avg_len, 1),
            })

        result["available"] = True
        col_summary = {
            "table": phys_name,
            "column": text_col,
            "non_null_rows": nn_count,
            "avg_char_len": round(avg_len, 1),
            "outcome_segmentation": segment_desc,
            "low_outcome_terms": [t for t, _ in low_terms[:8]],
            "high_outcome_terms": [t for t, _ in high_terms[:6]],
            "llm_themes": llm_themes,
        }
        result["analyzed_columns"].append(col_summary)
        result["topics"].extend(llm_themes)
        low_preview = ", ".join(t for t, _ in low_terms[:5])
        theme_note = f" Root-cause themes: {', '.join(str(th.get('theme')) for th in llm_themes if th.get('theme'))}." if llm_themes else ""
        result["insights"].append(
            f"Text mining on '{text_col}' ({nn_count:,} non-null responses, avg {avg_len:.0f} chars; {segment_desc}): "
            f"top negative/driver n-grams include [{low_preview}].{theme_note}"
        )

    if topic_rows:
        from src.analytics_guardrails import sanitize_csv_frame

        sanitize_csv_frame(pd.DataFrame(topic_rows)).to_csv(run_dir / "text_mining_topics.csv", index=False, encoding="utf-8-sig")
    return result


# ---------------------------------------------------------------------------
# 3. Cross-Table Monetary / Ledger Reconciliation
# ---------------------------------------------------------------------------

def reconcile_monetary_ledgers(
    con: Any,
    run_dir: Path,
    clean_tables: dict[str, str],
) -> dict[str, Any]:
    """Audit variance across multiple monetary tables sharing a key (e.g. items price+freight vs payments)."""
    result: dict[str, Any] = {"available": False, "comparisons": [], "insights": []}
    table_money: dict[str, dict[str, Any]] = {}
    for lname, phys in clean_tables.items():
        from .analyst_package.engine import is_sensitive

        cols = _table_columns(con, phys)
        id_col = next((c["name"] for c in cols if re.search(r"^(?:order_id|invoice_id|loan_id|transaction_id|account_id)$", c["name"], re.I)), None)
        money_cols = [
            c["name"]
            for c in cols
            if not is_pii_column_name(c["name"])
            and not is_sensitive(c["name"])
            and any(t in c["type"] for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "BIGINT", "REAL", "NUMERIC"))
            and re.search(r"(?:price|freight|payment_value|amount|revenue|total|fee|principal|paid)", c["name"], re.I)
            and not re.search(r"(?:_id$|qty|quantity|count|installments|sequential)", c["name"], re.I)
        ]
        if id_col and money_cols:
            table_money[lname] = {"phys": phys, "key": id_col, "cols": money_cols}

    if len(table_money) < 2:
        return result

    audit_rows: list[dict[str, Any]] = []
    orders_tbl_info: tuple[str, str, str] | None = None
    for lname, phys in clean_tables.items():
        cols = _table_columns(con, phys)
        col_names = {c["name"].casefold(): c["name"] for c in cols}
        status_col = next((col_names[k] for k in ("order_status", "orderstatus", "status") if k in col_names), None)
        id_cand = next((col_names[k] for k in ("order_id", "invoice_id", "loan_id", "transaction_id", "account_id") if k in col_names), None)
        if status_col and id_cand and "order" in lname.casefold():
            orders_tbl_info = (phys, id_cand, status_col)
            break

    # Pair tables sharing the same logical key
    names = sorted(table_money.keys())
    tol = 0.01
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            left_n, right_n = names[i], names[j]
            left, right = table_money[left_n], table_money[right_n]
            if left["key"].casefold() != right["key"].casefold():
                continue
            left_expr = " + ".join(f"COALESCE(TRY_CAST({_qi(c)} AS DOUBLE), 0.0)" for c in left["cols"])
            right_expr = " + ".join(f"COALESCE(TRY_CAST({_qi(c)} AS DOUBLE), 0.0)" for c in right["cols"])
            scopes: list[tuple[str, str, str]] = [("all_source_orders", "", "")]
            if orders_tbl_info and left["key"].casefold() == orders_tbl_info[1].casefold():
                o_phys, o_id, o_stat = orders_tbl_info
                elig_sub = (
                    f"SELECT DISTINCT CAST({_qi(o_id)} AS VARCHAR) AS k FROM {_qi(o_phys)} "
                    f"WHERE COALESCE(LOWER(TRIM(CAST({_qi(o_stat)} AS VARCHAR))), '') NOT IN ('canceled', 'cancelled', 'unavailable')"
                )
                scopes.append(("eligible_orders", f"WHERE CAST({_qi(left['key'])} AS VARCHAR) IN ({elig_sub})", f"WHERE CAST({_qi(right['key'])} AS VARCHAR) IN ({elig_sub})"))
            for scope_name, left_where, right_where in scopes:
                try:
                    stats = con.execute(
                        f"""
                        WITH l AS (
                            SELECT CAST({_qi(left['key'])} AS VARCHAR) AS k, ROUND(SUM({left_expr}), 2) AS lv
                            FROM {_qi(left['phys'])} WHERE {_qi(left['key'])} IS NOT NULL
                            {('AND ' + left_where[6:]) if left_where else ''} GROUP BY 1
                        ),
                        r AS (
                            SELECT CAST({_qi(right['key'])} AS VARCHAR) AS k, ROUND(SUM({right_expr}), 2) AS rv
                            FROM {_qi(right['phys'])} WHERE {_qi(right['key'])} IS NOT NULL
                            {('AND ' + right_where[6:]) if right_where else ''} GROUP BY 1
                        )
                        SELECT
                            COUNT(*)::BIGINT AS total_keys,
                            COUNT(*) FILTER (WHERE l.k IS NOT NULL AND r.k IS NOT NULL AND ROUND(ABS(l.lv - r.rv), 2) <= {tol})::BIGINT AS exact_match_keys,
                            COUNT(*) FILTER (WHERE l.k IS NOT NULL AND r.k IS NOT NULL AND ROUND(ABS(l.lv - r.rv), 2) > {tol})::BIGINT AS variance_keys,
                            COUNT(*) FILTER (WHERE l.k IS NOT NULL AND r.k IS NULL)::BIGINT AS left_only_orphans,
                            COUNT(*) FILTER (WHERE l.k IS NULL AND r.k IS NOT NULL)::BIGINT AS right_only_orphans,
                            SUM(COALESCE(l.lv, 0.0)) AS total_left,
                            SUM(COALESCE(r.rv, 0.0)) AS total_right,
                            SUM(COALESCE(l.lv, 0.0) - COALESCE(r.rv, 0.0)) AS net_variance,
                            SUM(ABS(COALESCE(l.lv, 0.0) - COALESCE(r.rv, 0.0))) AS abs_variance,
                            -- Thresholds across identical ROUND(SUM(...), 2) per-key totals (lv, rv):
                            -- * variance_keys_gt_1e_6: ABS(left - right) > 1e-6 (any non-zero >= 0.01 diff after sum rounding)
                            -- * variance_keys: ROUND(ABS(left - right), 2) > tol (cent-rounded > 0.01 default)
                            -- * variance_keys_tol_005: ROUND(ABS(left - right), 2) > 0.05
                            COUNT(*) FILTER (WHERE l.k IS NOT NULL AND r.k IS NOT NULL AND ABS(l.lv - r.rv) > 1e-6)::BIGINT AS variance_keys_gt_1e_6,
                            COUNT(*) FILTER (WHERE l.k IS NOT NULL AND r.k IS NOT NULL AND ROUND(ABS(l.lv - r.rv), 2) > 0.05)::BIGINT AS variance_keys_tol_005
                        FROM l FULL OUTER JOIN r USING (k)
                        """
                    ).fetchone()
                    orphan_no_order = 0
                    if orders_tbl_info and left["key"].casefold() == orders_tbl_info[1].casefold():
                        o_phys, o_id, _ = orders_tbl_info
                        orphan_no_order = int(con.execute(
                            f"SELECT COUNT(DISTINCT CAST(r.{_qi(right['key'])} AS VARCHAR)) FROM {_qi(right['phys'])} r "
                            f"WHERE r.{_qi(right['key'])} IS NOT NULL AND NOT EXISTS ("
                            f"SELECT 1 FROM {_qi(o_phys)} o WHERE CAST(o.{_qi(o_id)} AS VARCHAR) = CAST(r.{_qi(right['key'])} AS VARCHAR))"
                        ).fetchone()[0] or 0)
                    entry = {
                        "population_scope": scope_name,
                        "tolerance": tol,
                        "tolerance_basis": (
                            f"Across ROUND(SUM(...), 2) key totals: variance_keys_gt_1e_6 checks ABS(left - right) > 1e-6; "
                            f"variance_keys checks ROUND(ABS(left - right), 2) > {tol:.2f} (cent-rounded); "
                            f"variance_keys_tol_005 checks ROUND(ABS(left - right), 2) > 0.05 "
                            "(freight-inclusive where freight column present)"
                        ),
                        "rounding_method": "ROUND(SUM(...), 2)",
                        "left_table": f"{left_n} ({' + '.join(left['cols'])})",
                        "right_table": f"{right_n} ({' + '.join(right['cols'])})",
                        "join_key": left["key"],
                        "total_keys": int(stats[0] or 0),
                        "exact_match_keys": int(stats[1] or 0),
                        "variance_keys": int(stats[2] or 0),
                        "variance_keys_gt_1e_6": int(stats[9] or 0),
                        "variance_keys_tol_005": int(stats[10] or 0),
                        "left_only_orphans": int(stats[3] or 0),
                        "right_only_orphans": int(stats[4] or 0),
                        "payment_orphans_no_order": orphan_no_order,
                        "total_left": round(float(stats[5] or 0.0), 2),
                        "total_right": round(float(stats[6] or 0.0), 2),
                        "net_variance": round(float(stats[7] or 0.0), 2),
                        "abs_variance": round(float(stats[8] or 0.0), 2),
                    }
                    audit_rows.append(entry)
                    result["available"] = True
                    result["comparisons"].append(entry)
                    result["insights"].append(
                        f"Cross-table ledger reconciliation [{scope_name}] ({entry['left_table']} vs {entry['right_table']}): "
                        f"{entry['exact_match_keys']:,} / {entry['total_keys']:,} {entry['join_key']}s match within "
                        f"ROUND(ABS(left-right),2)<={tol:.2f}; {entry['variance_keys']:,} show cent-rounded variance >{tol:.2f} "
                        f"(ABS(left-right)>1e-6: {entry['variance_keys_gt_1e_6']:,}, "
                        f"ROUND(ABS(left-right),2)>0.05: {entry['variance_keys_tol_005']:,}; "
                        f"net diff {entry['net_variance']:,.2f}; left_only_zero_payment={entry['left_only_orphans']:,}, "
                        f"right_only_no_left={entry['right_only_orphans']:,}, missing_from_orders={orphan_no_order:,})."
                    )
                except Exception as exc:
                    logger.debug("Ledger reconciliation skipped for %s vs %s (%s): %s", left_n, right_n, scope_name, exc)

    if audit_rows:
        from src.analytics_guardrails import sanitize_csv_frame

        sanitize_csv_frame(pd.DataFrame(audit_rows)).to_csv(run_dir / "monetary_reconciliation_audit.csv", index=False, encoding="utf-8-sig")
    return result


# ---------------------------------------------------------------------------
# 4. Temporal Anomaly Root-Cause Audit
# ---------------------------------------------------------------------------

def audit_temporal_anomalies(run_dir: Path, analysis_table: str | None = None, con: Any = None) -> dict[str, Any]:
    """Summarize exact failing timestamp column pairs from invalid_timestamp_flags.csv & future_date_flags.csv."""
    result: dict[str, Any] = {"available": False, "failing_pairs": [], "future_columns": [], "insights": []}
    pair_counts: dict[tuple[str, str], dict[str, Any]] = {}

    invalid_csv = run_dir / "invalid_timestamp_flags.csv"
    if invalid_csv.is_file():
        try:
            with invalid_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    tbl = str(row.get("source_table") or row.get("table") or "dataset").strip()
                    rule = str(
                        row.get("column_name")
                        or row.get("rule")
                        or row.get("reason")
                        or row.get("column_pair")
                        or row.get("detail")
                        or "chronology_violation"
                    ).strip()
                    key = (tbl, rule)
                    rec = pair_counts.setdefault(
                        key,
                        {"source_table": tbl, "rule_or_pair": rule, "flagged_rows": 0, "_diffs_hours": []},
                    )
                    rec["flagged_rows"] += 1
                    raw_val = str(row.get("raw_value") or "").strip()
                    if raw_val.startswith("{"):
                        try:
                            pair_obj = json.loads(raw_val)
                            if isinstance(pair_obj, dict) and len(pair_obj) >= 2:
                                vals = list(pair_obj.values())[:2]
                                dt_a = dt_b = None
                                try:
                                    dt_a = datetime.fromisoformat(str(vals[0]).strip().replace("Z", "+00:00"))
                                    dt_b = datetime.fromisoformat(str(vals[1]).strip().replace("Z", "+00:00"))
                                except ValueError:
                                    dt_a = pd.to_datetime(vals[0], errors="coerce")
                                    dt_b = pd.to_datetime(vals[1], errors="coerce")
                                    dt_a = None if pd.isna(dt_a) else dt_a.to_pydatetime()
                                    dt_b = None if pd.isna(dt_b) else dt_b.to_pydatetime()
                                if dt_a is not None and dt_b is not None:
                                    if (dt_a.tzinfo is None) != (dt_b.tzinfo is None):
                                        dt_a = dt_a.replace(tzinfo=None)
                                        dt_b = dt_b.replace(tzinfo=None)
                                    diff_h = (dt_b - dt_a).total_seconds() / 3600.0
                                    rec["_diffs_hours"].append(diff_h)
                        except (ValueError, TypeError):
                            pass
        except (OSError, csv.Error) as exc:
            logger.debug("Could not parse invalid_timestamp_flags.csv: %s", exc)

    future_csv = run_dir / "future_date_flags.csv"
    if future_csv.is_file():
        try:
            with future_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    tbl = str(row.get("source_table") or row.get("table") or "dataset").strip()
                    col = str(row.get("column_name") or row.get("column") or "timestamp").strip()
                    key = (tbl, f"future_date:{col}")
                    rec = pair_counts.setdefault(
                        key,
                        {"source_table": tbl, "rule_or_pair": f"Future date in {col}", "flagged_rows": 0, "_diffs_hours": []},
                    )
                    rec["flagged_rows"] += 1
        except (OSError, csv.Error):
            pass

    if not pair_counts:
        return result

    rows_out: list[dict[str, Any]] = []
    for rec in sorted(pair_counts.values(), key=lambda x: -x["flagged_rows"]):
        diffs = rec.pop("_diffs_hours", [])
        med_h = round(float(np.median(diffs)), 2) if diffs else None
        max_neg_h = round(float(min(diffs)), 2) if diffs else None
        rows_out.append({
            **rec,
            "median_delta_hours": med_h,
            "worst_negative_hours": max_neg_h,
            "kpi_handling": "Excluded invalid/negative duration intervals from delivery/cycle-time averages so KPIs are unskewed.",
        })
    from src.analytics_guardrails import sanitize_csv_frame

    sanitize_csv_frame(pd.DataFrame(rows_out)).to_csv(run_dir / "temporal_anomaly_root_cause.csv", index=False, encoding="utf-8-sig")

    result["available"] = True
    result["failing_pairs"] = rows_out
    top_summary = "; ".join(f"{r['source_table']}: {r['rule_or_pair']} ({r['flagged_rows']:,} rows)" for r in rows_out[:4])
    result["insights"].append(
        f"Temporal anomaly root-cause audit: {sum(r['flagged_rows'] for r in rows_out):,} chronology/date exceptions identified [{top_summary}]. "
        "Negative intervals were quarantined from duration KPI denominators."
    )
    return result
