"""RFM scoring and bounded statistical diagnostics for e-commerce data."""
from __future__ import annotations

from typing import Any


def score_rfm_quantiles(frame: Any) -> Any:
    """Add reproducible 1-5 R/F/M scores and business-readable segments."""
    import numpy as np
    import pandas as pd
    result = frame.copy()
    required = {"recency_days", "frequency", "historical_clv_proxy"}
    if not required.issubset(result.columns):
        raise ValueError(f"RFM frame must contain {sorted(required)}")

    # Stable customer-key order resolves ties deterministically before mapping
    # ranks to quintiles. This avoids qcut failures on repeated values.
    if "customer_key" in result.columns:
        result = result.sort_values("customer_key", kind="mergesort").reset_index(drop=True)
    def quintile(values, ascending: bool):
        ranks = values.rank(method="first", ascending=ascending, pct=True)
        return np.ceil(ranks * 5).clip(1, 5).astype("int64")

    result["recency_score"] = 6 - quintile(result["recency_days"], ascending=True)
    freq = pd.to_numeric(result["frequency"], errors="coerce").fillna(0)
    result["frequency_score"] = np.select(
        [freq >= 4, freq == 3, freq == 2],
        [5, 4, 3],
        default=1,
    ).astype("int64")
    result["monetary_score"] = 6 - quintile(result["historical_clv_proxy"], ascending=False)

    r, f, m = result["recency_score"], result["frequency_score"], result["monetary_score"]
    is_repeat = freq >= 2
    result["segment"] = np.select(
        [
            is_repeat & (r >= 4) & (f >= 4) & (m >= 4),
            is_repeat & (f >= 4),
            (~is_repeat) & (r >= 4) & (m <= 3),
            (~is_repeat) & (r >= 3),
            (r <= 2) & (is_repeat | (m >= 4)),
            (~is_repeat) & (r <= 2) & (m <= 3),
            is_repeat & (r >= 3),
        ],
        [
            "Champions",
            "Loyal",
            "New Customers",
            "Promising",
            "At Risk",
            "Hibernating",
            "Promising",
        ],
        default="Promising",
    )
    return result.sort_values("historical_clv_proxy", ascending=False, kind="mergesort").reset_index(drop=True)


def _collapse_rare(series, max_categories: int = 15):
    counts = series.fillna("(missing)").astype(str).value_counts()
    keep = set(counts.head(max_categories).index)
    return series.fillna("(missing)").astype(str).where(
        series.fillna("(missing)").astype(str).isin(keep), "Other"
    )


def analyze_delivery_drivers(frame: Any, max_rows: int = 5000) -> dict[str, Any]:
    """Run bounded association tests and leakage-aware permutation importance.

    Results are observational diagnostics. They do not prove causation.
    """
    import pandas as pd
    result: dict[str, Any] = {
        "sample_rows": 0,
        "statistical_tests": [],
        "feature_importance": [],
        "warnings": [],
    }
    if frame is None or frame.empty or "sla_breach" not in frame.columns:
        result["warnings"].append("Delivery-driver analysis skipped: SLA target is unavailable.")
        return result

    sample = frame.copy()
    if len(sample) > max_rows:
        sample = sample.sample(n=max_rows, random_state=42)
    result["sample_rows"] = int(len(sample))
    if "sla_breach" in sample:
        sample = sample[sample["sla_breach"].notna()].copy()
        sample["sla_breach"] = sample["sla_breach"].astype(int)
    if sample.empty or sample["sla_breach"].nunique() < 2:
        result["warnings"].append("Delivery-driver analysis skipped: SLA target has fewer than two classes.")
        return result

    try:
        import numpy as np
        from scipy.stats import chi2_contingency, f_oneway, mannwhitneyu, ttest_ind
    except ImportError:
        np = None
        chi2_contingency = f_oneway = mannwhitneyu = ttest_ind = None
        result["warnings"].append("SciPy missing; install requirements.txt to enable hypothesis tests.")

    category_fields = [
        name for name in ("customer_state", "seller_states", "payment_methods", "product_categories")
        if name in sample.columns
    ]
    if chi2_contingency is not None:
        for name in category_fields:
            data = sample[[name, "sla_breach"]].dropna()
            if data.empty:
                continue
            data[name] = _collapse_rare(data[name])
            table = pd.crosstab(data[name], data["sla_breach"])
            if table.shape[0] < 2 or table.shape[1] < 2:
                continue
            chi2, p_value, dof, _ = chi2_contingency(table, correction=False)
            n = int(table.to_numpy().sum())
            denom = min(table.shape[0] - 1, table.shape[1] - 1)
            cramer_v = (float(chi2 / (n * denom)) ** 0.5) if n and denom > 0 else None
            result["statistical_tests"].append({
                "test": "chi_square_independence", "driver": name,
                "target": "sla_breach", "statistic": float(chi2),
                "p_value": float(p_value), "degrees_of_freedom": int(dof),
                "cramers_v": cramer_v, "rows": n,
                "interpretation": "Association test; significant results are not causal evidence.",
            })

        if "delivery_delay_days" in sample:
            for name in category_fields:
                data = sample[[name, "delivery_delay_days"]].dropna()
                if data.empty:
                    continue
                data[name] = _collapse_rare(data[name], max_categories=10)
                groups = [g["delivery_delay_days"].astype(float).to_numpy()
                          for _, g in data.groupby(name, observed=True) if len(g) >= 2]
                if len(groups) >= 2:
                    stat, p_value = f_oneway(*groups)
                    eta_sq = None
                    if np is not None:
                        all_vals = np.concatenate(groups)
                        grand_mean = float(np.mean(all_vals))
                        ss_total = float(np.sum((all_vals - grand_mean) ** 2))
                        ss_between = float(sum(len(g) * ((float(np.mean(g)) - grand_mean) ** 2) for g in groups))
                        eta_sq = float(ss_between / ss_total) if ss_total > 0 else 0.0
                    result["statistical_tests"].append({
                        "test": "one_way_anova", "driver": name,
                        "target": "delivery_delay_days", "statistic": float(stat),
                        "p_value": float(p_value), "group_count": len(groups),
                        "eta_squared": eta_sq,
                        "rows": int(sum(map(len, groups))),
                        "interpretation": "Compares mean delays across groups; association is not causation.",
                    })

        # Note: average_review_score is evaluated ONLY as an outcome impacted by sla_breach in statistical_tests;
        # it is intentionally excluded from pre-delivery candidate_features below to prevent target leakage.
        for num_col in ("freight_value", "distance_km", "average_review_score"):
            if num_col in sample:
                no_breach = sample.loc[sample.sla_breach == 0, num_col].dropna().astype(float)
                breach = sample.loc[sample.sla_breach == 1, num_col].dropna().astype(float)
                if len(no_breach) >= 2 and len(breach) >= 2 and ttest_ind is not None:
                    stat, p_value = ttest_ind(breach, no_breach, equal_var=False, nan_policy="omit")
                    cohens_d = None
                    if np is not None and len(breach) > 1 and len(no_breach) > 1:
                        s1 = float(breach.std(ddof=1))
                        s0 = float(no_breach.std(ddof=1))
                        pooled = float(np.sqrt((((len(breach) - 1) * (s1 ** 2)) + ((len(no_breach) - 1) * (s0 ** 2))) / (len(breach) + len(no_breach) - 2)))
                        if pooled > 0:
                            cohens_d = float((breach.mean() - no_breach.mean()) / pooled)
                    result["statistical_tests"].append({
                        "test": "welch_t_test", "driver": num_col,
                        "target": "sla_breach groups", "statistic": float(stat),
                        "p_value": float(p_value), "breach_mean": float(breach.mean()),
                        "no_breach_mean": float(no_breach.mean()),
                        "cohens_d": cohens_d,
                        "rows": int(len(breach) + len(no_breach)),
                        "interpretation": f"Welch test compares mean {num_col} between SLA breach vs on-time orders; association is not causal evidence.",
                    })
                    if mannwhitneyu is not None and len(breach) >= 10 and len(no_breach) >= 10:
                        u_stat, u_p = mannwhitneyu(breach, no_breach, alternative="two-sided")
                        rb_corr = 1.0 - (2.0 * float(u_stat)) / float(len(breach) * len(no_breach))
                        result["statistical_tests"].append({
                            "test": "mann_whitney_u", "driver": num_col,
                            "target": "sla_breach groups", "statistic": float(u_stat),
                            "p_value": float(u_p), "breach_mean": float(breach.mean()),
                            "no_breach_mean": float(no_breach.mean()),
                            "rank_biserial": float(rb_corr),
                            "rows": int(len(breach) + len(no_breach)),
                            "interpretation": f"Non-parametric Mann-Whitney U test comparing {num_col} distributions between SLA breach vs on-time orders.",
                        })

    # Predict SLA breach using pre-delivery features only; delivery outcome fields,
    # the SLA target, review scores and post-delivery timestamps are excluded.
    candidate_features = [
        "distance_km", "item_count", "gmv", "freight_value", "customer_state",
        "seller_states", "payment_methods", "product_categories",
        "order_purchase_timestamp",
    ]
    features = [name for name in candidate_features if name in sample.columns]
    try:
        if len(features) < 2:
            raise ValueError("too few pre-delivery predictor columns")
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.inspection import permutation_importance
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder
        from sklearn.metrics import roc_auc_score

        x = sample[features].copy()
        if "order_purchase_timestamp" in x:
            timestamp = pd.to_datetime(x["order_purchase_timestamp"], errors="coerce", utc=True)
            x["purchase_month"] = timestamp.dt.month.astype("float64")
            x = x.drop(columns=["order_purchase_timestamp"])
            features = ["purchase_month" if value == "order_purchase_timestamp" else value for value in features]
        x = x.replace([float("inf"), float("-inf")], pd.NA)
        y = sample["sla_breach"].astype(int)
        if y.value_counts().min() < 2:
            raise ValueError("too few examples in the minority SLA class")
        # Classify by actual values/dtype, including pandas CategoricalDtype. Otherwise
        # strings such as state codes ("MG") can fall into the numeric median imputer.
        numeric = [name for name in features if pd.api.types.is_numeric_dtype(x[name])]
        categorical = [name for name in features if name not in numeric]
        for name in numeric:
            x[name] = pd.to_numeric(x[name], errors="coerce")
        for name in categorical:
            x[name] = x[name].astype(object).where(x[name].notna(), float("nan"))
        transformers = []
        if numeric:
            transformers.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric))
        if categorical:
            transformers.append(("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="(missing)")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=25)),
            ]), categorical))
        model = Pipeline([
            ("prep", ColumnTransformer(transformers=transformers, remainder="drop")),
            ("classifier", RandomForestClassifier(
                n_estimators=30, max_depth=7, min_samples_leaf=15,
                class_weight="balanced_subsample", random_state=42, n_jobs=1,
            )),
        ])
        x_train, x_valid, y_train, y_valid = train_test_split(
            x, y, test_size=0.25, random_state=42, stratify=y
        )
        model.fit(x_train, y_train)
        probabilities = model.predict_proba(x_valid)[:, 1]
        auc = float(roc_auc_score(y_valid, probabilities))
        result["validation_auc"] = auc
        if auc < 0.60:
            result["model_suppressed"] = True
            result["model_quality_tag"] = "low_explanatory_power"
            result["feature_importance"] = []
            result["importance_method"] = "low_explanatory_power (holdout ROC-AUC < 0.60)"
            result["warnings"].append(
                f"Low explanatory power: held-out predictive signal is insufficient (Holdout ROC-AUC = {auc:.3f} < 0.60); "
                "suppressed from top predictive drivers."
            )
        else:
            perm = permutation_importance(
                model, x_valid, y_valid, scoring="roc_auc", n_repeats=2,
                random_state=42, n_jobs=1,
            )
            result["feature_importance"] = [
                {"feature": str(features[index]), "mean_roc_auc_drop": float(perm.importances_mean[index]),
                 "std_roc_auc_drop": float(perm.importances_std[index]), "model_validation_auc": auc}
                for index in perm.importances_mean.argsort()[::-1]
            ]
            result["importance_method"] = "permutation importance on held-out rows; ROC AUC"
            result["warnings"].append("Feature importance is predictive association, not causal attribution; delivery outcome fields were excluded to reduce leakage.")
    except ImportError:
        result["warnings"].append("scikit-learn missing; install requirements.txt to enable permutation feature importance.")
    except Exception as exc:
        result["warnings"].append(f"Feature importance skipped: {type(exc).__name__}: {exc}")
    return result
