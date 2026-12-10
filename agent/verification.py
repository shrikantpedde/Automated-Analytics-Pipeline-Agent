"""Deterministic, metric-scoped verification primitives.

Hard blocks invalidate a calculation and set ``reportable=False``. Soft caveats
describe limitations or exclusions while keeping a valid calculation reportable
on its eligible rows. The module is intentionally independent of any pipeline,
domain, database, or reporting package.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Mapping


FindingKind = Literal["pass", "hard_block", "soft_caveat"]
ResultStatus = Literal["passed", "caveat", "blocked"]

DEFAULT_NULL_CAVEAT_THRESHOLD = 0.05
DEFAULT_NUMERIC_PARSE_THRESHOLD = 0.95


@dataclass(frozen=True)
class ExclusionImpact:
    """Counts and optional metric impact for a documented eligible-row exclusion."""

    rows: int
    metric_impact: float | int | None = None
    reason: str | None = None
    display_impact: str | None = None


@dataclass(frozen=True)
class MetricEvidence:
    """Evidence required to decide whether one result is safe to report.

    ``expected_total`` and ``actual_total`` must be calculated over equivalent
    row scopes. Intentional exclusions belong in ``exclusions`` and are reported
    as caveats; they should not be represented as unexplained reconciliation
    differences.
    """

    metric_name: str
    value: float | int | None = None
    unit: str | None = None
    expected_unit: str | None = None
    units_compatible: bool | None = None
    formula: str | None = None
    formula_is_derived: bool = False
    formula_valid: bool | None = None
    formula_assumptions: tuple[str, ...] = ()
    join_used: bool = False
    join_cardinality: str | None = None
    join_fanout: bool = False
    expected_numeric: bool = False
    numeric_parse_rate: float | None = None
    numeric_parse_failure_rows: int = 0
    unexpected_null_rows: int = 0
    unexpected_null_rate: float = 0.0
    missing_entity_rows: int = 0
    missing_entity_rate: float = 0.0
    entity_dependent: bool = False
    exclusions: Mapping[str, ExclusionImpact | int] = field(default_factory=dict)
    expected_total: float | None = None
    actual_total: float | None = None
    reconciliation_required: bool = False
    reconciliation_tolerance: float = 1e-6


@dataclass(frozen=True)
class VerificationFinding:
    code: str
    kind: FindingKind
    message: str
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VerificationResult:
    metric_name: str
    status: ResultStatus
    reportable: bool
    findings: tuple[VerificationFinding, ...]

    @property
    def hard_blocks(self) -> tuple[VerificationFinding, ...]:
        return tuple(item for item in self.findings if item.kind == "hard_block")

    @property
    def caveats(self) -> tuple[VerificationFinding, ...]:
        return tuple(item for item in self.findings if item.kind == "soft_caveat")

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible verification metadata."""
        return _json_safe(asdict(self))


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _rate(value: float, label: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0 or parsed > 1.0:
        raise ValueError(f"{label} must be a finite proportion between 0 and 1")
    return parsed


def verify_metric(
    evidence: MetricEvidence,
    *,
    null_caveat_threshold: float = DEFAULT_NULL_CAVEAT_THRESHOLD,
    numeric_parse_threshold: float = DEFAULT_NUMERIC_PARSE_THRESHOLD,
) -> VerificationResult:
    """Verify one KPI or analysis output without conflating caveats and blocks.

    Examples of hard blocks are N:M/fan-out joins, incompatible or unverified
    units on derived formulas, failed numeric parsing, invalid formulas, and
    unexplained reconciliation differences. Missing entities, unexpected nulls,
    explicit formula assumptions, and eligible-row exclusions are caveats.
    """
    if not evidence.metric_name.strip():
        raise ValueError("metric_name must be non-empty")
    null_threshold = _rate(null_caveat_threshold, "null_caveat_threshold")
    parse_threshold = _rate(numeric_parse_threshold, "numeric_parse_threshold")
    findings: list[VerificationFinding] = []

    def add(code: str, kind: FindingKind, message: str, **details: Any) -> None:
        findings.append(VerificationFinding(code, kind, message, details))

    if evidence.value is None:
        add("metric_value_missing", "hard_block", "The metric is blocked because no finite result value was produced.")
    else:
        try:
            value = float(evidence.value)
        except (TypeError, ValueError, OverflowError):
            value = math.nan
        if not math.isfinite(value):
            add("metric_value_nonfinite", "hard_block", "The metric is blocked because its result value is not finite.", value=evidence.value)
        else:
            add("metric_value_valid", "pass", "The metric result is finite.")

    cardinality = (evidence.join_cardinality or "").casefold().replace(" ", "")
    if evidence.join_used and not cardinality:
        add("join_cardinality_unverified", "hard_block", "The metric is blocked because a used join has no validated cardinality.")
    elif cardinality in {"n:m", "m:n", "many-to-many", "manytomany", "many_many"}:
        add("many_to_many_join", "hard_block", "The metric is blocked because its join has N:M cardinality.", cardinality=evidence.join_cardinality)
    elif evidence.join_fanout:
        add("join_fanout", "hard_block", "The metric is blocked because the join multiplies rows at the metric grain.", cardinality=evidence.join_cardinality)
    elif cardinality:
        add("join_cardinality_checked", "pass", "Join cardinality does not indicate a fan-out for this metric.", cardinality=evidence.join_cardinality)

    if evidence.units_compatible is False:
        add("incompatible_units", "hard_block", "The metric is blocked because its source units are incompatible.", unit=evidence.unit, expected_unit=evidence.expected_unit)
    elif evidence.units_compatible is True:
        add("units_compatible", "pass", "Source units were verified as compatible.", unit=evidence.unit, expected_unit=evidence.expected_unit)
    elif evidence.unit and evidence.expected_unit and evidence.unit.casefold() != evidence.expected_unit.casefold():
        add("unit_mismatch", "hard_block", "The metric is blocked because the declared source and expected units differ.", unit=evidence.unit, expected_unit=evidence.expected_unit)
    elif evidence.formula_is_derived and not evidence.units_compatible:
        add("derived_units_unverified", "hard_block", "The derived metric is blocked because unit compatibility was not established.", unit=evidence.unit, expected_unit=evidence.expected_unit)

    if evidence.formula_valid is False:
        add("invalid_formula", "hard_block", "The metric is blocked because its formula failed validation.", formula=evidence.formula)
    elif evidence.formula_valid is True:
        add("formula_valid", "pass", "The formula passed its configured validation.", formula=evidence.formula)
    if evidence.formula_is_derived and not evidence.formula:
        add("derived_formula_missing", "hard_block", "The derived metric is blocked because its exact formula was not recorded.")
    if evidence.formula_is_derived and evidence.formula_valid is None:
        add("derived_formula_unverified", "hard_block", "The derived metric is blocked because its formula was not validated.", formula=evidence.formula)

    if evidence.expected_numeric:
        if evidence.numeric_parse_rate is None:
            add("numeric_parse_unverified", "hard_block", "The metric is blocked because the numeric parsing step has no verification rate.")
        else:
            parse_rate = _rate(evidence.numeric_parse_rate, "numeric_parse_rate")
            if parse_rate < parse_threshold:
                add(
                    "numeric_parse_failure", "hard_block",
                    "The metric is blocked because the source column did not meet the numeric parse threshold.",
                    parse_rate=round(parse_rate, 6), threshold=parse_threshold,
                    failed_rows=max(0, int(evidence.numeric_parse_failure_rows)),
                )
            else:
                add("numeric_parse_valid", "pass", "The numeric parse rate met the configured threshold.", parse_rate=round(parse_rate, 6))

    if evidence.reconciliation_required and (evidence.expected_total is None or evidence.actual_total is None):
        add("reconciliation_unverified", "hard_block", "The metric is blocked because a required stage reconciliation is incomplete.")
    if evidence.expected_total is not None and evidence.actual_total is not None:
        expected = float(evidence.expected_total)
        actual = float(evidence.actual_total)
        tolerance = float(evidence.reconciliation_tolerance)
        if not all(math.isfinite(item) for item in (expected, actual, tolerance)) or tolerance < 0:
            raise ValueError("reconciliation values must be finite and tolerance must be non-negative")
        difference = actual - expected
        if abs(difference) > tolerance:
            add(
                "reconciliation_mismatch", "hard_block",
                "The metric is blocked because equivalent-scope totals did not reconcile.",
                expected=expected, actual=actual, difference=difference, tolerance=tolerance,
            )
        else:
            add("reconciled", "pass", "Equivalent-scope totals reconciled within tolerance.", expected=expected, actual=actual, difference=difference, tolerance=tolerance)

    null_rate = _rate(evidence.unexpected_null_rate, "unexpected_null_rate")
    if evidence.unexpected_null_rows > 0 and null_rate > null_threshold:
        add(
            "unexpected_null_increase", "soft_caveat",
            "Unexpected nulls exceeded the configured threshold; the metric remains reportable on eligible rows.",
            rows=int(evidence.unexpected_null_rows), rate=round(null_rate, 6), threshold=null_threshold,
        )

    missing_entity_rate = _rate(evidence.missing_entity_rate, "missing_entity_rate")
    if evidence.entity_dependent and evidence.missing_entity_rows > 0:
        add(
            "missing_entity_ids", "soft_caveat",
            "Rows without the required entity identifier are excluded from this entity-level result; the result remains reportable for identified entities.",
            rows=int(evidence.missing_entity_rows), rate=round(missing_entity_rate, 6),
        )

    for label, item in evidence.exclusions.items():
        if isinstance(item, ExclusionImpact):
            rows = int(item.rows)
            impact = item.metric_impact
            reason = item.reason
        else:
            rows, impact, reason = int(item), None, None
        if rows < 0:
            raise ValueError(f"exclusion count for {label!r} cannot be negative")
        if rows == 0:
            continue
        message = f"{rows:,} eligible-row exclusion(s) were applied for {label}; the metric remains reportable on the remaining rows."
        details: dict[str, Any] = {"category": str(label), "rows": rows}
        if impact is not None:
            details["metric_impact"] = impact
            details["impact_quantified"] = True
            rendered_impact = item.display_impact if isinstance(item, ExclusionImpact) and item.display_impact else impact
            message += f" Recorded metric impact: {rendered_impact}."
        else:
            details["metric_impact"] = None
            details["impact_quantified"] = False
            message += " Metric impact was not quantified."
        if reason:
            details["reason"] = reason
            message += f" Reason: {reason}"
        add("eligible_row_exclusion", "soft_caveat", message, **details)

    if evidence.formula_assumptions:
        add(
            "formula_assumptions", "soft_caveat",
            "The formula is reportable with the listed assumptions attached.",
            formula=evidence.formula,
            assumptions=list(evidence.formula_assumptions),
        )

    blocked = any(item.kind == "hard_block" for item in findings)
    caveated = any(item.kind == "soft_caveat" for item in findings)
    status: ResultStatus = "blocked" if blocked else "caveat" if caveated else "passed"
    return VerificationResult(
        metric_name=evidence.metric_name,
        status=status,
        reportable=not blocked,
        findings=tuple(findings),
    )


__all__ = [
    "ExclusionImpact", "MetricEvidence", "VerificationFinding", "VerificationResult",
    "verify_metric",
]
