# Data Analysis Engineering Standards

This document defines the production rules for ingestion, profiling, analysis, Ask AI, and every published analyst artifact. These rules apply to every domain and schema; implementations must infer meaning from observed data and verified evidence.

## 1. One canonical metrics registry and release gate

- `metrics_registry.json` is the single canonical source for cross-artifact headline values, including canonical metric totals, country or segment shares, periods, and reconciliation bridges. Consumers may format or filter those values but must not independently redefine them.
- `qa_gate` must reconcile the registry and its source evidence against the Executive Brief, KPI definitions and cards, XLSX, PDF, DOCX, PPTX, offline HTML, and React dashboard payload/UI. The gate records the artifact-level result and fails closed on a missing, non-finite, contradictory, or untraceable headline value.
- Every public artifact must retain metric labels, units, denominator/scope, source lineage, and applicable caveats. A display change must not change the underlying value or aggregation.
- Machine-readable JSON is serialized with non-finite numbers converted to `null`; strict validation uses `allow_nan=False`.

## 2. Domain-neutral units and currency

- Infer currency only from monetary evidence: explicit configuration/domain metadata, currency-specific field tokens, a currency column, source value symbols, or workbook number formats. A country value alone (including `US`) is not monetary evidence and must never trigger a guessed `USD`.
- When currency evidence is absent, publish a blank currency code and currency-neutral values. UI formatters, axis labels, tooltips, KPI tiles, bridges, and narrative cards must not synthesize a currency symbol or stringify missing currency as `undefined` or `null`.
- Infer physical units and rate semantics from names, values, and metadata. Physical rates such as heart rate, glucose measurements, temperature, and speed must not be relabeled as percentages because they are continuous or because their values happen to fall in a familiar range.
- Percentages require an explicit percentage/rate meaning and a documented denominator. Keep physical units, unitless ratios, percentages, counts, and currency separate through calculations and display.
- Protect continuous floating-point measurements from identifier classification. Identifier decisions use semantic evidence, key behavior, and value structure; decimals alone do not make a field an identifier.

## 3. Population, identifiers, deduplication, and quarantine

- Compute population statistics over the full eligible population with DuckDB, using `quantile_cont` for continuous quantiles. A bounded preview or sample may support display and profiling, but it must not replace full-population counts, sums, quantiles, or reconciliation totals.
- Exclude identifiers, keys, postal codes, coordinates, and other non-additive fields from correlations, sums, averages, and business KPI selection unless an explicitly defined measure makes that operation valid.
- Deduplicate with the strongest observed business key and preserve an audit trail of duplicate counts and decisions. Do not treat equal measures, timestamps, or arbitrary row similarity as proof that two business events are duplicates.
- Quarantine rules are domain-gated and evidence-backed. A retail return or cancellation rule must not remove a clinical observation, ledger debit, sensor reading, survey response, or other non-retail record. Record the rule, affected rows, and metric impact.
- Joins must validate key uniqueness, coverage, and expected grain before aggregation. Block many-to-many fanout when it can inflate results; retain the relationship evidence and any join exclusions.

## 4. Ask AI schema and SQL safety

- Route questions from the active run's verified schema and available analytical capabilities. If a referenced column, table, or operation is absent, refuse explicitly and identify the missing capability; never fall through to a generic template that invents an answer.
- Calculate numeric evidence deterministically in Python or DuckDB and provide structured results to the language model. The model may explain verified results but may not perform or invent dataset arithmetic.
- Analytical SQL is read-only. Validate a single `SELECT` statement against the active run's allow-listed tables and columns; reject DDL, DML, pragmas, attachment, external file access, multi-statement input, and unsafe functions. Disable DuckDB external access for query execution and apply bounded execution time, result rows, and memory.
- Keep table names visible in the Ask AI interface for multi-table runs, including when source files were joined and when some tables remain independently queryable.

## 5. Runtime and payload budgets

- Bound DuckDB by no more than 60% of the cgroup or system memory budget, leaving headroom for Python, the API, reports, and serialization. Configure a writable DuckDB temp directory so eligible operators can spill to disk. On a container with 600 MiB RAM or less, cap DuckDB at 256 MiB, enable disk spill, and reject uploads above 25 MiB or 100,000 data rows with HTTP 413 before starting the analytical worker.
- Bound concurrency and intermediate frames for the available container size. Prefer streaming, DuckDB scans, and bounded output over full-file materialization where possible.
- Serialize browser dashboard records to a measured byte budget as well as a row limit. Never ship an unbounded high-cardinality dimension or raw sensitive/free-text field simply because it is present in the source.
- Hide date filters and period comparisons when a valid date key and periods are unavailable. Pure numeric and pure categorical datasets must still render a stable empty state or the applicable cards without undefined property reads.

## 6. Release verification

- Preserve ingestion guards, API authentication, durable job state, PII controls, read-only SQL validation, and canonical registry reconciliation when changing the pipeline.
- Add regression coverage for discovered edge cases without weakening existing assertions. Run the tests covering changed modules and the requested full suite before release, plus the frontend production build.
- Exercise representative real datasets in isolated temporary directories. Verify the release gate, schema refusals, strict JSON serialization, and cross-artifact agreement before claiming a dataset is production-verified.
