---
name: bulletproof-testing-and-debugging
description: Use whenever fixing bugs, writing or updating pytest suites, handling edge cases, or verifying pipeline reliability in datapilot-ai.
---

# Root-Cause Debugging & Production Testing Standard

Follow these rules strictly whenever debugging or writing tests:

1. **5-Step Root-Cause Protocol (No Guessing)**
   - Reproduce the exact failure with a minimal test or command before touching production code.
   - Trace the full data flow from input ingestion to final output to find where the invariant actually broke.
   - Fix the underlying logic—never patch symptoms with silent `try/except`, fallback dummy values, or swallowed errors.
   - Never weaken or delete an existing assertion just to make pytest pass unless the business requirement explicitly changed.

2. **Zero Shallow Assertions**
   - Ban weak tests like `assert result is not None` or `assert len(df) > 0` as the sole check.
   - Assert exact computed metrics, schema types, null counts, error messages, and boundary values.

3. **Mandatory Chaos-Dataset Coverage**
   - Every ingestion, profiling, or analytics change must be verified against hostile real-world data conditions:
     - `utf-8-sig` (BOM) and `latin1` encodings, semicolon/tab delimiters, and leading junk rows
     - Currency/formatted strings (`"₹1,25,000.50"`, `"$42.10"`, `"18.5%"`) mixed with nulls
     - Mixed date formats (`DD-MM-YYYY` vs `YYYY/MM/DD`) and unparseable date strings
     - Duplicate column names, whitespace-padded headers, all-null columns, and zero-variance columns
     - Empty DataFrames (0 rows) and single-row DataFrames without ZeroDivisionError or NaN crashes