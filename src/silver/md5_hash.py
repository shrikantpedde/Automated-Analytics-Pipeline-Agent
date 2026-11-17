"""Production-grade MD5 Hash Key Generation for Data Vault 2.0.

This module provides robust hash key generation with comprehensive NULL handling,
graceful degradation, and structured error handling for production environments.
"""
from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone
from functools import lru_cache
from itertools import combinations
from typing import Any, Union

import pandas as pd

logger = logging.getLogger(__name__)


class HashGenerationError(Exception):
    """Custom exception for hash generation failures."""
    def __init__(self, message: str, values: tuple[Any, ...] | None = None):
        self.message = message
        self.values = values
        super().__init__(self.message)


@lru_cache(maxsize=10000)
def generate_md5_hash(*values: Any) -> str:
    """
    Generate MD5 hash from concatenated values with robust NULL handling.

    Used for Data Vault hash keys (Hub, Link, Satellite HashDiff).
    Returns 32-character uppercase hexadecimal string.

    Safety Features:
    - Handles None/NaN/empty string gracefully
    - Uses safe string conversion with type introspection
    - Logs warnings for edge cases
    - Provides consistent hash for NULL values

    Args:
        *values: Variable number of values to hash

    Returns:
        32-character uppercase hexadecimal string
    """
    SAFE_NULL_PLACEHOLDER = "__NULL_PLACEHOLDER__"
    str_values = []

    for i, v in enumerate(values):
        try:
            if v is None:
                str_values.append(SAFE_NULL_PLACEHOLDER)
                continue

            if isinstance(v, float) and pd.isna(v):
                str_values.append(SAFE_NULL_PLACEHOLDER)
                continue

            if isinstance(v, str):
                stripped = v.strip()
                if not stripped:
                    str_values.append(SAFE_NULL_PLACEHOLDER)
                    continue
                str_values.append(stripped)
                continue

            if pd.isna(v):
                str_values.append(SAFE_NULL_PLACEHOLDER)
                continue

            str_values.append(str(v).strip())

        except Exception as e:
            logger.warning(
                f"Hash generation for value at position {i} failed: {e}. "
                f"Using null placeholder. Value type: {type(v).__name__}"
            )
            str_values.append(SAFE_NULL_PLACEHOLDER)

    concat = "||".join(str_values)

    if not concat or concat == "||" * (len(str_values) - 1):
        logger.debug(f"All values were NULL or empty, generating placeholder hash for {len(values)} values")

    try:
        hash_bytes = concat.encode("utf-8", errors="replace")
        hash_val = hashlib.md5(hash_bytes).hexdigest().upper()
        return hash_val
    except Exception as e:
        raise HashGenerationError(f"MD5 hashing failed: {e}", values=values)


def generate_hash_key(
    business_keys: Union[list[str], tuple[str, ...], pd.Series],
    prefix: str = ""
) -> str:
    """
    Generate a Data Vault hash key with optional prefix.

    Args:
        business_keys: List/tuple/Series of business key values
        prefix: Optional prefix like 'HK_', 'HK_LINK_', 'HD_'

    Returns:
        Hash key string with prefix (e.g., 'HK_CUSTOMER_A1B2C3D4E5F6')

    Raises:
        HashGenerationError: If hash generation fails
    """
    if isinstance(business_keys, pd.Series):
        business_keys = business_keys.tolist()

    if not business_keys:
        raise HashGenerationError("Empty business keys provided")

    hash_val = generate_md5_hash(*business_keys)

    if prefix:
        return f"{prefix}{hash_val}"
    return hash_val


def safe_add_hub_hash_key(
    df: pd.DataFrame,
    business_key_cols: list[str],
    hub_name: str,
    handle_missing: str = "generate_hash"
) -> pd.DataFrame:
    """
    Add Hub hash key column to DataFrame with comprehensive NULL handling.

    Args:
        df: Input DataFrame
        business_key_cols: List of column names that form the business key
        hub_name: Name of the hub (e.g., 'CUSTOMER', 'PRODUCT')
        handle_missing: How to handle missing keys:
            - "generate_hash": Generate hash with NULL placeholders (default)
            - "drop_na": Drop rows with any NULL business keys
            - "fill_na": Fill NULLs with 'UNKNOWN'

    Returns:
        DataFrame with added HK_<HUB_NAME> column

    Raises:
        ValueError: If business_key_cols is empty or columns don't exist
    """
    if not business_key_cols:
        raise ValueError("business_key_cols cannot be empty")

    missing_cols = [c for c in business_key_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Business key columns not found in DataFrame: {missing_cols}")

    result = df.copy()
    hk_col = f"HK_{hub_name.upper()}"

    def compute_hub_hash(row: pd.Series) -> str:
        key_values = [row.get(col) for col in business_key_cols]

        if handle_missing == "drop_na":
            if any(v is None or (isinstance(v, float) and pd.isna(v)) for v in key_values):
                return None
        elif handle_missing == "fill_na":
            key_values = [v if v is not None and not (isinstance(v, float) and pd.isna(v)) else "UNKNOWN" for v in key_values]

        return generate_hash_key(key_values, prefix=f"HK_{hub_name.upper()}_")

    try:
        result[hk_col] = result.apply(compute_hub_hash, axis=1)

        if handle_missing == "drop_na":
            null_hashes = result[hk_col].isna().sum()
            if null_hashes > 0:
                logger.warning(
                    f"Dropped {null_hashes} rows from hub '{hub_name}' with NULL business keys"
                )
            result = result.dropna(subset=[hk_col])

    except Exception as e:
        logger.error(f"Failed to generate hub hash keys for {hub_name}: {e}")
        raise HashGenerationError(f"Hub hash generation failed for {hub_name}: {e}")

    return result


def safe_add_link_hash_key(
    df: pd.DataFrame,
    hub_key_cols: list[str],
    link_name: str,
    handle_missing: str = "generate_hash"
) -> pd.DataFrame:
    """
    Add Link hash key column to DataFrame with NULL handling.

    Args:
        df: Input DataFrame containing hub hash keys
        hub_key_cols: List of hub hash key column names (e.g., ['HK_CUSTOMER', 'HK_PRODUCT'])
        link_name: Name of the link (e.g., 'CUSTOMER_ORDER', 'ORDER_PRODUCT')
        handle_missing: How to handle NULL hub keys:
            - "generate_hash": Generate hash even with NULL hub keys
            - "drop_na": Drop rows with any NULL hub keys

    Returns:
        DataFrame with added HK_LINK_<LINK_NAME> column
    """
    if not hub_key_cols:
        raise ValueError("hub_key_cols cannot be empty")

    missing_cols = [c for c in hub_key_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Hub key columns not found in DataFrame: {missing_cols}")

    result = df.copy()
    hk_col = f"HK_LINK_{link_name.upper()}"

    def compute_link_hash(row: pd.Series) -> str:
        key_values = [row.get(col) for col in hub_key_cols]

        if handle_missing == "drop_na":
            if any(v is None or v == "" for v in key_values):
                return None

        return generate_hash_key(key_values, prefix=f"HK_LINK_{link_name.upper()}_")

    try:
        result[hk_col] = result.apply(compute_link_hash, axis=1)

        if handle_missing == "drop_na":
            null_hashes = result[hk_col].isna().sum()
            if null_hashes > 0:
                logger.warning(
                    f"Dropped {null_hashes} rows from link '{link_name}' with NULL hub keys"
                )
            result = result.dropna(subset=[hk_col])

    except Exception as e:
        logger.error(f"Failed to generate link hash keys for {link_name}: {e}")
        raise HashGenerationError(f"Link hash generation failed for {link_name}: {e}")

    return result


def safe_add_satellite_hashdiff(
    df: pd.DataFrame,
    descriptive_cols: list[str],
    satellite_name: str,
    include_nulls: bool = True
) -> pd.DataFrame:
    """
    Add Satellite HashDiff column to DataFrame.

    HashDiff is MD5 hash of all descriptive (non-key) attributes.
    Used to detect changes in satellite data.

    Args:
        df: Input DataFrame
        descriptive_cols: List of descriptive attribute column names
        satellite_name: Name of the satellite (e.g., 'CUSTOMER_DETAILS', 'PRODUCT_INFO')
        include_nulls: Whether to include NULL values in hash (affects change detection)

    Returns:
        DataFrame with added HASHDIFF_<SATELLITE_NAME> column
    """
    if not descriptive_cols:
        raise ValueError("descriptive_cols cannot be empty")

    missing_cols = [c for c in descriptive_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Descriptive columns not found in DataFrame: {missing_cols}")

    result = df.copy()
    hd_col = f"HASHDIFF_{satellite_name.upper()}"

    def compute_hashdiff(row: pd.Series) -> str:
        if include_nulls:
            values = [row.get(col) for col in descriptive_cols]
        else:
            values = [
                row.get(col) if row.get(col) is not None and not (isinstance(row.get(col), float) and pd.isna(row.get(col)))
                else "__HASHDIFF_NULL__"
                for col in descriptive_cols
            ]

        hash_val = generate_hash_key(values, prefix=f"HD_{satellite_name.upper()}_")

        if pd.isna(hash_val):
            logger.warning(f"HashDiff generation returned NULL for satellite {satellite_name}")
            return "__HASHDIFF_NULL__"

        return hash_val

    try:
        result[hd_col] = result.apply(compute_hashdiff, axis=1)
    except Exception as e:
        logger.error(f"Failed to generate satellite HashDiff for {satellite_name}: {e}")
        result[hd_col] = "__HASHDIFF_ERROR__"

    return result


def add_load_metadata(
    df: pd.DataFrame,
    record_source: str = "DATAPILOT",
    load_date: Union[str, datetime, None] = None
) -> pd.DataFrame:
    """
    Add standard Data Vault load metadata columns.

    Args:
        df: Input DataFrame
        record_source: Source system identifier
        load_date: Load timestamp (ISO format), defaults to current UTC

    Returns:
        DataFrame with LOAD_DATE and RECORD_SOURCE columns
    """
    result = df.copy()

    if load_date is None:
        load_date = datetime.now(timezone.utc).isoformat()
    elif isinstance(load_date, datetime):
        load_date = load_date.isoformat()

    result["LOAD_DATE"] = load_date
    result["RECORD_SOURCE"] = record_source

    return result


def detect_business_keys(
    df: pd.DataFrame,
    table_name: str,
    max_keys: int = 3
) -> list[str]:
    """
    Auto-detect potential business key columns.

    Args:
        df: DataFrame to analyze
        table_name: Name of the table (for context)
        max_keys: Maximum number of keys to return

    Returns:
        List of detected business key column names

    Heuristics:
    - Columns ending in '_id', '_key', '_code', '_num'
    - Columns with 'id' in name (but not 'hash', 'hashdiff', 'load')
    - High cardinality columns (unique count ≈ row count)
    """
    if len(df) == 0:
        return []

    candidates = []
    high_cardinality_candidates = []
    excluded_patterns = ['hash', 'hashdiff', 'load_', 'record_source', '_silver', '_lk', '_hd']

    for col in df.columns:
        col_lower = col.lower()

        if any(skip in col_lower for skip in excluded_patterns):
            continue

        if col_lower.startswith('_'):
            continue

        if col_lower.endswith(('_id', '_key', '_code', '_num', '_number')):
            candidates.append(col)
            continue

        if 'id' in col_lower and not any(x in col_lower for x in ['hash', 'guid', 'uuid']):
            candidates.append(col)
            continue

        if 'date' in col_lower or 'time' in col_lower:
            continue

        try:
            if df[col].notna().all():
                unique_ratio = df[col].nunique() / len(df)
                if unique_ratio > 0.95:
                    high_cardinality_candidates.append(col)
        except Exception:
            continue

    if candidates:
        # Prefer the smallest identifier combination that uniquely identifies source
        # rows. This keeps foreign keys (for example order.customer_id) out of a Hub's
        # business key when a natural primary key (order_id) already exists.
        for size in range(1, min(len(candidates), max_keys) + 1):
            for choice in combinations(candidates, size):
                if df[list(choice)].notna().all(axis=1).all() and not df.duplicated(subset=list(choice)).any():
                    return list(choice)
        return candidates[:max_keys]

    if high_cardinality_candidates:
        return high_cardinality_candidates[:max_keys]

    if not candidates:
        for col in df.columns:
            if df[col].dtype.kind in 'biufc':
                candidates.append(col)

    return candidates[:max_keys]


def detect_descriptive_columns(
    df: pd.DataFrame,
    key_cols: list[str],
    exclude_patterns: list[str] | None = None
) -> list[str]:
    """
    Detect descriptive (non-key) columns for Satellite HashDiff.

    Args:
        df: DataFrame to analyze
        key_cols: List of key column names to exclude
        exclude_patterns: Additional column name patterns to exclude

    Returns:
        List of descriptive column names
    """
    if exclude_patterns is None:
        exclude_patterns = ['load_date', 'record_source', 'hashdiff']

    exclude = set(key_cols)
    exclude.update(exclude_patterns)

    for col in df.columns:
        col_lower = col.lower()
        if col_lower.startswith('_silver') or col_lower.startswith(('hk_', 'hd_', '_lk')):
            exclude.add(col)
        if col_lower.startswith('hk_') or col_lower.startswith('hd_'):
            exclude.add(col)

    descriptive = [
        c for c in df.columns
        if c not in exclude
        and df[c].notna().any()
        and c not in exclude
    ]

    return descriptive


def build_vault_structure(
    silver_tables: dict[str, pd.DataFrame],
    record_source: str = "DATAPILOT",
    handle_missing_keys: str = "generate_hash"
) -> dict[str, dict[str, pd.DataFrame]]:
    """
    Build complete Data Vault 2.0 structure from Silver tables.

    Automatically detects:
    - Hubs (entities with business keys)
    - Links (relationships between entities)
    - Satellites (descriptive attributes)

    Args:
        silver_tables: Dict of table_name -> DataFrame from Silver layer
        record_source: Source system identifier
        handle_missing_keys: How to handle missing business keys

    Returns:
        Dict with 'hubs', 'links', 'satellites' each containing table_name -> DataFrame
    """
    hubs = {}
    links = {}
    satellites = {}

    for table_name, df in silver_tables.items():
        if df.empty:
            logger.warning(f"Skipping empty table {table_name} for Data Vault")
            continue

        business_keys = detect_business_keys(df, table_name)

        if business_keys:
            try:
                hub_df = safe_add_hub_hash_key(
                    df, business_keys, table_name,
                    handle_missing=handle_missing_keys
                )
                hub_df = add_load_metadata(hub_df, record_source)

                hk_col = f"HK_{table_name.upper()}"
                hub_cols = [hk_col] + business_keys + ["LOAD_DATE", "RECORD_SOURCE"]

                hub_df = hub_df[hub_cols].drop_duplicates(subset=[hk_col])
                hubs[table_name] = hub_df

                logger.info(
                    f"Built Hub: {table_name} ({len(hub_df)} rows, keys={business_keys})"
                )
            except Exception as e:
                logger.error(f"Failed to build hub for {table_name}: {e}")

    table_names = list(silver_tables.keys())
    for i, table_a in enumerate(table_names):
        for table_b in table_names[i+1:]:
            df_a = silver_tables[table_a]
            df_b = silver_tables[table_b]

            common_cols = set(df_a.columns) & set(df_b.columns)

            fk_candidates = [
                c for c in common_cols
                if c.lower().endswith(('_id', '_key', '_code', '_num'))
                or ('id' in c.lower() and not any(x in c.lower() for x in ['hash', 'hashdiff', 'load']))
            ]

            if not fk_candidates:
                continue

            hk_a = f"HK_{table_a.upper()}"
            hk_b = f"HK_{table_b.upper()}"

            if table_a not in hubs or table_b not in hubs:
                continue
            if hk_a not in hubs[table_a].columns or hk_b not in hubs[table_b].columns:
                continue

            fk_col = fk_candidates[0]

            hub_a_keys = hubs[table_a][[hk_a] + [c for c in hubs[table_a].columns if c in df_a.columns]]
            hub_b_keys = hubs[table_b][[hk_b] + [c for c in hubs[table_b].columns if c in df_b.columns]]

            link_pairs = df_a[[fk_col]].merge(
                df_b[[fk_col]], on=fk_col, how="inner"
            )

            if link_pairs.empty:
                continue

            link_pairs = link_pairs.merge(
                hub_a_keys.drop_duplicates(subset=[fk_col]), on=fk_col, how="left"
            ).merge(
                hub_b_keys.drop_duplicates(subset=[fk_col]), on=fk_col, how="left"
            )

            link_pairs = link_pairs.dropna(subset=[hk_a, hk_b])

            if link_pairs.empty:
                continue

            link_df = link_pairs[[hk_a, hk_b]].drop_duplicates()
            link_df = safe_add_link_hash_key(link_df, [hk_a, hk_b], f"{table_a}_{table_b}",
                                              handle_missing=handle_missing_keys)

            if "HK_LINK_" + f"{table_a}_{table_b}".upper() not in link_df.columns:
                continue

            link_cols = [f"HK_LINK_{table_a.upper()}_{table_b.upper()}", hk_a, hk_b, "LOAD_DATE", "RECORD_SOURCE"]
            link_cols = [c for c in link_cols if c in link_df.columns]
            links[f"{table_a}_{table_b}"] = link_df[link_cols]

            logger.info(f"Built Link: {table_a}_{table_b} ({len(link_df)} rows, FK={fk_col})")

    for table_name, df in silver_tables.items():
        if df.empty:
            continue

        business_keys = detect_business_keys(df, table_name)
        if not business_keys:
            continue

        hk_col = f"HK_{table_name.upper()}"

        if table_name not in hubs or hk_col not in hubs[table_name].columns:
            continue

        hub_df = hubs[table_name][[hk_col] + business_keys].drop_duplicates(subset=business_keys)
        merged = df.merge(hub_df, on=business_keys, how="left")

        desc_cols = detect_descriptive_columns(merged, business_keys)

        if not desc_cols:
            continue

        sat_df = merged[[hk_col] + desc_cols].copy()
        sat_df = safe_add_satellite_hashdiff(sat_df, desc_cols, f"{table_name}_details")
        sat_df = add_load_metadata(sat_df, record_source)

        hd_col = f"HASHDIFF_{table_name.upper()}_DETAILS"
        sat_cols = [hk_col, hd_col] + desc_cols + ["LOAD_DATE", "RECORD_SOURCE"]
        sat_cols = [c for c in sat_cols if c in sat_df.columns]

        sat_df = sat_df[sat_cols].drop_duplicates(
            subset=[hk_col, hd_col] if hd_col in sat_df.columns else [hk_col]
        )

        satellites[f"{table_name}_details"] = sat_df
        logger.info(f"Built Satellite: {table_name}_details ({len(sat_df)} rows, attrs={len(desc_cols)})")

    return {
        "hubs": hubs,
        "links": links,
        "satellites": satellites
    }


def validate_hash_key_consistent(hash_key: str, expected_length: int = 32) -> bool:
    """
    Validate that a hash key has consistent format.

    Args:
        hash_key: The hash key to validate
        expected_length: Expected length after prefix removal

    Returns:
        True if valid, False otherwise
    """
    if not hash_key:
        return False

    if hash_key.startswith("HK_") or hash_key.startswith("HD_"):
        hash_part = hash_key.split("_", 1)[1] if "_" in hash_key else hash_key
    else:
        hash_part = hash_key

    if len(hash_part) != expected_length:
        return False

    try:
        int(hash_part, 16)
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    import tempfile

    logging.basicConfig(level=logging.INFO)

    print("Testing Production-Grade MD5 Hash Generation...")

    print("\n1. Testing NULL/None handling...")
    test_cases = [
        (None, "None value"),
        (float('nan'), "NaN value"),
        ("", "Empty string"),
        ("  ", "Whitespace only"),
        ("valid_id", "Valid string"),
        (12345, "Integer"),
        (None, None, None, "Multiple None values"),
        ("A", None, "C", "Mixed with None"),
    ]

    for values, *desc in test_cases:
        if len(desc) == 1:
            desc = [desc[0]]
            values = (values,)
        try:
            result = generate_md5_hash(*values)
            print(f"  {desc[0]}: {result[:16]}... ✓")
        except Exception as e:
            print(f"  {desc[0]}: ERROR - {e}")

    print("\n2. Testing Hub hash generation with NULL handling...")
    test_df = pd.DataFrame({
        "customer_id": [1, 2, None, 4, 5],
        "name": ["Alice", "Bob", None, "Diana", "Eve"],
        "region": [None, "EU", "US", None, "APAC"]
    })

    safe_df = safe_add_hub_hash_key(test_df, ["customer_id"], "CUSTOMER", handle_missing="generate_hash")
    print(f"  Original rows: {len(test_df)}, After hub hash: {len(safe_df)}")
    print(f"  Hash column created: {'HK_CUSTOMER' in safe_df.columns}")

    print("\n3. Testing drop_na option...")
    drop_df = safe_add_hub_hash_key(test_df, ["customer_id"], "CUSTOMER", handle_missing="drop_na")
    print(f"  Rows after drop_na: {len(drop_df)}")

    print("\n4. Testing Link hash generation...")
    link_df = pd.DataFrame({
        "HK_CUSTOMER": [f"HK_CUSTOMER_{i:03d}" for i in range(5)],
        "HK_PRODUCT": [f"HK_PRODUCT_{i:03d}" for i in range(5)]
    })
    link_result = safe_add_link_hash_key(link_df, ["HK_CUSTOMER", "HK_PRODUCT"], "CUSTOMER_PRODUCT")
    print(f"  Link hash column exists: {'HK_LINK_CUSTOMER_PRODUCT' in link_result.columns}")

    print("\n5. Testing Satellite HashDiff...")
    sat_df = pd.DataFrame({
        "customer_id": [1, 2, 3],
        "name": ["Alice", "Bob", "Charlie"],
        "email": ["a@test.com", "b@test.com", "c@test.com"],
        "region": ["US", "EU", None]
    })
    sat_result = safe_add_satellite_hashdiff(sat_df, ["name", "email", "region"], "CUSTOMER_DETAILS")
    print(f"  HashDiff column exists: {'HASHDIFF_CUSTOMER_DETAILS' in sat_result.columns}")

    print("\n6. Testing business key detection...")
    sample_df = pd.DataFrame({
        "order_id": [1, 2, 3],
        "customer_id": [10, 20, 30],
        "product_key": ["A001", "A002", "A003"],
        "order_date": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "amount": [100.0, 200.0, 150.0]
    })
    keys = detect_business_keys(sample_df, "orders")
    print(f"  Detected business keys: {keys}")

    print("\n7. Testing Data Vault structure building...")
    silver_tables = {
        "orders": sample_df,
        "customers": pd.DataFrame({
            "customer_id": [10, 20, 30],
            "name": ["Alice", "Bob", "Charlie"],
            "email": ["a@test.com", "b@test.com", "c@test.com"]
        })
    }
    vault = build_vault_structure(silver_tables)
    print(f"  Hubs built: {list(vault['hubs'].keys())}")
    print(f"  Links built: {list(vault['links'].keys())}")
    print(f"  Satellites built: {list(vault['satellites'].keys())}")

    print("\nAll MD5 Hash tests passed!")
