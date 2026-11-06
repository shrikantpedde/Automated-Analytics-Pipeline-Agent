"""CLI runner for DataPilot AI data engineering pipeline."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from agent.config import load_settings

try:
    from dataclasses import replace as dataclass_replace
except ImportError:
    from dataclasses import dataclass, replace as _replace
    def replace(obj, **kwargs):
        return obj.__class__(**{**obj.__dict__, **kwargs})


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser with subcommands."""
    p = argparse.ArgumentParser(
        description="DataPilot AI Data Engineering Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Legacy single-file mode
  python main.py data.csv

  # Full pipeline mode
  python main.py run --input-dir data --output-dir out --config config/pipeline.yaml

  # Ingest only
  python main.py ingest --input-dir data --output-dir out

  # Transform only
  python main.py transform --input-parquet data.parquet --output-dir out

  # Quality check only
  python main.py quality --input-parquet data.parquet --config config/pipeline.yaml

  # Help
  python main.py --help
        """
    )

    # Legacy mode: single positional source file
    p.add_argument("source", nargs="?", help="Single input file (legacy mode)")

    # Common options
    p.add_argument("--out", default="outputs", help="Output root directory")
    p.add_argument("--no-ai", action="store_true", help="Use deterministic processing only")
    p.add_argument("--email", help="Optional recipient email address")
    p.add_argument("--dry-run", action="store_true", help="Validate without full processing")
    p.add_argument("--launch-dashboard", action="store_true", help="Start Streamlit dashboard")
    p.add_argument("--config", help="Pipeline configuration YAML file")

    # Subcommands
    subparsers = p.add_subparsers(dest="command", help="Pipeline subcommands")

    # ingest subcommand
    ingest_parser = subparsers.add_parser("ingest", help="Ingest data files")
    ingest_parser.add_argument("--input-dir", required=True, help="Input directory with data files")
    ingest_parser.add_argument("--output-dir", required=True, help="Output directory for Parquet files")
    ingest_parser.add_argument("--config", help="Pipeline configuration file")

    # transform subcommand
    transform_parser = subparsers.add_parser("transform", help="Transform/ingest Parquet files")
    transform_parser.add_argument("--input-parquet", required=True, help="Input Parquet file or directory")
    transform_parser.add_argument("--output-dir", required=True, help="Output directory")
    transform_parser.add_argument("--config", help="Pipeline configuration file")

    # quality subcommand
    quality_parser = subparsers.add_parser("quality", help="Run quality checks")
    quality_parser.add_argument("--input-parquet", required=True, help="Input Parquet file or directory")
    quality_parser.add_argument("--config", help="Pipeline configuration file")

    # run subcommand (full pipeline)
    run_parser = subparsers.add_parser("run", help="Run full pipeline")
    run_parser.add_argument("--input-dir", required=True, help="Input directory with source files")
    run_parser.add_argument("--output-dir", required=True, help="Output directory for results")
    run_parser.add_argument("--config", help="Pipeline configuration YAML file")

    return p


def run_full_pipeline(
    input_dir: Path,
    output_dir: Path,
    config: dict[str, Any] | None = None,
    settings=None
) -> dict[str, Any]:
    """Run the full data engineering pipeline using new modular architecture."""
    from src.etl.ingestion import ingest_files
    from src.etl.transformation import transform_dataframe
    from src.quality.assertions import run_quality_checks
    from src.etl.load import write_parquet, build_star_schema
    from sql.ddl import generate_ddl

    if config is None:
        from config import get_config
        config = get_config()

    # 1. Ingest
    print(f"Ingesting from: {input_dir}")
    ingested = ingest_files(input_dir, config.get("pipeline", {}).get("ingestion", {}))
    print(f"  Ingested {len(ingested)} tables")

    # 2. Transform
    transformed = {}
    audit_log = []
    for table_name, df in ingested.items():
        print(f"  Transforming: {table_name}")
        clean_df, audit = transform_dataframe(df, table_name, config.get("pipeline", {}).get("transformation", {}))
        transformed[table_name] = clean_df
        audit_log.append({"table": table_name, **audit})

    # 3. Quality checks
    quality_results = {}
    for table_name, df in transformed.items():
        print(f"  Quality check: {table_name}")
        quality_config = {
            "primary_key": config.get("pipeline", {}).get("quality", {}).get("primary_keys", {}).get(table_name),
            "foreign_keys": config.get("pipeline", {}).get("quality", {}).get("foreign_keys", []),
            "null_rate_threshold": config.get("pipeline", {}).get("quality", {}).get("null_rate_threshold", 0.5),
            "retention_threshold": config.get("pipeline", {}).get("quality", {}).get("retention_threshold", 0.8),
        }
        quality_results[table_name] = run_quality_checks(df, table_name, quality_config)

    # Check quality gates
    failed_gates = []
    for table_name, result in quality_results.items():
        if not result.get("overall_passed", True):
            failed_gates.append(table_name)

    if failed_gates:
        print(f"  Quality gates FAILED for: {failed_gates}")
    else:
        print(f"  Quality gates PASSED")

    # 4. Write Parquet outputs
    print(f"Writing outputs to: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    parquet_paths = {}
    for table_name, df in transformed.items():
        out_path = output_dir / f"{table_name}.parquet"
        partition_by = config.get("pipeline", {}).get("storage", {}).get("partition_by", [])
        parquet_paths[table_name] = write_parquet(df, out_path, partition_by=partition_by or None)
        print(f"    {table_name}: {out_path.name}")

    # 5. Generate DDL
    ddl_content = generate_ddl(transformed, [], {})
    ddl_path = output_dir / "schema_ddl.sql"
    ddl_path.write_text(ddl_content, encoding="utf-8")

    return {
        "output_dir": str(output_dir),
        "tables": list(transformed.keys()),
        "parquet_paths": parquet_paths,
        "ddl_path": str(ddl_path),
        "quality_results": quality_results,
        "audit_log": audit_log,
        "failed_gates": failed_gates,
    }


def main(argv: list[str] | None = None) -> int:
    """Main entry point for the CLI."""
    parser = create_parser()
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
        if hasattr(args, 'no_ai') and args.no_ai:
            settings = replace(settings, llm_provider="disabled")

        # Subcommand: ingest
        if args.command == "ingest":
            return _cmd_ingest(args)

        # Subcommand: transform
        if args.command == "transform":
            return _cmd_transform(args)

        # Subcommand: quality
        if args.command == "quality":
            return _cmd_quality(args)

        # Subcommand: run (full pipeline)
        if args.command == "run":
            return _cmd_run(args)

        # Legacy mode: check for --input-dir (from legacy args)
        if hasattr(args, 'input_dir') and args.input_dir:
            if args.source:
                raise ValueError("Use either --input-dir or a single positional source file, not both.")
            return _cmd_run_from_args(args)

        # Check for source argument
        if not hasattr(args, 'source') or not args.source:
            parser.print_help()
            raise ValueError("Provide a dataset path, --input-dir, or use --help.")

        # Legacy single-file mode
        return _cmd_legacy(args)

    except (ValueError, FileNotFoundError, RuntimeError, ImportError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


def _cmd_ingest(args) -> int:
    """Handle ingest subcommand."""
    from src.etl.ingestion import ingest_files
    from src.etl.load import write_parquet
    from config import get_config

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    config = get_config(args.config)

    ingested = ingest_files(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for table_name, df in ingested.items():
        out_path = output_dir / f"{table_name}.parquet"
        write_parquet(df, out_path)
        print(f"  Wrote: {out_path}")

    print(f"Output folder: {output_dir}")
    print(f"Generated files: {len(ingested)}")
    return 0


def _cmd_transform(args) -> int:
    """Handle transform subcommand."""
    from src.etl.transformation import transform_dataframe
    from src.etl.load import write_parquet
    from config import get_config

    input_path = Path(args.input_parquet).resolve()
    output_dir = Path(args.output_dir).resolve()
    config = get_config(args.config)

    import pandas as pd
    df = pd.read_parquet(input_path)

    clean_df, audit = transform_dataframe(df, input_path.stem, {})
    out_path = output_dir / "transformed.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(clean_df, out_path)

    print(f"Rows before: {audit['rows_before']}")
    print(f"Rows after: {audit['rows_after']}")
    print(f"Actions: {len(audit['actions'])}")
    return 0


def _cmd_quality(args) -> int:
    """Handle quality subcommand."""
    import pandas as pd
    from src.quality.assertions import run_quality_checks
    from config import get_config

    input_path = Path(args.input_parquet).resolve()
    config = get_config(args.config)

    df = pd.read_parquet(input_path)

    result = run_quality_checks(df, input_path.stem, {})

    if result.get("overall_passed", True):
        print("Quality checks: PASSED")
    else:
        print("Quality checks: FAILED")
        for check, data in result.items():
            if isinstance(data, dict) and not data.get("passed", True):
                print(f"  {check}: {data}")

    return 0 if result.get("overall_passed", True) else 1


def _cmd_run(args) -> int:
    """Handle run subcommand - full pipeline."""
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    config_path = args.config

    result = run_full_pipeline(input_dir, output_dir, config=get_config(config_path))

    print(f"Output folder: {result['output_dir']}")
    print(f"Generated files: {len(result['tables'])}")
    print(f"Quality gate: {'PASSED' if not result['failed_gates'] else 'FAILED'}")
    for path in result.get('parquet_paths', {}).values():
        print(f"  - {Path(path).name}")

    return 0


def _cmd_run_from_args(args) -> int:
    """Handle run from args (backward compatible mode)."""
    from agent.multi_pipeline import run_pipeline as run_multi_pipeline

    result = run_multi_pipeline(
        input_dir=args.input_dir,
        output_dir=args.out,
        memory_limit="2GB",
        min_retention=args.min_retention,
        use_ai=not args.no_ai,
    )
    print(f"Output folder: {result['output_dir']}")
    print(f"Generated files: {len(result['files'])}")
    print(f"Quality gate: {result['quality']['gate_status']}")
    for path in result["files"]:
        print(f"  - {Path(path).name}")
    return 0


def _cmd_legacy(args) -> int:
    """Handle legacy single-file mode."""
    from agent.pipeline import run_pipeline
    from config import get_config

    source = Path(args.source)
    output_dir = Path(args.out)

    config = get_config(args.config)
    settings = load_settings()
    if args.no_ai:
        settings = replace(settings, llm_provider="disabled")

    result = run_pipeline(str(source), str(output_dir), None, settings, args.email, args.dry_run)

    print(f"Completed: {result['rows_before']:,} -> {result['rows_after']:,} rows")
    print(f"Output directory: {result['run_dir']}")
    print("Files created:")
    for filename in result["manifest"]["files"]:
        print(f"  - {filename}")
    if result["email_status"]:
        print(f"Email: {result['email_status']['status']} (inbox delivery is not confirmed)")
    if args.launch_dashboard:
        import subprocess
        subprocess.run([sys.executable, "-m", "streamlit", "run",
                       str(Path(__file__).parent / "agent" / "dashboard.py")],
                       check=True, cwd=str(Path(__file__).parent))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())