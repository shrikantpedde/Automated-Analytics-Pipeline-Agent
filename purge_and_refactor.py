#!/usr/bin/env python3
"""Safely consolidate the DataPilot source tree.

Default mode only reports what would change:

    python purge_and_refactor.py

Apply the approved consolidation:

    python purge_and_refactor.py --apply

The script deliberately does not touch .env, credentials, token files, raw data,
or execution outputs.  It creates an audit record in outputs/ when that folder
exists.  Run it from the repository root.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import json
import os
import re
import shutil
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parent

# Root-level implementations are moved to the clean src/ package.  This preserves
# their public APIs while removing ambiguous import locations.
MOVE_MAP: dict[str, str] = {
    "analytics_visualizer.py": "src/visualization/analytics_visualizer.py",
    "analyzer.py": "src/marts/legacy_analyzer.py",
    "build_pipeline.py": "src/pipeline/build_pipeline.py",
    "data_cleaner.py": "src/silver/legacy_cleaner.py",
    "data_loader.py": "src/etl/legacy_loader.py",
    "data_pipeline.py": "src/etl/legacy_pipeline.py",
    "datapilot_engine.py": "src/pipeline/enterprise_engine.py",
    "excel_reporter.py": "src/reporting/excel_reporter.py",
    "olist_script.py": "src/pipeline/olist_pipeline.py",
    "package_deliverables.py": "src/reporting/deliverables.py",
    "report_builder.py": "src/reporting/report_builder.py",
    "report_generator.py": "src/reporting/legacy_report_generator.py",
    "reporter.py": "src/reporting/legacy_reporter.py",
    "visualization_engine.py": "src/visualization/visualization_engine.py",
    "visualizer.py": "src/visualization/visualizer.py",
    "scripts/olist_analytics.py": "src/marts/olist_analytics.py",
}

# Explicit generated/demo files with no importers.  They are not production entry
# points and are intentionally purged instead of moved.
ROOT_DELETE = {
    "generate_outputs.py",
    "industry_analytical_packs.py",
}

# This standalone legacy module has no importers and fails at import time because
# its result classes and pandas/logging imports were never defined.
ORPHAN_FILES = {
    "src/marts/industry_analytical_packs.py",
}

EPHEMERAL_DIRS = {
    "_archive",
    "upgrade_temp",
    "work",
    "logs",
    ".logs",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "frontend/backup_old_ui",
}

EPHEMERAL_FILES = {
    "=0.13,",
}

SKIP_DIR_NAMES = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    ".pnpm-store",
    "dist",
    "outputs",
    "data",
    "sample_data",
    ".streamlit",
}


def is_skipped_dir(name: str) -> bool:
    folded = name.casefold()
    return folded in SKIP_DIR_NAMES or folded.startswith(".venv")

# Updates are intentionally exact.  This avoids altering unrelated code, strings,
# comments, or dynamically constructed module paths.
IMPORT_REWRITES = {
    "import package_deliverables as pkg": "from src.reporting import deliverables as pkg",
    "import data_pipeline as dp": "from src.etl import legacy_pipeline as dp",
    "import analytics_visualizer as viz": "from src.visualization import analytics_visualizer as viz",
    "import report_builder as rep": "from src.reporting import report_builder as rep",
    "from package_deliverables import ": "from src.reporting.deliverables import ",
    "from data_cleaner import ": "from src.silver.legacy_cleaner import ",
    "from report_generator import ": "from src.reporting.legacy_report_generator import ",
    "from excel_reporter import ": "from src.reporting.excel_reporter import ",
    "from analyzer import ": "from src.marts.legacy_analyzer import ",
    "from data_loader import ": "from src.etl.legacy_loader import ",
    "from data_pipeline import ": "from src.etl.legacy_pipeline import ",
    "from datapilot_engine import ": "from src.pipeline.enterprise_engine import ",
    "from visualizer import ": "from src.visualization.visualizer import ",
    "from reporter import ": "from src.reporting.legacy_reporter import ",
    "from visualization_engine import ": "from src.visualization.visualization_engine import ",
    "from scripts.olist_analytics import ": "from src.marts.olist_analytics import ",
    "import scripts.olist_analytics as ": "import src.marts.olist_analytics as ",
    "import scripts.olist_analytics": "import src.marts.olist_analytics",
}

# Relocated modules sometimes derive repository-relative paths from __file__.
# Keep those paths pointed at the repository root after moving the module.
MOVE_CONTENT_REWRITES = {
    "scripts/olist_analytics.py": {
        'Path(__file__).resolve().parents[1] / "data"':
            'Path(__file__).resolve().parents[2] / "data"',
    },
}

PURGED_MODULES = {
    Path(name).stem for name in MOVE_MAP
} | {"generate_outputs", "industry_analytical_packs"}


@dataclass(frozen=True)
class ImportReference:
    path: str
    line: int
    module: str


def relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def project_python_files() -> Iterable[Path]:
    for current, dirs, files in os.walk(ROOT, topdown=True):
        current_path = Path(current)
        rel_parts = current_path.relative_to(ROOT).parts
        if any(is_skipped_dir(part) or part.startswith("_backup_") for part in rel_parts):
            dirs[:] = []
            continue
        dirs[:] = [
            name for name in dirs
            if not is_skipped_dir(name) and not name.startswith("_backup_")
        ]
        for name in files:
            if name.endswith(".py") and not name.endswith("-LAPTOP-16DHNMNB.py"):
                yield current_path / name


def parse_python(path: Path) -> ast.AST:
    try:
        return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except UnicodeDecodeError:
        return ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))


def import_references(files: Iterable[Path], modules: set[str]) -> list[ImportReference]:
    refs: list[ImportReference] = []
    for path in files:
        tree = parse_python(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_module = alias.name.split(".", 1)[0]
                    if root_module in modules:
                        refs.append(ImportReference(relative(path), node.lineno, root_module))
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_module = node.module.split(".", 1)[0]
                if root_module in modules:
                    refs.append(ImportReference(relative(path), node.lineno, root_module))
    return refs


def laptop_conflicts() -> list[Path]:
    matches: list[Path] = []
    patterns = ("*-LAPTOP-*.py", "*-LAPTOP-*.tsx", "*-LAPTOP-*.css")
    conflict_scan_skip = {".git", "venv", "node_modules", ".pnpm-store"}
    for current, dirs, files in os.walk(ROOT, topdown=True):
        current_path = Path(current)
        rel_parts = current_path.relative_to(ROOT).parts
        if any(part.casefold() in conflict_scan_skip or part.casefold().startswith(".venv") for part in rel_parts):
            dirs[:] = []
            continue
        dirs[:] = [
            name for name in dirs
            if name.casefold() not in conflict_scan_skip and not name.casefold().startswith(".venv")
        ]
        for name in files:
            if any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns):
                matches.append(current_path / name)
    return sorted({path for path in matches if path.is_file()})


def ephemeral_targets() -> list[Path]:
    targets: list[Path] = []
    for name in EPHEMERAL_DIRS:
        target = ROOT / name
        if target.exists():
            targets.append(target)
    for target in ROOT.glob("README_temp*.md"):
        targets.append(target)
    for current, dirs, files in os.walk(ROOT, topdown=True):
        current_path = Path(current)
        rel_parts = current_path.relative_to(ROOT).parts
        if any(is_skipped_dir(part) for part in rel_parts):
            dirs[:] = []
            continue
        for name in list(dirs):
            child = current_path / name
            if name.startswith("_backup_"):
                targets.append(child)
                dirs.remove(name)
            elif name == "__pycache__":
                targets.append(child)
                dirs.remove(name)
            elif is_skipped_dir(name):
                dirs.remove(name)
        for name in files:
            path = current_path / name
            if name.startswith("README_temp") and name.endswith(".md"):
                targets.append(path)
            elif name.endswith(".pyc"):
                targets.append(path)
    for name in EPHEMERAL_FILES:
        target = ROOT / name
        if target.exists():
            targets.append(target)
    unique = sorted(set(targets), key=lambda path: (len(path.parts), str(path).casefold()))
    # If an entire directory is already scheduled for removal, do not separately
    # schedule its descendants (which would make apply order dependent).
    roots: list[Path] = []
    for path in unique:
        if any(parent == path or parent in path.parents for parent in roots):
            continue
        roots.append(path)
    return roots


def scripts_are_shadow_only() -> tuple[bool, list[str]]:
    scripts = ROOT / "scripts"
    if not scripts.exists():
        return True, []
    reasons: list[str] = []
    for path in project_python_files():
        tree = parse_python(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names if alias.name.split(".", 1)[0] == "scripts"]
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".", 1)[0] == "scripts":
                names = [node.module]
            else:
                continue
            for name in names:
                if name != "scripts.olist_analytics":
                    reasons.append(f"{relative(path)}:{node.lineno} imports {name}")
    return not reasons, reasons


def rewritten_source(path: Path) -> str:
    revised = path.read_text(encoding="utf-8")
    for old, new in IMPORT_REWRITES.items():
        pattern = re.compile(r"(?m)^([ \t]*)" + re.escape(old))
        revised = pattern.sub(lambda match: match.group(1) + new, revised)
    for old, new in MOVE_CONTENT_REWRITES.get(relative(path), {}).items():
        revised = revised.replace(old, new)
    return revised


def planned_stale_imports(files: Iterable[Path]) -> list[str]:
    stale: list[str] = []
    for path in files:
        tree = ast.parse(rewritten_source(path), filename=str(path))
        for node in ast.walk(tree):
            imported_modules: list[str] = []
            if isinstance(node, ast.Import):
                imported_modules = [alias.name.split(".", 1)[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules = [node.module.split(".", 1)[0]]
            for module in imported_modules:
                if module in PURGED_MODULES:
                    stale.append(f"{relative(path)}:{node.lineno} still imports {module}")
    return stale


def rewrite_imports(files: Iterable[Path], dry_run: bool, audit: dict[str, list[str]]) -> None:
    for path in files:
        if path.resolve() == Path(__file__).resolve():
            continue
        text = path.read_text(encoding="utf-8")
        revised = rewritten_source(path)
        if revised != text:
            audit["rewritten_imports"].append(relative(path))
            if not dry_run:
                path.write_text(revised, encoding="utf-8", newline="\n")


def remove_path(path: Path, dry_run: bool, audit: dict[str, list[str]]) -> None:
    audit["removed"].append(relative(path))
    if dry_run:
        return
    if not path.exists():
        return
    if path.is_dir():
        def retry_readonly(func, target, _error) -> None:
            os.chmod(target, stat.S_IWRITE)
            func(target)

        shutil.rmtree(path, onerror=retry_readonly)
    else:
        path.unlink()


def move_path(source: Path, destination: Path, dry_run: bool, audit: dict[str, list[str]]) -> None:
    audit["moved"].append(f"{relative(source)} -> {relative(destination)}")
    if dry_run:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise RuntimeError(f"Destination already exists: {relative(destination)}")
    shutil.move(str(source), str(destination))


def validate_move_plan() -> None:
    collisions = [
        f"{source_name} -> {destination_name}"
        for source_name, destination_name in MOVE_MAP.items()
        if (ROOT / source_name).exists() and (ROOT / destination_name).exists()
    ]
    if collisions:
        raise RuntimeError(
            "Move destinations already exist; refusing a partial refactor: "
            + ", ".join(collisions)
        )


def static_validate() -> list[str]:
    errors: list[str] = []
    files = list(project_python_files())
    for path in files:
        try:
            parse_python(path)
        except SyntaxError as exc:
            errors.append(f"Syntax error in {relative(path)}:{exc.lineno}: {exc.msg}")
    references = import_references(files, PURGED_MODULES)
    errors.extend(
        f"Stale root import in {ref.path}:{ref.line}: {ref.module}"
        for ref in references
    )
    for root_name in MOVE_MAP:
        if (ROOT / root_name).exists():
            errors.append(f"Root module still exists: {root_name}")
    return errors


def write_audit(audit: dict[str, object]) -> None:
    out_dir = ROOT / "outputs"
    if not out_dir.exists():
        return
    (out_dir / "purge_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit and consolidate DataPilot sources.")
    parser.add_argument("--apply", action="store_true", help="Perform the planned moves/deletions.")
    args = parser.parse_args()
    dry_run = not args.apply

    # Import graph is parsed before any filesystem mutation.
    before_files = list(project_python_files())
    parse_errors: list[str] = []
    for path in before_files:
        try:
            parse_python(path)
        except SyntaxError as exc:
            parse_errors.append(f"{relative(path)}:{exc.lineno}: {exc.msg}")
    if parse_errors:
        raise RuntimeError("AST parse failed before purge:\n" + "\n".join(parse_errors))

    conflicts = laptop_conflicts()
    validate_move_plan()
    can_purge_scripts, script_reasons = scripts_are_shadow_only()
    if not can_purge_scripts:
        raise RuntimeError("scripts/ is imported by production code:\n" + "\n".join(script_reasons))
    stale_plan = planned_stale_imports(before_files)
    if stale_plan:
        raise RuntimeError("Import rewrite plan leaves stale imports:\n" + "\n".join(stale_plan))

    audit: dict[str, object] = {
        "mode": "apply" if args.apply else "dry-run",
        "status": "in_progress" if args.apply else "planned",
        "moved": [],
        "removed": [],
        "rewritten_imports": [],
        "machine_sync_conflicts": [relative(path) for path in conflicts],
        "pre_purge_root_imports": [
            ref.__dict__ for ref in import_references(before_files, PURGED_MODULES)
        ],
    }
    if args.apply:
        audit["planned_moves"] = [
            f"{source} -> {destination}"
            for source, destination in MOVE_MAP.items()
            if (ROOT / source).exists() or (ROOT / destination).exists()
        ]
        audit["planned_removals"] = [
            relative(path)
            for path in [
                *conflicts,
                *ephemeral_targets(),
                *(ROOT / name for name in ORPHAN_FILES if (ROOT / name).exists()),
            ]
        ]
        if (ROOT / "scripts").exists():
            audit["planned_removals"].append("scripts")  # type: ignore[union-attr]
        audit["planned_removals"].extend(  # type: ignore[union-attr]
            name for name in ROOT_DELETE if (ROOT / name).exists()
        )
        write_audit(audit)

    # Rewrite references while all legacy modules are still readable.
    rewrite_imports(before_files, dry_run, audit)  # type: ignore[arg-type]

    for source_name, destination_name in MOVE_MAP.items():
        source = ROOT / source_name
        destination = ROOT / destination_name
        if source.exists():
            move_path(source, destination, dry_run, audit)  # type: ignore[arg-type]
        elif destination.exists():
            audit["moved"].append(  # type: ignore[union-attr]
                f"{source_name} -> {destination_name} (already consolidated)"
            )

    for path in conflicts:
        remove_path(path, dry_run, audit)  # type: ignore[arg-type]

    # scripts/ contains duplicate agent modules and legacy launchers. The one
    # distinct analytics implementation was moved into src/marts above.
    if (ROOT / "scripts").exists():
        remove_path(ROOT / "scripts", dry_run, audit)  # type: ignore[arg-type]

    for orphan_name in ORPHAN_FILES:
        orphan = ROOT / orphan_name
        if orphan.exists():
            remove_path(orphan, dry_run, audit)  # type: ignore[arg-type]

    for path in ephemeral_targets():
        # Do not delete the audit destination while this script is running.
        if path == ROOT / "outputs":
            continue
        remove_path(path, dry_run, audit)  # type: ignore[arg-type]

    for root_name in ROOT_DELETE:
        path = ROOT / root_name
        if path.exists():
            remove_path(path, dry_run, audit)  # type: ignore[arg-type]

    if dry_run:
        print(json.dumps(audit, indent=2, sort_keys=True))
        print("\nDry run complete. Re-run with --apply to make these changes.")
        return 0

    validation_errors = static_validate()
    if validation_errors:
        raise RuntimeError("Post-purge static validation failed:\n" + "\n".join(validation_errors))

    # Compile source in memory so validation does not recreate __pycache__ files.
    for path in project_python_files():
        compile(path.read_text(encoding="utf-8"), str(path), "exec")

    audit["validation"] = "PASS"
    audit["status"] = "complete"
    write_audit(audit)
    print(json.dumps(audit, indent=2, sort_keys=True))
    print("\nPurge and refactor completed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
