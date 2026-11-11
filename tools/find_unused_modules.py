"""List loose .py files in the project root that nothing imports (safe-cleanup helper).

Usage (from the ai_data_analytics_agent folder):
    python tools/find_unused_modules.py

It only READS your project and prints a report. It never moves or deletes anything.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".venv", "venv", "v11", "node_modules", "__pycache__", ".git", ".pytest_cache", "work", "pip-unpack", "frontend", "_archive", "tools"}
ENTRY_POINTS = ["app.py", "main.py", "agent/api.py", "agent/multi_pipeline.py"]


def py_files() -> list[Path]:
    out = []
    for p in ROOT.rglob("*.py"):
        parts = set(p.relative_to(ROOT).parts)
        if parts & SKIP_DIRS or any(part.startswith("pip-unpack") for part in p.relative_to(ROOT).parts):
            continue
        out.append(p)
    return out


def module_name(path: Path) -> str:
    rel = path.relative_to(ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def imports_of(path: Path) -> set[str]:
    pkg = module_name(path).split(".")
    if path.name != "__init__.py":
        pkg = pkg[:-1]          # package that contains this file
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError:
        return set()
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = pkg[: len(pkg) - (node.level - 1)] if node.level else []
            mod = ".".join(base + ([node.module] if node.module else []))
            if mod:
                found.add(mod)
                found.update(f"{mod}.{a.name}" for a in node.names)
    return found


def main() -> int:
    files = py_files()
    by_module = {module_name(p): p for p in files}
    graph = {p: imports_of(p) for p in files}

    def resolve(name: str) -> list[Path]:
        hits = []
        parts = name.split(".")
        for i in range(len(parts), 0, -1):
            m = ".".join(parts[:i])
            if m in by_module:
                hits.append(by_module[m])
        return hits

    seen: set[Path] = set()
    stack = [ROOT / e for e in ENTRY_POINTS if (ROOT / e).exists()]
    # tests count as users of a module too, but are reported separately
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        for imp in graph.get(cur, ()):
            stack.extend(resolve(imp))

    test_users: set[Path] = set()
    for p in files:
        if "tests" in p.relative_to(ROOT).parts:
            for imp in graph[p]:
                test_users.update(resolve(imp))

    loose = sorted(p for p in files if p.parent == ROOT)
    print(f"Project: {ROOT}\nEntry points used: {', '.join(e for e in ENTRY_POINTS if (ROOT / e).exists())}\n")
    print("Loose .py files in the root:")
    for p in loose:
        if p in seen:
            status = "USED by the app  -> keep"
        elif p in test_users:
            status = "only used by tests -> keep for now"
        else:
            status = "NOT imported anywhere -> candidate for _archive/"
        print(f"  {p.name:32} {status}")
    print("\n(Only root-level files are judged here. Files inside agent/ and src/ are left alone because they can be loaded dynamically.)")
    print("\nNothing was moved or deleted. Move candidates to _archive/ by hand, run the app + tests, delete later.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
