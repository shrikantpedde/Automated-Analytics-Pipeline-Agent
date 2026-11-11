"""Find modules that your tests import but that were moved into an _archive folder, and put copies back.

Run from the ai_data_analytics_agent folder:
    python tools/restore_archived_for_tests.py            # dry run: only shows what it would restore
    python tools/restore_archived_for_tests.py --apply    # copies the files back into the project root

It never deletes or overwrites anything (existing files are skipped; the archive copy stays where it is).
"""
from __future__ import annotations

import ast
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEARCH = [ROOT.parent / "_archive", ROOT / "_archive"]          # workspace-level and project-level archives


def imported_names(py: Path) -> set[str]:
    try:
        tree = ast.parse(py.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError:
        return set()
    out: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out.update(a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            out.add(n.module.split(".")[0])
    return out


def main() -> int:
    apply = "--apply" in sys.argv
    wanted: dict[str, list[Path]] = {}
    for t in list((ROOT / "tests").rglob("*.py")) + list(ROOT.glob("*.py")):
        for name in imported_names(t):
            wanted.setdefault(name, []).append(t)
    archived: dict[str, Path] = {}
    for base in SEARCH:
        if base.is_dir():
            for p in sorted(base.rglob("*.py")):
                archived.setdefault(p.stem, p)
    todo = [(name, archived[name]) for name in sorted(wanted) if name in archived and not (ROOT / f"{name}.py").exists() and not (ROOT / name).is_dir()]
    if not todo:
        print("Nothing to restore: every module imported by tests/ and the root scripts is either present or not in an _archive folder.")
        return 0
    for name, src in todo:
        users = ", ".join(sorted({u.name for u in wanted[name]})[:3])
        print(f"{'RESTORE' if apply else 'would restore'}: {src}  ->  {ROOT / (name + '.py')}   (imported by {users})")
        if apply:
            shutil.copy2(src, ROOT / f"{name}.py")
    if not apply:
        print("\nDry run only. Add --apply to copy the files back.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
