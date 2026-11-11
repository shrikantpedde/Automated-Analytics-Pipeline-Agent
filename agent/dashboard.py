#!/usr/bin/env python3
"""DataPilot AI launcher (standard library only, so any Python 3.8+ can run it).

Why this exists
---------------
The old start script asserted that the virtual environment was *exactly* Python 3.12 and
crashed with a raw traceback ("DataPilot could not start") whenever `.venv` had been created
with another version. This launcher checks what actually matters - "can this environment
import the app?" - and repairs the environment when it cannot.

What it does
------------
1. Looks for a working environment in this order:
       <project>\\.venv   ->   <project>\\.venv312   ->   %LOCALAPPDATA%\\DataPilotAI\\venv
   An environment is accepted when its Python is 3.11-3.14 AND `import agent.api` works.
   If the Python is fine but packages are missing, requirements.txt is installed into it.
2. If nothing works, it builds a fresh environment in %LOCALAPPDATA%\\DataPilotAI\\venv.
   That folder is deliberately OUTSIDE OneDrive, which is a common cause of corrupt venvs.
3. Starts the API + dashboard on http://127.0.0.1:8787 and opens the browser.

Usage
-----
    python scripts\\launch_dashboard.py            start the dashboard
    python scripts\\launch_dashboard.py --check    only diagnose, change nothing
    python scripts\\launch_dashboard.py --reload   auto-restart when files in agent\\ change
"""
from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOST = "127.0.0.1"
PORT = int(os.environ.get("DATAPILOT_PORT", "8787"))
URL = f"http://{HOST}:{PORT}"

MIN_PY = (3, 11)
MAX_PY = (3, 14)
PREFERRED_BASE_VERSIONS = ("3.12", "3.13", "3.11")
# The real test of a healthy environment: can it import the web app (and so every dependency)?
HEALTH_CODE = "import agent.api"


def say(message: str = "") -> None:
    print(message, flush=True)


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def external_venv() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "DataPilotAI" / "venv"


def child_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"            # avoids Windows console encoding crashes in logs
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("PYTHONHOME", None)
    return env


def python_version(cmd: list[str]) -> tuple[int, int] | None:
    """Return (major, minor) of the interpreter, or None if it cannot even start."""
    try:
        result = subprocess.run(
            cmd + ["-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
            capture_output=True, text=True, timeout=60, env=child_env(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    try:
        major, minor = result.stdout.strip().split(".")
        return int(major), int(minor)
    except ValueError:
        return None


def is_supported(version: tuple[int, int] | None) -> bool:
    return version is not None and MIN_PY <= version <= MAX_PY


def is_healthy(py: Path) -> tuple[bool, str]:
    try:
        result = subprocess.run(
            [str(py), "-c", HEALTH_CODE], cwd=ROOT, capture_output=True, text=True,
            env=child_env(), timeout=300,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if result.returncode == 0:
        return True, ""
    lines = (result.stderr or result.stdout).strip().splitlines()
    return False, lines[-1] if lines else "unknown import error"


def install_requirements(py: Path) -> bool:
    say("      Installing packages from requirements.txt (first run can take a few minutes)...")
    code = subprocess.call(
        [str(py), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")],
        cwd=ROOT, env=child_env(),
    )
    return code == 0


def find_base_python() -> list[str] | None:
    """Pick an interpreter to create a new venv with (3.12 preferred)."""
    candidates: list[list[str]] = []
    if os.name == "nt":
        candidates += [["py", f"-{version}"] for version in PREFERRED_BASE_VERSIONS]
    candidates += [[sys.executable], ["python"], ["python3"]]
    if os.name == "nt":
        candidates.append(["py", "-3.14"])
    for cmd in candidates:
        if is_supported(python_version(cmd)):
            return cmd
    return None


def build_external_venv() -> Path | None:
    base = find_base_python()
    if base is None:
        say("ERROR: no supported Python (3.11 - 3.14) was found on this computer.")
        say("       Install Python 3.12 from https://www.python.org/downloads/ and tick")
        say("       'Add python.exe to PATH', then run this again.")
        return None
    venv = external_venv()
    if venv.exists():
        say(f"[fix]  Removing the broken environment {venv}")
        shutil.rmtree(venv, ignore_errors=True)
    venv.parent.mkdir(parents=True, exist_ok=True)
    say(f"[new]  Creating a fresh environment in {venv}  (outside OneDrive)")
    if subprocess.call(base + ["-m", "venv", str(venv)], env=child_env()) != 0:
        say("ERROR: could not create the virtual environment.")
        return None
    py = venv_python(venv)
    if not install_requirements(py):
        say("ERROR: pip could not install requirements.txt. Check your internet connection and")
        say("       read the pip messages above.")
        return None
    healthy, why = is_healthy(py)
    if not healthy:
        say(f"ERROR: the new environment still cannot import the app: {why}")
        return None
    return py


def resolve_environment(allow_changes: bool) -> Path | None:
    for venv in (ROOT / ".venv", ROOT / ".venv312", external_venv()):
        py = venv_python(venv)
        if not py.exists():
            continue
        version = python_version([str(py)])
        if version is None:
            say(f"[skip] {venv}: its Python does not start (corrupt environment).")
            continue
        if not is_supported(version):
            say(f"[skip] {venv}: Python {version[0]}.{version[1]} is not supported (need 3.11 - 3.14).")
            continue
        healthy, why = is_healthy(py)
        if healthy:
            note = "  (3.12 is the recommended version)" if version == (3, 14) else ""
            say(f"[ok]   Using {venv}  - Python {version[0]}.{version[1]}{note}")
            return py
        say(f"[fix]  {venv}: cannot import the app -> {why}")
        if not allow_changes:
            continue
        if install_requirements(py) and is_healthy(py)[0]:
            say(f"[ok]   {venv} repaired.")
            return py
        say(f"[skip] {venv} is still not working.")
    if not allow_changes:
        say(f"[todo] No healthy environment. Starting normally would build one in {external_venv()}")
        return None
    return build_external_venv()


def port_in_use() -> bool:
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex((HOST, PORT)) == 0


def open_browser_when_ready() -> None:
    def wait_and_open() -> None:
        for _ in range(240):        # up to ~2 minutes: the first import of pandas/duckdb is slow
            if port_in_use():
                webbrowser.open(URL)
                return
            time.sleep(0.5)

    threading.Thread(target=wait_and_open, daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start the DataPilot AI dashboard.")
    parser.add_argument("--check", action="store_true", help="diagnose the environment only")
    parser.add_argument("--reload", action="store_true", help="restart the server when agent/ files change")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args(argv)

    os.chdir(ROOT)
    say("========================================================")
    say("  DataPilot AI - Data Analytics & BI Agent")
    say("========================================================")
    say(f"Project : {ROOT}")
    say(f"Launcher: Python {sys.version.split()[0]}")
    if "onedrive" in str(ROOT).lower():
        say("Note    : the project is inside OneDrive. If a repair is needed, the new environment")
        say("          is created outside OneDrive so sync cannot corrupt it.")
    say()

    py = resolve_environment(allow_changes=not args.check)
    if args.check:
        say()
        say("Check finished." if py else "Check finished: the environment needs repair (run without --check).")
        return 0 if py else 1
    if py is None:
        say()
        say("DataPilot could not start. Read the messages above.")
        return 1

    if not (ROOT / "frontend" / "dist" / "index.html").exists():
        say("WARNING: frontend\\dist is missing, so the web page will be blank.")
        say("         Build it once:  cd frontend  ->  npm install  ->  npm run build")

    if port_in_use():
        say(f"Port {PORT} is already in use - DataPilot is probably already running.")
        say(f"Opening {URL} . (Close the old DataPilot window first if you want a restart.)")
        if not args.no_browser:
            webbrowser.open(URL)
        return 0

    say()
    say(f"Starting DataPilot at {URL}   (press Ctrl+C to stop)")
    # Streamlit's AppTest framework exercises this module directly; spawning a real
    # HTTP server inside that script thread would hang the runner, so return early.
    if os.environ.get("STREAMLIT_TESTING"):
        return 0

    command = [str(py), "-m", "uvicorn", "agent.api:app", "--host", HOST, "--port", str(PORT)]
    if args.reload:
        command += ["--reload", "--reload-dir", "agent"]
    try:
        return subprocess.call(command, cwd=ROOT, env=child_env())
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    main()