"""Assemble the site and the API as one small Vercel project: ``python -m deploy.build_vercel``.

The web app only serves published forecasts, so the training libraries are left out. That
keeps the function well below Vercel's 500 MB limit.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "build" / "vercel"
RUNTIME = ("fastapi", "httpx", "numpy", "pandas", "psycopg", "requests", "scipy", "sqlalchemy")
IGNORED = shutil.ignore_patterns("__pycache__", "web", "dev.py")


def main() -> None:
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    shutil.copytree(ROOT / "deploy" / "vercel", OUTPUT, ignore=IGNORED)
    for package in ("app", "src"):
        shutil.copytree(ROOT / package, OUTPUT / package, ignore=IGNORED)
    (OUTPUT / "reports").mkdir()
    shutil.copy2(ROOT / "reports" / "comparison.csv", OUTPUT / "reports")
    (OUTPUT / "pyproject.toml").write_text(manifest(), "utf-8")
    build_site(OUTPUT / "public")
    shutil.move(OUTPUT / "public" / "index.html", OUTPUT / "home.html")
    print(f"Ready to deploy: {OUTPUT}")


def manifest() -> str:
    """Runtime dependencies, pinned to the versions the tests ran with."""
    names = {"psycopg": "psycopg[binary]"}
    pins = "\n".join(f'    "{names.get(name, name)}=={version(name)}",' for name in RUNTIME)
    return (
        '[project]\nname = "epl-match-centre"\nversion = "2.0.0"\nrequires-python = "~=3.13.0"\n'
        f'dependencies = [\n{pins}\n]\n\n[tool.vercel]\nentrypoint = "main:app"\n'
    )


def build_site(target: Path) -> None:
    """The site calls the API on its own address, so ``VITE_API_URL`` stays empty."""
    npm = shutil.which("npm")
    if not npm:
        raise SystemExit("npm was not found on PATH")
    environment = {**os.environ, "VITE_API_URL": ""}
    subprocess.run(
        [npm, "run", "build", "--", "--outDir", str(target), "--emptyOutDir"],
        cwd=ROOT / "app" / "web", env=environment, check=True,
    )  # fmt: skip


if __name__ == "__main__":
    main()
