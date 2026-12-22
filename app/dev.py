"""Start backend and frontend together: ``python -m app.dev``."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

WEB = Path(__file__).parent / "web"
HOST, API_PORT, WEB_PORT = "127.0.0.1", 8000, 5173
API_COMMAND = [sys.executable, "-m", "uvicorn", "app.api.main:app", "--host", HOST, "--port", str(API_PORT)]
STARTUP_SECONDS = 60


def find_tool(name: str) -> str:
    """Prefer Node from the virtual environment (nodejs-wheel), then a system install."""
    found = shutil.which(name, path=str(Path(sys.executable).parent)) or shutil.which(name)
    if found is None:
        sys.exit('Node.js was not found. Run: python -m pip install -e ".[dev,app]"')
    return found


def install_frontend(environment: dict[str, str]) -> None:
    if not (WEB / "node_modules").exists():
        print("Installing frontend packages (first run only)...", flush=True)
        subprocess.run([find_tool("npm"), "ci", "--no-fund", "--no-audit"], cwd=WEB, env=environment, check=True)


def is_open(port: int) -> bool:
    with socket.socket() as connection:
        connection.settimeout(0.5)
        return connection.connect_ex((HOST, port)) == 0


def wait_for_api(process: subprocess.Popen) -> None:
    """Hold the frontend back until its first requests can succeed."""
    deadline = time.monotonic() + STARTUP_SECONDS
    while not is_open(API_PORT):
        if process.poll() is not None or time.monotonic() > deadline:
            sys.exit("The API server did not start. See the messages above.")
        time.sleep(0.2)


def run_servers(environment: dict[str, str]) -> None:
    processes = [subprocess.Popen(API_COMMAND, cwd=WEB.parents[1], env=environment)]
    try:
        wait_for_api(processes[0])
        # Running vite.js directly avoids a shell wrapper that would survive Ctrl+C on Windows.
        vite = [find_tool("node"), "node_modules/vite/bin/vite.js"]
        processes.append(subprocess.Popen(vite, cwd=WEB, env=environment))
        print(f"\nDashboard: http://localhost:{WEB_PORT}   (Ctrl+C stops both servers)\n", flush=True)
        while all(process.poll() is None for process in processes):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for process in processes:
            process.terminate()
        for process in processes:
            process.wait(timeout=10)


def main() -> None:
    for port in (API_PORT, WEB_PORT):
        if is_open(port):
            sys.exit(f"Port {port} is already in use. Stop the program using it and try again.")
    environment = dict(os.environ)
    # npm scripts call `node` by name, so it has to be on the PATH.
    environment["PATH"] = str(Path(find_tool("node")).parent) + os.pathsep + environment["PATH"]
    install_frontend(environment)
    run_servers(environment)


if __name__ == "__main__":
    main()
