"""Vercel entrypoint: the API, plus the built site for the home page."""

import os
from pathlib import Path

# Only /tmp is writable on Vercel. The SQLite file there is used until DATABASE_URL is set.
os.environ.setdefault("APP_DATABASE", "/tmp/app.sqlite3")
os.environ.setdefault("TRAIN_IN_WEB", "false")

from fastapi.responses import HTMLResponse  # noqa: E402

from app.api.main import app  # noqa: E402

HOME = (Path(__file__).parent / "home.html").read_text("utf-8")


@app.get("/", include_in_schema=False)
def home() -> HTMLResponse:
    return HTMLResponse(HOME)
