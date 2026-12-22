"""Command line entry point: ``python -m src.cli``."""

from __future__ import annotations

import argparse
import logging

from src.data.current_season import update_current_season
from src.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="EPL 1X2 forecasting pipeline")
    parser.add_argument("--refresh", action="store_true", help="re-download all raw data")
    parser.add_argument(
        "--current-season", action="store_true", help="only refresh the running season and its ratings"
    )
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if arguments.current_season:
        update_current_season()
    else:
        run_pipeline(refresh=arguments.refresh)


if __name__ == "__main__":
    main()
