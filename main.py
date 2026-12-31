"""Entry point for Family Photo Sorter (GUI by default, or --cli with a JSON config)."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_config
from src.face_engine import FaceEngine
from src.gui import launch_gui
from src.sorter import sort_photos


def main() -> None:
    parser = argparse.ArgumentParser(description="Sort family photos locally by person and baby status.")
    parser.add_argument("--cli", action="store_true", help="Run headlessly using --config.")
    parser.add_argument("--config", type=str, help="Path to a JSON config file.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent

    if args.cli:
        if not args.config:
            raise SystemExit("--config is required when using --cli")
        settings = load_config(args.config)
        engine = FaceEngine(project_root / "models")
        summary = sort_photos(
            settings,
            engine,
            progress_cb=lambda done, total, _name, msg: print(f"[{done}/{total}] {msg}"),
        )
        print(
            f"Done: processed {summary.processed}/{summary.total_photos} photos, "
            f"copied {summary.copied_files} files, errors={summary.errors}"
        )
        for folder, count in sorted(summary.folder_counts.items()):
            print(f"  {folder}: {count}")
    else:
        launch_gui(project_root)


if __name__ == "__main__":
    main()
