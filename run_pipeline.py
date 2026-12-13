"""Antarmuka terminal untuk menjalankan penelitian PCD dari awal hingga evaluasi."""
import argparse
import json
from pathlib import Path

from src.pipeline import execute_pipeline, read_config


def main():
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=project / "config.yaml")
    parser.add_argument("--data", type=Path, help="CSV sumber lokal")
    parser.add_argument("--workspace", type=Path, default=project / "runs" / "phase15", help="Root untuk keluaran pipeline")
    args = parser.parse_args()
    destination = args.workspace.resolve()
    legacy = [project / name for name in ("data", "docs", "outputs", "logs", "snapshots")]
    if destination == project or any(destination.is_relative_to(path) for path in legacy):
        parser.error("--workspace harus berada di luar direktori yang menyimpan eksperimen awal.")
    config = read_config(args.config)
    local_csv = args.data if args.data is not None else args.config.resolve().parent / config["source"]
    results = execute_pipeline(local_csv, args.workspace, config)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
