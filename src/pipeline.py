"""Orkestrasi pipeline PCD dengan direktori keluaran yang dapat diisolasi."""
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml

from src.data_processing import (
    build_windows, clean_records, compare_anomaly_sensitivity, load_dataset, run_eda,
    save_qc, save_windows, write_json,
)
from src.evaluation import evaluate_experiment
from src.glcm import run_features
from src.imaging import (
    fit_scaler, gasf, gasf_to_rgb, run_segmentation, save_gasf,
    save_rgb, save_scaler, scale_minmax, validate_gasf,
)

from src.refinement import pair_without_anomalies


def prepare_paths(root):
    paths = {"processed": root / "data" / "processed", "outputs": root / "outputs", "logs": root / "logs"}
    for name in ("eda", "gasf", "rgb", "segmentation", "features", "evaluation", "figures"):
        paths[name] = paths["outputs"] / name
    for folder in paths.values():
        folder.mkdir(parents=True, exist_ok=True)
    return paths


def record_phase(timings, name, started, show_progress):
    elapsed = perf_counter() - started
    timings.append({"phase": name, "wall_seconds": elapsed})
    if show_progress:
        print(f"{name}: {elapsed:.2f} s", flush=True)


def execute_pipeline(data_path, root, config, show_progress=True):
    paths = prepare_paths(root)
    interval = config["interval_minutes"]
    size = config["window_size"]
    stride = config["stride"]
    timing = []
    total = perf_counter()

    started = perf_counter()
    source, parsed = load_dataset(data_path)
    eda = run_eda(source, parsed, paths["eda"], interval)
    record_phase(timing, "3 EDA", started, show_progress)

    started = perf_counter()
    cleaned, duplicates, anomalies, rejected, qc = clean_records(parsed, interval)
    if len(parsed) != len(cleaned) + len(rejected) + qc["duplicate_records_removed"]:
        raise ValueError("Jumlah rekaman QC tidak seimbang.")
    save_qc(cleaned, duplicates, anomalies, rejected, qc, paths["processed"], paths["logs"])
    record_phase(timing, "4 Quality control", started, show_progress)

    started = perf_counter()
    metadata, windows = build_windows(cleaned, size, stride, interval)
    if metadata.empty or not metadata.window_id.is_unique:
        raise ValueError("Tidak ada window valid atau ID window tidak unik.")
    save_windows(metadata, windows, paths["processed"])
    compare_anomaly_sensitivity(cleaned, metadata, config).to_csv(
        paths["processed"] / "anomaly_sensitivity.csv", index=False
    )
    record_phase(timing, "5 Sliding window", started, show_progress)

    started = perf_counter()
    scaler = fit_scaler(cleaned)
    normalized = scale_minmax(windows, **scaler)
    save_scaler(scaler, paths["processed"] / "scaler.json")
    np.savez_compressed(paths["processed"] / "normalized_windows.npz", values=normalized,
                        window_ids=metadata.window_id.to_numpy(dtype=str))
    record_phase(timing, "6 Normalisasi", started, show_progress)

    started = perf_counter()
    matrices = gasf(normalized)
    validate_gasf(matrices, len(metadata), size)
    save_gasf(windows, normalized, metadata, matrices, paths["gasf"])
    record_phase(timing, "7 GASF", started, show_progress)

    started = perf_counter()
    rgb = gasf_to_rgb(matrices)
    save_rgb(rgb, metadata, paths["rgb"], size)
    record_phase(timing, "8 RGB PNG", started, show_progress)

    started = perf_counter()
    metrics, labels = run_segmentation(rgb, metadata, config, paths["segmentation"], show_progress)
    record_phase(timing, "9 K-Means", started, show_progress)

    started = perf_counter()
    features = run_features(rgb, labels, metadata, config, paths["features"], paths["segmentation"])
    sensitivity_ids = pair_without_anomalies(metadata, windows, cleaned, scaler, config, paths["evaluation"])
    record_phase(timing, "10 GLCM", started, show_progress)

    started = perf_counter()
    _, _, experiment = evaluate_experiment(metadata, metrics, features, sensitivity_ids, config, paths["outputs"])
    record_phase(timing, "11 Evaluasi", started, show_progress)

    record_phase(timing, "Total", total, show_progress)
    pd.DataFrame(timing).to_csv(paths["evaluation"] / "pipeline_wall_times.csv", index=False)
    result = {"eda": eda, "quality_control": qc, "experiment": experiment, "rgb_images": len(rgb),
              "segmentation_evaluations": len(metrics), "glcm_window_source_pairs": len(features)}
    write_json(paths["evaluation"] / "pipeline_summary.json", result)
    return result


def read_config(path):
    with path.open(encoding="utf-8") as source:
        return yaml.safe_load(source)
