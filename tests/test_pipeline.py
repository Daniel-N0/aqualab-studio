from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import pytest
from threadpoolctl import threadpool_limits

from src.data_processing import (
    CHANNELS, build_windows, clean_records, load_dataset, segment_records,
)
from src.evaluation import select_nonoverlapping, select_subsets
from src.glcm import texture_features
from src.imaging import (
    fit_scaler, gasf, gasf_to_rgb, scale_minmax, segment_image,
    validate_gasf,
)
from src.pipeline import execute_pipeline, read_config


PROJECT = Path(__file__).resolve().parents[1]


def sample_row(when, do_value=7.0, count=40, node="A"):
    temperature = 26 + do_value / 5
    ph = 7 + do_value / 20
    return {
        "timestamp": when.isoformat(), "node_id": node, "reading_count": count, "valid_window": 1,
        "do_mean": do_value, "do_min": do_value - 1, "do_max": do_value + 1, "do_std": 0.4,
        "temp_mean": temperature, "temp_min": temperature - 0.1, "temp_max": temperature + 0.2,
        "ph_mean": ph, "ph_min": ph - 0.05, "ph_max": ph + 0.05,
    }


def read_rows(folder, rows):
    path = folder / "fixture.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_load_local_dataset_and_reject_absent_schema(tmp_path):
    path = PROJECT / read_config(PROJECT / "config.yaml")["source"]
    raw, parsed = load_dataset(path)
    assert len(raw) > 0
    assert set(CHANNELS).issubset(raw)
    assert pd.api.types.is_datetime64_dtype(parsed["_time"])
    assert not isinstance(parsed["_time"].dtype, pd.DatetimeTZDtype)
    assert raw.timestamp.equals(parsed.timestamp)
    bad = tmp_path / "bad.csv"
    bad.write_text("node_id,timestamp\nA,2026-03-26T20:00:00\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Kolom wajib"):
        load_dataset(bad)


def test_duplicate_priority_tie_and_anomaly_retention(tmp_path):
    t1 = pd.Timestamp("2026-04-01T12:00:00")
    t2 = t1 + pd.Timedelta(minutes=5)
    t3 = t2 + pd.Timedelta(minutes=5)
    rows = [sample_row(t1, 6, 38), sample_row(t1, 7, 45), sample_row(t2, 8, 40),
            sample_row(t2, 9, 40), sample_row(t3, np.inf)]
    rows[2]["do_min"] = 0
    rows[2]["temp_max"] = rows[2]["temp_mean"] - 0.01
    _, data = load_dataset(read_rows(tmp_path, rows))
    clean, duplicates, anomalies, rejected, status = clean_records(data, 5)
    assert clean.do_mean.tolist() == [7, 8]
    assert duplicates.groupby("timestamp").selected.sum().tolist() == [1, 1]
    assert duplicates.loc[duplicates.selected, "_source_row"].tolist() == [3, 4]
    assert len(rejected) == 1
    assert status["duplicate_records_removed"] == 2
    assert len(anomalies) == 1 and anomalies.retained.all() and anomalies.do_min_zero.all()
    assert anomalies.temp_mean_above_max_by_001.all()


def test_windowing_segments_nodes_and_metadata(tmp_path):
    t1 = pd.Timestamp("2026-04-01T12:00:00")
    t2 = t1 + pd.Timedelta(hours=5)
    rows = []
    for node in ("A", "B"):
        for origin in (t1, t2):
            rows.extend(sample_row(origin + pd.Timedelta(minutes=5 * i), i + 1, node=node)
                        for i in range(25))
    _, parsed = load_dataset(read_rows(tmp_path, rows[::-1]))
    clean, *_ = clean_records(parsed, 5)
    assert clean.segment_id.nunique() == 4
    meta, array = build_windows(clean, 24, 1, 5)
    assert array.shape == (8, 24, 3)
    assert meta.window_id.is_unique
    assert meta.groupby(["segment_id", "node_id"]).size().eq(2).all()
    start = pd.to_datetime(meta.start_timestamp)
    end = pd.to_datetime(meta.end_timestamp)
    assert end.sub(start).eq(pd.Timedelta(minutes=115)).all()
    assert meta.aggregate_coverage_minutes.eq(120).all()
    np.testing.assert_allclose(meta.do_std, array[:, :, 0].std(axis=1, ddof=0))
    np.testing.assert_allclose(meta.do_min, array[:, :, 0].min(axis=1))
    assert len(select_nonoverlapping(meta)) == 4
    subsets = select_subsets(meta, [3, 100])
    assert len(subsets["3"]) == 3 and len(subsets["all"]) == 8 and "100" not in subsets
    assert subsets["3"][::2] == [meta.window_id.iloc[0], meta.window_id.iloc[-1]]

    broken = clean.loc[~clean["_time"].eq(t1 + pd.Timedelta(minutes=5))]
    with pytest.raises(ValueError, match="tidak berurutan"):
        build_windows(broken, 24, 1, 5)
    assert segment_records(broken, 5).segment_id.nunique() == 6


def test_normalization_global_constant_and_nonfinite():
    data = pd.DataFrame({"do_mean": [2.0, 6.0], "temp_mean": [25, 25], "ph_mean": [7, 9]})
    params = fit_scaler(data)
    test = data.to_numpy()
    np.testing.assert_allclose(scale_minmax(test, **params), [[-1, 0, -1], [1, 0, 1]])
    np.testing.assert_allclose(scale_minmax([[6 + 1e-13, 25, 9]], **params), [[1, 0, 1]])
    with pytest.raises(ValueError, match="finite"):
        scale_minmax([[np.nan, 25, 8]], **params)
    with pytest.raises(ValueError, match="batas scaler"):
        scale_minmax([[7, 25, 8]], **params)


def test_gasf_numeric_sign_and_rgb_quantization():
    samples = np.tile(np.array([[-1.0], [0.0], [1.0]]), (1, 3))[None]
    matrix = gasf(samples)
    validate_gasf(matrix, 1, 3)
    np.testing.assert_allclose(matrix[0, :, :, 0], [[1, 0, -1], [0, -1, 0], [-1, 0, 1]], atol=1e-12)
    np.testing.assert_allclose(gasf(-samples), matrix, atol=1e-12)
    rgb = gasf_to_rgb(np.array([[[[-1.0, 0.0, 1.0]]]]))
    assert rgb.dtype == np.uint8
    assert rgb[0, 0, 0].tolist() == [0, 128, 255]
    with pytest.raises(ValueError):
        gasf(samples * 2)


def test_kmeans_reproducible_and_locked_for_degenerate_image():
    image = np.zeros((24, 24, 3), dtype=np.uint8)
    image[8:16] = 128
    image[16:] = 255
    with threadpool_limits(limits=1):
        first, a, _ = segment_image(image, 3, 42, 10)
        second, b, _ = segment_image(image, 3, 42, 10)
        skipped, labels, _ = segment_image(image, 4, 42, 10)
    np.testing.assert_array_equal(a, b)
    assert first == second and first["status"] == "ok" and first["silhouette"] == 1
    assert skipped["status"] == "skipped" and np.isnan(skipped["silhouette"]) and labels is None


def test_glcm_features_of_constant_and_checkerboard():
    config = read_config(PROJECT / "config.yaml")
    constant, _ = texture_features(np.zeros((24, 24), dtype=np.uint8), 32, config)
    np.testing.assert_array_equal(constant["contrast"], np.zeros(4))
    np.testing.assert_allclose(constant["homogeneity_uts"], np.ones(4))
    np.testing.assert_allclose(constant["energy_uts"], np.ones(4))
    board = np.indices((24, 24)).sum(axis=0).astype(np.uint8) % 2
    patterned, _ = texture_features(board, 2, config)
    np.testing.assert_allclose(patterned["contrast"], [1, 0, 1, 0])
    np.testing.assert_allclose(patterned["correlation_corrected"], [-1, 1, -1, 1])


def test_end_to_end_with_isolated_fixture(tmp_path):
    config = read_config(PROJECT / "config.yaml")
    config["subset_sizes"] = [2, 4]
    t1 = pd.Timestamp("2026-04-01T12:00:00")
    rows = []
    for start in [t1, t1 + pd.Timedelta(hours=8)]:
        for i in range(26):
            rows.append(sample_row(start + pd.Timedelta(minutes=5 * i), 6 + np.sin(i / 5)))
    source = read_rows(tmp_path, rows)
    destination = tmp_path / "test_output"
    summary = execute_pipeline(source, destination, config, show_progress=False)
    assert summary["quality_control"]["segments"] == 2
    assert summary["rgb_images"] == 6
    assert summary["experiment"]["subset_counts"] == {"2": 2, "4": 4, "all": 6}
    assert summary["experiment"]["nonoverlapping_windows"] == 2
    assert summary["segmentation_evaluations"] == 18
    assert summary["glcm_window_source_pairs"] == 18
    table = pd.read_csv(destination / "data/processed/window_metadata.csv")
    assert table.window_id.is_unique and table.groupby("segment_id").size().eq(3).all()
    output = destination / "outputs"
    with Image.open(output / "rgb" / f"{table.window_id.iloc[0]}.png") as image:
        assert image.mode == "RGB" and image.size == (24, 24)
    angle_rows = pd.read_csv(output / "features/glcm_per_angle.csv")
    assert len(angle_rows) == 72
    assert angle_rows.groupby(["window_id", "source"]).angle_degrees.nunique().eq(4).all()
    assert (output / "figures/observed_do_examples.png").is_file()
    joined = angle_rows.merge(table, on="window_id", suffixes=("_feature", "_window"), validate="many_to_one")
    assert set(joined.source) == {"segmented_labels_k3", "centroid_grayscale_k3", "rgb_grayscale"}
    for column in ("segment_id", "node_id", "start_timestamp", "end_timestamp", "do_mean", "do_std"):
        pd.testing.assert_series_equal(joined[f"{column}_feature"], joined[f"{column}_window"], check_names=False)
    assert summary["experiment"]["glcm_sample_counts"] == {
        "overlapping": 6, "without_anomalies": 6, "nonoverlapping": 2
    }
