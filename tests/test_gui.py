import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app import NAVIGATION
from src.demo_workspace import DatasetInput, RunLibrary, inspect_dataset
from src.gui_views import format_value


PROJECT = Path(__file__).resolve().parents[1]
PHASE15 = PROJECT / "runs" / "phase15"


def fresh_app():
    return AppTest.from_file(str(PROJECT / "app.py"), default_timeout=25).run()


def widget(group, label):
    return next(item for item in group if item.label == label)


def navigate(app, target):
    key = next(key for entries in NAVIGATION.values() for route, _, key, _ in entries if route == target)
    app.button(key=f"nav_{key}").click().run()
    assert app.session_state["navigation"] == target
    assert not app.exception
    return app


def test_original_csv_and_cache_identity():
    library = RunLibrary(PROJECT)
    data_path = PROJECT / library.config["source"]
    raw = data_path.read_bytes()
    original = DatasetInput(data_path.name, raw)
    uploaded_identical = DatasetInput("upload.csv", raw)
    altered = DatasetInput("upload.csv", raw + b"\n")
    assert library.key(original) == library.key(uploaded_identical)
    assert library.key(original) != library.key(altered)
    assert library.find(original).root == PHASE15
    assert library.find(altered) is None
    result = inspect_dataset(original, library.config)
    reference = json.loads((PHASE15 / "outputs/evaluation/pipeline_summary.json").read_text(encoding="utf-8"))
    assert result[-2] == reference["quality_control"]
    assert result[-1] == reference["experiment"]["valid_windows"]


@pytest.mark.parametrize("data", [b"", b"timestamp,do_mean\n2026-04-01T12:00:00,7\n", b"\xff,\xff\n"])
def test_invalid_csv_rejected(data):
    with pytest.raises(ValueError):
        inspect_dataset(DatasetInput("salah.csv", data), RunLibrary(PROJECT).config)


def test_dashboard_and_every_navigation_page():
    app = fresh_app()
    reference = json.loads((PHASE15 / "outputs/evaluation/pipeline_summary.json").read_text(encoding="utf-8"))
    assert not app.exception
    assert str(reference["experiment"]["valid_windows"]) == widget(app.metric, "Window valid").value
    assert str(reference["quality_control"]["records_before"]) == widget(app.metric, "Data awal").value
    assert str(reference["quality_control"]["records_after"]) == widget(app.metric, "Data bersih").value
    assert str(reference["quality_control"]["segments"]) == widget(app.metric, "Segmen kontinu").value
    for page in ["Dataset dan QC", "Deret waktu", "Transformasi GASF", "Citra RGB", "Segmentasi K-Means",
                 "Fitur GLCM", "Evaluasi", "Demonstrasi UAS", "Dashboard"]:
        navigate(app, page)
    widget(app.button, "Mulai Demonstrasi").click().run()
    assert app.session_state["navigation"] == "Demonstrasi UAS"


def test_dataset_reuse_and_window_controls():
    app = navigate(fresh_app(), "Dataset dan QC")
    widget(app.button, "Jalankan analisis").click().run()
    assert not app.exception and app.success
    assert "Analisis siap ditinjau" in app.success[0].value
    assert app.session_state["active_run"][1].root == PHASE15
    navigate(app, "Deret waktu")
    metadata = pd.read_csv(PHASE15 / "data/processed/window_metadata.csv")
    one = metadata.iloc[21]
    widget(app.selectbox, "ID window").set_value(one.window_id).run()
    assert widget(app.metric, "Rerata DO").value == f"{format_value(one.do_mean, 3)} mg/L"
    navigate(app, "Citra RGB")
    assert widget(app.selectbox, "ID window").value == one.window_id
    navigate(app, "Segmentasi K-Means")
    widget(app.selectbox, "K untuk melihat peta label dan centroid").set_value(4).run()
    assert not app.exception
    metrics = pd.read_csv(PHASE15 / "outputs/segmentation/segmentation_metrics.csv")
    record = metrics.loc[metrics.window_id.eq(one.window_id) & metrics.k.eq(4)].iloc[0]
    assert widget(app.metric, "Silhouette").value == format_value(record.silhouette)
    assert widget(app.metric, "Davies–Bouldin").value == format_value(record.davies_bouldin)
    widget(app.toggle, "Bandingkan semua K").set_value(True).run()
    expected = metrics[metrics.window_id.eq(one.window_id)].silhouette
    np.testing.assert_allclose(app.dataframe[0].value.Silhouette, expected)


def test_glcm_selectors_and_na_match_cli():
    app = navigate(fresh_app(), "Fitur GLCM")
    data = pd.read_csv(PHASE15 / "outputs/features/glcm_per_angle.csv")
    example = data.loc[data.source.eq("rgb_grayscale") & ~data.correlation_valid & data.angle_degrees.eq(90)].iloc[0]
    widget(app.selectbox, "ID window").set_value(example.window_id).run()
    widget(app.selectbox, "Representasi GLCM").set_value(example.source).run()
    widget(app.selectbox, "Sudut GLCM").set_value(int(example.angle_degrees)).run()
    assert not app.exception
    shown = app.dataframe[0].value.set_index("Fitur")["Nilai"]
    assert shown["Correlation terkoreksi"] == "N/A"
    assert shown["Energy UTS"] == format_value(example.energy_uts)
    assert shown["Homogeneity UTS"] == format_value(example.homogeneity_uts)


def test_evaluation_controls_reference_tables():
    app = navigate(fresh_app(), "Evaluasi")
    widget(app.selectbox, "Kelompok evaluasi K-Means").set_value("500").run()
    widget(app.selectbox, "Sumber fitur").set_value("centroid_grayscale_k3").run()
    widget(app.selectbox, "Statistik DO").set_value("do_min").run()
    widget(app.selectbox, "Skema window").set_value("without_anomalies").run()
    widget(app.selectbox, "Fitur untuk perbandingan tiga skema").set_value("correlation_corrected").run()
    assert not app.exception
    assert app.dataframe[0].value["Window"].tolist() == [500] * 3
    frame = pd.read_csv(PHASE15 / "outputs/evaluation/glcm_do_correlations.csv")
    matching = frame.loc[frame.source.eq("centroid_grayscale_k3") & frame.do_statistic.eq("do_min") &
                         frame.feature.eq("correlation_corrected")]
    comparison = next(item.value for item in app.dataframe if "Skema" in item.value)
    np.testing.assert_allclose(comparison["Pearson r"], matching.pearson_r)


def test_browser_run_matches_phase15_when_available():
    library = RunLibrary(PROJECT)
    original = PROJECT / library.config["source"]
    dataset = DatasetInput(original.name, original.read_bytes())
    result = library._cached(dataset)
    if result is None:
        pytest.skip("Jalankan ulang CSV asli melalui GUI untuk verifikasi integrasi ini.")
    reference = PHASE15
    revised = result.root
    for relative in (
        "data/processed/quality_control_report.csv", "data/processed/window_metadata.csv",
        "data/processed/scaler.json", "outputs/features/glcm_per_angle.csv",
        "outputs/features/glcm_mean_features.csv", "outputs/evaluation/glcm_do_correlations.csv",
        "outputs/evaluation/kmeans_summary.csv",
    ):
        assert (reference / relative).read_bytes() == (revised / relative).read_bytes(), relative
    for relative in ("outputs/gasf/gasf_matrices.npz", "outputs/segmentation/label_maps.npz",
                     "outputs/features/glcm_representations.npz"):
        with np.load(reference / relative) as expected, np.load(revised / relative) as actual:
            for name in expected.files:
                np.testing.assert_array_equal(expected[name], actual[name])
    for group in ("rgb", "segmentation/k2", "segmentation/k3", "segmentation/k4"):
        folder = Path("outputs") / group
        expected_names = sorted(p.name for p in (reference / folder).glob("*.png"))
        assert expected_names == sorted(p.name for p in (revised / folder).glob("*.png"))
        for name in expected_names:
            assert (reference / folder / name).read_bytes() == (revised / folder / name).read_bytes()




def test_demo_examples_show_actual_do_and_quantiles():
    app = navigate(fresh_app(), "Demonstrasi UAS")
    samples = pd.read_csv(PHASE15 / "outputs/evaluation/observed_do_examples.csv")
    assert len(samples) >= 2
    for sample in samples.itertuples():
        widget(app.button, sample.category).click().run()
        assert widget(app.selectbox, "ID window").value == sample.window_id
        assert not app.exception
        assert f"{sample.window_id} · rerata DO {format_value(sample.actual_do, 3)} mg/L" in [
            item.value for item in app.subheader
        ]
