import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app import MENUS
from src.demo_workspace import DatasetInput, RunLibrary, inspect_dataset
from src.gui_views import format_value


PROJECT = Path(__file__).resolve().parents[1]
PHASE15 = PROJECT / "runs" / "phase15"


def fresh_app():
    return AppTest.from_file(str(PROJECT / "app.py"), default_timeout=25).run()


def widget(group, label):
    return next(item for item in group if item.label == label)


def open_detail(app, key):
    menu = next(group for group, options in MENUS.items() if key in options)
    widget(app.menu_button, menu).click(key).run()
    assert not app.exception
    assert app.session_state["view"] == key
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


def test_single_page_and_all_details():
    app = fresh_app()
    reference = json.loads((PHASE15 / "outputs/evaluation/pipeline_summary.json").read_text(encoding="utf-8"))
    assert not app.exception
    assert app.button[0].label == "Beranda"
    assert all("Aqualab Studio" not in block.proto.body for block in app.get("html"))
    assert list(MENUS) == [m.label for m in app.menu_button]
    assert sum(s.label == "ID window" for s in app.selectbox) == 1
    assert not app.expander
    assert any("Data tabular" in block.proto.body for block in app.get("html"))
    for group in MENUS.values():
        for key in group:
            open_detail(app, key)
    open_detail(app, "qc")
    assert str(reference["experiment"]["valid_windows"]) == widget(app.metric, "Window valid").value
    assert str(reference["quality_control"]["records_before"]) == widget(app.metric, "Data awal").value
    assert str(reference["quality_control"]["records_after"]) == widget(app.metric, "Data bersih").value
    assert not any(s.label == "ID window" for s in app.selectbox)
    assert str(reference["quality_control"]["segments"]) == widget(app.metric, "Segmen kontinu").value


def test_window_boundaries_and_return_from_evaluation():
    app = fresh_app()
    ids = pd.read_csv(PHASE15 / "data/processed/window_metadata.csv").window_id
    for edge, disabled, enabled, adjacent in [
        (0, "Sebelumnya", "Berikutnya", 1), (-1, "Berikutnya", "Sebelumnya", -2)
    ]:
        widget(app.selectbox, "ID window").set_value(ids.iloc[edge]).run()
        assert widget(app.button, disabled).disabled
        widget(app.button, enabled).click().run()
        assert widget(app.selectbox, "ID window").value == ids.iloc[adjacent]
    open_detail(app, "samples")
    assert not any(s.label == "ID window" for s in app.selectbox)
    widget(app.button, "Beranda").click().run()
    assert not app.exception
    assert widget(app.selectbox, "ID window").value == ids.iloc[-2]


def test_data_upload_mode_and_back():
    app = fresh_app()
    widget(app.radio, "Sumber CSV").set_value("Unggah CSV").run()
    assert not app.exception and len(app.get("file_uploader")) == 1
    assert "Pilih CSV" in app.info[0].value
    widget(app.radio, "Sumber CSV").set_value("Dataset lokal").run()
    assert not app.exception and widget(app.selectbox, "ID window").value


def test_dataset_reuse_and_window_controls():
    app = fresh_app()
    widget(app.button, "Jalankan Analisis").click().run()
    assert not app.exception and app.success
    assert "Analisis siap ditinjau" in app.success[0].value
    assert app.session_state["active_run"][1].root == PHASE15
    metadata = pd.read_csv(PHASE15 / "data/processed/window_metadata.csv")
    one = metadata.iloc[21]
    widget(app.selectbox, "ID window").set_value(one.window_id).run()
    assert any(f"{format_value(one.do_mean, 3)} mg/L" in b.proto.body for b in app.get("html"))
    open_detail(app, "gasf")
    assert widget(app.selectbox, "ID window").value == one.window_id
    open_detail(app, "segmentation")
    widget(app.selectbox, "K untuk melihat peta label dan centroid").set_value(4).run()
    assert not app.exception
    metrics = pd.read_csv(PHASE15 / "outputs/segmentation/segmentation_metrics.csv")
    record = metrics.loc[metrics.window_id.eq(one.window_id) & metrics.k.eq(4)].iloc[0]
    assert widget(app.metric, "Silhouette").value == format_value(record.silhouette)
    assert widget(app.metric, "Davies–Bouldin").value == format_value(record.davies_bouldin)
    open_detail(app, "centroids")
    widget(app.toggle, "Bandingkan semua K").set_value(True).run()
    expected = metrics[metrics.window_id.eq(one.window_id)].silhouette
    np.testing.assert_allclose(app.dataframe[0].value.Silhouette, expected)


def test_glcm_selectors_and_na_match_cli():
    app = open_detail(fresh_app(), "glcm")
    data = pd.read_csv(PHASE15 / "outputs/features/glcm_per_angle.csv")
    example = data.loc[data.source.eq("rgb_grayscale") & ~data.correlation_valid & data.angle_degrees.eq(90)].iloc[0]
    widget(app.selectbox, "ID window").set_value(example.window_id).run()
    open_detail(app, "grayscale")
    widget(app.selectbox, "Representasi GLCM").set_value(example.source).run()
    widget(app.selectbox, "Sudut GLCM").set_value(int(example.angle_degrees)).run()
    assert not app.exception
    shown = app.dataframe[0].value.set_index("Fitur")["90°"]
    assert shown["Correlation"] == "N/A"
    assert shown["Energy"] == format_value(example.energy_uts)
    assert shown["Homogeneity"] == format_value(example.homogeneity_uts)
    open_detail(app, "glcm")
    main = app.dataframe[0].value.set_index("Fitur")
    assert list(main.columns) == ["0°", "45°", "90°", "135°", "Rata-rata"]
    expected = data.loc[data.source.eq("segmented_labels_k3") & data.window_id.eq(example.window_id)]
    means = pd.read_csv(PHASE15 / "outputs/features/glcm_mean_features.csv")
    mean = means.loc[means.source.eq("segmented_labels_k3") & means.window_id.eq(example.window_id)].iloc[0]
    for name, field in [("Contrast", "contrast"), ("Correlation", "correlation_corrected"),
                        ("Energy", "energy_uts"), ("Homogeneity", "homogeneity_uts")]:
        for obs in expected.itertuples():
            assert main.at[name, f"{obs.angle_degrees}°"] == format_value(getattr(obs, field))
        assert main.at[name, "Rata-rata"] == format_value(mean[field])


def test_evaluation_controls_reference_tables():
    app = open_detail(fresh_app(), "evaluation")
    totals = app.dataframe[0].value
    open_detail(app, "samples")
    widget(app.selectbox, "Kelompok evaluasi K-Means").set_value("500").run()
    widget(app.selectbox, "Sumber fitur").set_value("centroid_grayscale_k3").run()
    widget(app.selectbox, "Statistik DO").set_value("do_min").run()
    widget(app.selectbox, "Skema window").set_value("without_anomalies").run()
    widget(app.selectbox, "Fitur untuk perbandingan tiga skema").set_value("correlation_corrected").run()
    assert not app.exception
    assert app.dataframe[0].value["Window"].tolist() == [500] * 3
    scores = pd.read_csv(PHASE15 / "outputs/evaluation/kmeans_summary.csv")
    total = scores[scores.subset.eq("all")]
    np.testing.assert_allclose(totals["Silhouette ↑"], total.silhouette_mean)
    np.testing.assert_allclose(totals["Davies–Bouldin ↓"], total.davies_bouldin_mean)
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
    app = fresh_app()
    samples = pd.read_csv(PHASE15 / "outputs/evaluation/observed_do_examples.csv")
    assert len(samples) >= 2
    for sample in samples.itertuples():
        widget(app.button, sample.category).click().run()
        assert widget(app.selectbox, "ID window").value == sample.window_id
        assert not app.exception
        assert any(f"{format_value(sample.actual_do, 3)} mg/L" in b.proto.body for b in app.get("html"))


def test_home_window_and_aggregate_scopes():
    app = fresh_app()
    samples = pd.read_csv(PHASE15 / "outputs/evaluation/observed_do_examples.csv")
    features = pd.read_csv(PHASE15 / "outputs/features/glcm_mean_features.csv")
    results = pd.read_csv(PHASE15 / "outputs/evaluation/glcm_do_correlations.csv")
    sample_r = results.loc[
        results.sampling.eq("overlapping") & results.source.eq("segmented_labels_k3")
        & results.feature.eq("homogeneity_uts") & results.do_statistic.eq("do_mean")
    ].iloc[0]
    with np.load(PHASE15 / "data/processed/windows.npz") as windows:
        for sample in samples.itertuples():
            widget(app.selectbox, "ID window").set_value(sample.window_id).run()
            assert not app.exception
            story = next(x.proto.body for x in app.get("html") if 'class="workflow"' in x.proto.body)
            assert story.count("data:image/svg+xml;base64,") == 3
            values = windows["values"][list(windows["window_ids"]).index(sample.window_id)]
            rows = story.split("<tbody>")[1].split("</tbody>")[0].split("<tr>")[1:]
            assert len(rows) == len(values)
            for row, record in zip(rows, values, strict=True):
                assert "".join(f"<td>{format_value(v, 3)}</td>" for v in record) in row
            feature = features.loc[features.window_id.eq(sample.window_id)
                                   & features.source.eq("segmented_labels_k3")].iloc[0]
            assert f"<td>Homogeneity</td><td>{format_value(feature.homogeneity_uts)}</td>" in story
            assert (f"<td>Homogeneity</td><td>{format_value(sample_r.pearson_r)}</td>"
                    f"<td>{format_value(sample_r.spearman_r)}</td>") in story
