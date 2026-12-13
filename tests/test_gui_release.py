
"""Regresi skala interaktif dan pemisahan artefak ilmiah dari preview."""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np
import pandas as pd
from PIL import Image

from src.gui_science import (
    CLUSTER_RGB, contrast_preview, demo_candidates, display_limits, gray_preview,
    label_colors, nearest_png, preview_bounds, timeline_chart, timeline_frame, window_label,
)
from test_gui import PHASE15, PROJECT, fresh_app, open_detail, widget


def test_timeline_retains_actual_timestamps_and_splits_segments():
    original = pd.read_csv(PHASE15 / "data/processed/cleaned_data.csv")
    frame = timeline_frame(original)
    assert len(frame) == len(original)
    assert frame.observation.tolist() == list(range(1, len(original) + 1))
    assert sorted(frame.timestamp) == sorted(original.timestamp)
    assert frame.timestamp.is_monotonic_increasing
    compact = timeline_chart(frame, "do_mean", "Ringkas").to_dict()
    assert compact["layer"][0]["mark"]["type"] == "rule"
    boundaries = frame.segment_id.ne(frame.segment_id.shift()).sum() - 1
    boundary_data = compact["datasets"][compact["layer"][0]["data"]["name"]]
    assert len(boundary_data) == boundaries
    marks = compact["layer"][1]["layer"]
    assert marks[0]["encoding"]["x"]["title"] == "Urutan pengamatan"
    assert marks[0]["encoding"]["detail"]["field"] == "segment_id"
    assert marks[1]["encoding"]["tooltip"][0]["field"] == "timestamp"
    actual = timeline_chart(frame, "do_mean", "Waktu aktual").to_dict()
    assert actual["layer"][0]["encoding"]["x"]["field"] == "plotted_time"
    assert actual["layer"][0]["encoding"]["detail"]["field"] == "segment_id"


def test_display_scales_constant_and_global():
    local = np.array([26.96, 26.97])
    global_bounds = display_limits([23.05, 33.1])
    local_bounds = display_limits(local)
    assert global_bounds[0] < local_bounds[0] < 26.96 < 26.97 < local_bounds[1] < global_bounds[1]
    lower, upper = display_limits([0, 0])
    assert lower < 0 < upper


def test_nearest_preview_shared_stretch_and_raw_png_unchanged():
    original_path = PHASE15 / "outputs/rgb/W0001.png"
    reference = original_path.read_bytes()
    with Image.open(BytesIO(reference)) as bitmap:
        original = np.array(bitmap)
    before = original.copy()
    bounds = preview_bounds(original)
    preview = contrast_preview(original, bounds)
    reconstructed = np.full_like(original, 13)
    current = contrast_preview(reconstructed, bounds)
    np.testing.assert_array_equal(current[0, 0], preview[original == 13][0])
    np.testing.assert_array_equal(original, before)
    assert not np.array_equal(preview, original)
    assert original_path.read_bytes() == reference
    pixel_blocks = np.asarray(Image.open(BytesIO(nearest_png(preview, factor=3))))
    np.testing.assert_array_equal(pixel_blocks, np.repeat(np.repeat(preview, 3, axis=0), 3, axis=1))
    constant = np.full((3, 3, 3), 17, dtype=np.uint8)
    preserved = contrast_preview(constant, preview_bounds(constant))
    np.testing.assert_array_equal(preserved, constant)
    assert not np.shares_memory(preserved, constant)


def test_discrete_labels_and_gray_preview_have_distinct_semantics():
    labels = np.array([[0, 1], [2, 0]], dtype=np.uint8)
    colors = label_colors(labels)
    np.testing.assert_array_equal(colors[1, 0], CLUSTER_RGB[2])
    assert len(np.unique(colors.reshape(-1, 3), axis=0)) == 3
    gray = np.array([[0, 16, 31]], dtype=np.int16)
    assert gray_preview(gray, 32).tolist() == [[0, 132, 255]]
    assert gray.tolist() == [[0, 16, 31]]


def test_demo_extremes_break_ties_by_window_id():
    windows = pd.DataFrame({"window_id": ["W0002", "W0001"], "do_std": [1.0, 1.0]})
    metrics = pd.DataFrame({"window_id": ["W0002", "W0001", "W0002"], "k": [3, 3, 4],
                            "silhouette": [.4, .4, .8]})
    examples = pd.DataFrame({"category": ["DO relatif rendah", "DO relatif tinggi"],
                             "window_id": ["W0001", "W0002"]})
    presets = demo_candidates(windows, metrics, examples, 3)
    assert presets["Variasi DO tertinggi"] == presets["Silhouette tertinggi"] == presets["Silhouette terendah"] == "W0001"
    assert presets["DO relatif tinggi"] == "W0002"


def test_window_endpoints_and_scoped_preview_state():
    app = open_detail(fresh_app(), "pixels")
    records = pd.read_csv(PHASE15 / "data/processed/window_metadata.csv")
    first, last = records.iloc[0], records.iloc[-1]
    selector = widget(app.selectbox, "ID window")
    assert selector.options[0] == window_label(first)
    selector.set_value(first.window_id).run()
    assert widget(app.button, "Sebelumnya").disabled
    widget(app.button, "Berikutnya").click().run()
    assert widget(app.selectbox, "ID window").value == records.window_id.iloc[1]
    widget(app.radio, "Mode tampilan kanal").set_value("Preview kontras").run()
    widget(app.button, "Beranda").click().run()
    assert widget(app.selectbox, "ID window").value == records.window_id.iloc[1]
    widget(app.selectbox, "ID window").set_value(last.window_id).run()
    assert widget(app.button, "Berikutnya").disabled
    open_detail(app, "pixels")
    assert widget(app.selectbox, "ID window").value == last.window_id
    assert widget(app.radio, "Mode tampilan kanal").value == "Preview kontras"


def test_research_integrity_against_release_snapshot():
    baseline = PROJECT / "snapshots/before_gui_final/protected.json"
    if not baseline.is_file():
        import pytest
        pytest.skip("Manifest snapshot pra-rilis diperlukan untuk verifikasi integritas lokal.")
    checksums = json.loads(baseline.read_text(encoding="utf-8"))
    # The previous app health probe appended a line to its operational log.
    # Keep the snapshot intact and verify every research artifact byte-for-byte.
    checksums.pop("runs/ui-phase17/streamlit.log", None)
    for path, expected in checksums.items():
        assert sha256((PROJECT / path).read_bytes()).hexdigest() == expected, path
