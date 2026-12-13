"""Integrasi Concept C dengan data aktual dan kontrol satu halaman."""
import numpy as np
import pandas as pd
from PIL import Image

from src.gui_science import CLUSTERS, contrast_preview, preview_bounds
from src.gui_results import probability_grid
from test_gui import PHASE15, fresh_app, open_detail, widget


def test_palette_and_probability_cells():
    assert CLUSTERS == ("#38BDF8", "#34D399", "#FBBF24", "#A78BFA")
    for n in (3, 32):
        grid = probability_grid(np.eye(n) / n)
        assert grid.count("<span ") == n**2
        assert f"P({n-1}, {n-1})" in grid
        assert f"--n:{n}" in grid


def test_studio_selection_survives_closing_details():
    app = open_detail(fresh_app(), "segmentation")
    k = "K untuk melihat peta label dan centroid"
    widget(app.selectbox, k).set_value(2).run()
    widget(app.radio, "Mode tampilan citra").set_value("Intensitas asli").run()
    open_detail(app, "glcm")
    widget(app.selectbox, "Sudut GLCM").set_value(135).run()
    open_detail(app, "segmentation")
    assert widget(app.selectbox, k).value == 2
    assert widget(app.radio, "Mode tampilan citra").value == "Intensitas asli"
    open_detail(app, "glcm")
    assert widget(app.selectbox, "Sudut GLCM").value == 135


def test_demo_starts_with_preview_and_selects_actual_extreme():
    app = fresh_app()
    assert widget(app.radio, "Mode tampilan citra").value == "Preview kontras"
    open_detail(app, "centroids")
    widget(app.button, "Silhouette K=3 tertinggi").click().run()
    metrics = pd.read_csv(PHASE15 / "outputs/segmentation/segmentation_metrics.csv")
    expected = metrics[metrics.k == 3].sort_values(["silhouette", "window_id"], ascending=[False, True]).iloc[0]
    assert widget(app.selectbox, "ID window").value == expected.window_id
    assert not app.exception


def test_pixel_inspector_uses_unmodified_original():
    app = open_detail(fresh_app(), "pixels")
    widget(app.radio, "Mode tampilan kanal").set_value("Preview kontras").run()
    ws = widget(app.selectbox, "ID window").value
    with Image.open(PHASE15 / f"outputs/rgb/{ws}.png") as png:
        raw = np.array(png)
    y, x = np.argwhere((raw != contrast_preview(raw, preview_bounds(raw))).any(axis=2))[-1]
    widget(app.number_input, "X · kolom").set_value(int(x)).run()
    widget(app.number_input, "Y · baris").set_value(int(y)).run()
    assert not app.exception
    rgb = str(tuple(map(int, raw[y, x])))
    assert any(rgb in block.proto.body for block in app.get("html"))
