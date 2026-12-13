"""Segmentasi, tekstur dan evaluasi hasil penelitian tersimpan."""
import numpy as np
import pandas as pd
import streamlit as st
from skimage.feature import graycomatrix

from html import escape

from src.glcm import GLCM_SOURCE_NAMES, rendered_centroid_palette
from src.gui_science import (
    CLUSTERS, CONTRAST, comparison_png, contrast_preview, correlation_chart, demo_candidates,
    gray_preview, label_colors, preview_bounds,
)
from src.gui_views import (
    window_values, window_story,
    FEATURES, METRICS, SAMPLES, TARGETS, array_file, choose_window, display_png, format_value,
    numeric_table, image_file, label_and_k, label_legend, metadata, metric_cards, picture, png_array,
    preview_mode, readings, render, set_window, show_preview_detail, table, title, toolbar,
)


PRIMARY_FEATURES = {"contrast": "Contrast", "correlation_corrected": "Correlation",
                    "energy_uts": "Energy", "homogeneity_uts": "Homogeneity"}
LABEL_SOURCE = "segmented_labels_k3"


def segmentation_metrics(root):
    return table(root, "outputs/segmentation/segmentation_metrics.csv")


def stored_segmentation(root, window, k):
    path = image_file(root, f"segmentation/k{k}", window)
    labels = label_and_k(root, window, k)
    if not path.is_file() or np.any(labels < 0):
        return None, None
    return png_array(path), labels


def image_comparison(root, ws, k, mode, save):
    path = image_file(root, "rgb", ws)
    original = png_array(path)
    bounds = preview_bounds(original)
    reconstruction, labels = stored_segmentation(root, ws, k)

    def preview(pixels):
        return contrast_preview(pixels, bounds) if mode == CONTRAST else pixels

    left = preview(original)
    right = preview(reconstruction) if reconstruction is not None else None
    colored = label_colors(labels) if labels is not None else None
    tiles = picture(left, "Citra GASF RGB", f"{len(left)} × {len(left)} px")
    if right is not None:
        tiles += picture(right, "Rekonstruksi centroid", f"K={k}")
        tiles += picture(colored, "Peta label", f"K={k}")
    st.html(f'<div class="pair demo">{tiles}</div>')
    if right is None:
        st.info(f"Rekonstruksi K={k} tidak tersedia untuk window ini.")
    show_preview_detail(mode, bounds)
    if right is not None:
        save.download_button("Simpan hasil", comparison_png(left, right, colored, ws, k, mode),
                           file_name=f"{ws}-perbandingan-k{k}-{'preview' if mode == CONTRAST else 'asli'}.png",
                           mime="image/png", on_click="ignore", icon=":material/download:", type="primary")
    return reconstruction, labels, bounds


def segment_view(root, scope, config, *, detailed=False):
    k_options = config["k_values"]
    with toolbar():
        row = choose_window(root, scope, "studio")
        k = st.selectbox("K untuk melihat peta label dan centroid", k_options, width=90, label_visibility="collapsed",
                         index=k_options.index(config["primary_k"]), format_func=lambda value: f"K={value}",
                         key=f"segment-k:{scope}", persist_state="session")
        mode = preview_mode("segment", scope)
        presets = st.container(horizontal=True, key="presets", vertical_alignment="center", gap="xsmall")
        save = st.container(width="content")
    ws = row.window_id
    metrics = segmentation_metrics(root)
    selected = metrics.loc[metrics.window_id.eq(ws)]
    record = selected.loc[selected.k.eq(k)].iloc[0]
    examples = table(root, "outputs/evaluation/observed_do_examples.csv")
    candidates = demo_candidates(metadata(root), metrics, examples, config["primary_k"])
    with presets:
        for name, window in candidates.items():
            if not name.startswith("Silhouette"):
                st.button(name, on_click=set_window, args=(scope, window),
                          type="primary" if window == ws else "secondary")
    metric_cards([
        ("Rerata DO", f"{format_value(row.do_mean, 3)} mg/L"),
        ("Simpangan baku DO", f"{format_value(row.do_std, 3)} mg/L"),
        ("Silhouette", format_value(record.silhouette)),
        ("Davies–Bouldin", format_value(record.davies_bouldin)),
    ])
    if record.status != "ok":
        st.caption(str(record.reason) if pd.notna(record.reason) else "Metrik tidak tersedia.")
    if detailed:
        reconstruction, labels = stored_segmentation(root, ws, k)
        bounds = preview_bounds(png_array(image_file(root, "rgb", ws)))
        show_preview_detail(mode, bounds)
    else:
        reconstruction, labels, bounds = image_comparison(root, ws, k, mode, save)
    if labels is not None and not detailed:
        entries = ""
        for i, count in enumerate(np.bincount(labels.ravel(), minlength=k)):
            entries += (f'<div class="cluster"><i style="--swatch:{CLUSTERS[i]}"></i>'
                        f'<div>Klaster {i}</div><div>{count} px · '
                        f'{format_value(100 * count / labels.size, 1)}%</div></div>')
        st.html(f'<div class="legend" aria-label="Legenda klaster">{entries}</div>')
    if not detailed:
        st.caption("Warna label membedakan klaster piksel. Setiap klaster dapat memiliki arti berbeda antarwindow.")
    return row, dict(k=k, mode=mode, candidates=candidates, selected=selected, record=record,
                     reconstruction=reconstruction, labels=labels, bounds=bounds)


def segment_details(root, scope, ws, config, *, k, mode, candidates, selected, record, reconstruction, labels, bounds):
    k_options = config["k_values"]
    parameters, compare = st.columns([1, 2], gap="medium")
    with parameters.container(border=True, gap="small"):
        title("Centroid RGB asli", f"{ws} · K={k}")
        readings([("Inertia", format_value(record.inertia))])
        if labels is not None:
            palette = rendered_centroid_palette(labels, reconstruction, k)
            readings([(f"Centroid {i}", f"RGB{tuple(map(int, color))}") for i, color in enumerate(palette)])
        with st.container(horizontal=True):
            st.download_button("Unduh RGB asli", image_file(root, "rgb", ws).read_bytes(), f"{ws}-rgb.png",
                               mime="image/png", on_click="ignore")
            if labels is not None:
                st.download_button("Unduh centroid asli", image_file(root, f"segmentation/k{k}", ws).read_bytes(),
                                   f"{ws}-centroid-k{k}.png", mime="image/png", on_click="ignore")
        title("Contoh window")
        with st.container(horizontal=True):
            for name, window in candidates.items():
                if name.startswith("Silhouette"):
                    st.button(name.replace("Silhouette", "Silhouette K=3"), on_click=set_window, args=(scope, window))
    with compare.container(border=True, gap="small"):
        compare_all = st.toggle("Bandingkan semua K", value=True, key=f"all-k:{scope}", persist_state="session")
        if not compare_all:
            if reconstruction is not None:
                display_png(contrast_preview(reconstruction, bounds) if mode == CONTRAST else reconstruction,
                            f"Centroid K={k}", mode)
            return
        for option, col in zip(k_options, st.columns(len(k_options)), strict=True):
            with col:
                bitmap, _ = stored_segmentation(root, ws, option)
                if bitmap is not None:
                    display_png(contrast_preview(bitmap, bounds) if mode == CONTRAST else bitmap,
                                    f"Centroid K={option}", cls="comparison")
                else:
                    st.caption(f"Centroid K={option} tidak tersedia.")
        numeric_table(selected[["k", *METRICS]].rename(columns={"k": "K", **METRICS}))


def probability_grid(matrix):
    n = len(matrix)
    peak = float(matrix.max()) or 1
    cells = []
    for (i, j), value in np.ndenumerate(matrix):
        shade = value / peak
        color = "#101418" if shade > .61 else "#E2E8F0"
        label = f"P({i}, {j}) = {format_value(value, 7)}"
        cells.append(f'<span title="{label}" aria-label="{label}" style="background:rgba(147,204,255,{shade});'
                     f'color:{color}">{format_value(value) if n <= 4 else ""}</span>')
    return f'<div class="matrix" style="--n:{n}">' + ''.join(cells) + '</div>'


def feature_table(observations, mean, names, angles):
    data = {"Fitur": list(names.values())}
    for angle in angles:
        data[f"{angle}°"] = [format_value(observations.at[angle, f]) for f in names]
    data["Rata-rata"] = [format_value(mean[f]) for f in names]
    return pd.DataFrame(data)


def texture_panel(current, n, source, angle, config):
    matrix = graycomatrix(current.astype(np.uint8), [config["glcm_distance"]], [np.deg2rad(angle)],
                          levels=n, symmetric=True, normed=True)[:, :, 0, 0]
    categorical = source == LABEL_SOURCE
    a, b = st.columns(2, gap="medium")
    with a:
        display_png(label_colors(current) if categorical else gray_preview(current, n), "Citra input", GLCM_SOURCE_NAMES[source])
        if categorical:
            label_legend(n)
    with b:
        st.html(f'<div class="plate"><figcaption>Matriks GLCM <span>{angle}° · {n} × {n}</span></figcaption>'
                + probability_grid(matrix) + '</div>')
    if not categorical:
        st.caption(f"Level 0–{n - 1} direntangkan ke 0–255 untuk tampilan.")
        grid = pd.DataFrame(matrix).to_html(float_format=lambda x: format_value(x, 6), border=0)
        st.html(f'<div class="glcm-values" role="region" aria-label="Probabilitas GLCM" tabindex="0">{grid}</div>')


def glcm_view(root, scope, config, row, controls, *, grayscale=False):
    angles = config["angles_degrees"]
    with controls:
        st.markdown("Sudut matriks", width="content")
        angle = st.selectbox("Sudut GLCM", angles, format_func=lambda value: f"{value}°", width=100,
                             label_visibility="collapsed", key=f"glcm-angle:{scope}", persist_state="session")
        st.caption(f"Jarak {config['glcm_distance']} piksel")
        if not grayscale:
            st.caption(f"GLCM utama tetap memakai peta label K={config['primary_k']} saat K pada menu Segmentasi berubah.")
    ws = row.window_id
    payload = array_file(root / "outputs/features/glcm_representations.npz")
    index = np.flatnonzero(payload["window_ids"] == ws)[0]
    k, levels = config["primary_k"], config["glcm_levels"]
    choices = {
        "segmented_labels_k3": (payload["labels"][index], k),
        "centroid_grayscale_k3": (payload["centroid_grayscale"][index], levels),
        "rgb_grayscale": (payload["rgb_grayscale"][index], levels),
    }
    features = table(root, "outputs/features/glcm_per_angle.csv")
    means = table(root, "outputs/features/glcm_mean_features.csv")

    def show_features(source, extra=False):
        current, n = choices[source]
        if (current < 0).any():
            st.info("Representasi ini tidak tersedia untuk window terpilih.")
            return
        obs = features.loc[features.window_id.eq(ws) & features.source.eq(source)].set_index("angle_degrees")
        mean = means.loc[means.window_id.eq(ws) & means.source.eq(source)].iloc[0]
        images, features_table = st.columns([1, 1.1], gap="medium")
        with images.container(border=True):
            texture_panel(current, n, source, angle, config)
        with features_table.container(border=True):
            title("Fitur tekstur", GLCM_SOURCE_NAMES[source])
            st.dataframe(feature_table(obs, mean, PRIMARY_FEATURES, angles), hide_index=True, width="stretch")
            st.caption("Sel yang lebih terang menunjukkan pasangan yang lebih sering muncul. Tabel mencakup semua sudut.")
        valid = int(mean.correlation_valid_angles)
        if valid < len(angles):
            st.caption(f"Correlation N/A jika varians marginal terlalu kecil atau pasangan kosong. "
                       f"Rerata memakai {valid}/{len(angles)} sudut valid.")
        other = {f: name for f, name in FEATURES.items() if f not in PRIMARY_FEATURES}
        if extra:
            st.dataframe(feature_table(obs, mean, other, angles), hide_index=True)
        else:
            with st.expander("Fitur tambahan dan varian scikit-image"):
                st.dataframe(feature_table(obs, mean, other, angles), hide_index=True)
                st.caption("Energy scikit-image = √ASM. Homogeneity scikit-image memakai kuadrat selisih level.")

    if not grayscale:
        show_features(LABEL_SOURCE)
    else:
        source = st.selectbox("Representasi GLCM", [s for s in choices if s != LABEL_SOURCE],
                              format_func=GLCM_SOURCE_NAMES.get, key=f"glcm-source:{scope}", persist_state="session")
        show_features(source, extra=True)
    with st.expander("Definisi fitur UTS"):
        st.write("Energy menggunakan ASM, jumlah kuadrat probabilitas. Homogeneity memakai penyebut 1 + |i − j|. "
                 "Correlation mengukur hubungan antarlevel piksel. Fitur berbasis jarak dipengaruhi penomoran label.")


def primary_correlations(assessment):
    core = assessment.loc[assessment.source.eq(LABEL_SOURCE) & assessment.do_statistic.eq("do_mean")
                          & assessment.sampling.eq("overlapping") & assessment.feature.isin(PRIMARY_FEATURES)]
    return core.set_index("feature").reindex(PRIMARY_FEATURES).reset_index()


def evaluation_view(root, config, *, detailed=False):
    evaluation = "outputs/evaluation"
    summary = table(root, f"{evaluation}/kmeans_summary.csv")
    assessment = table(root, f"{evaluation}/glcm_do_correlations.csv")
    if detailed:
        evaluation_samples(summary, assessment)
        return
    exact = summary.loc[summary.subset.astype(str).eq("all")]
    count = int(exact.windows.iloc[0])
    core = primary_correlations(assessment)
    left, right = st.columns([1, 1.2], gap="medium")
    scores_panel = left.container(border=True)
    relations_panel = right.container(border=True)
    with scores_panel:
        title("Evaluasi K-Means", f"Rerata · {count} window")
        scores = exact[["k", "silhouette_mean", "davies_bouldin_mean"]].rename(columns={
            "k": "K", "silhouette_mean": "Silhouette ↑", "davies_bouldin_mean": "Davies–Bouldin ↓"})
        numeric_table(scores)
    with relations_panel:
        title("Korelasi fitur dengan rerata DO", "Peta label K=3")
        relations = core[["feature", "pearson_r", "spearman_r", "n_pairs"]].copy()
        relations["feature"] = relations.feature.map(PRIMARY_FEATURES)
        relations.columns = ["Fitur", "Pearson r", "Spearman ρ", "Pasangan valid"]
        numeric_table(relations)
    with scores_panel:
        st.caption("Silhouette yang lebih tinggi dan Davies–Bouldin yang lebih rendah menunjukkan pemisahan klaster yang lebih baik.")
        title("Hasil terbaik per metrik")
        for field, metric, lower in (("silhouette_mean", "Silhouette tertinggi", False),
                                     ("davies_bouldin_mean", "Davies–Bouldin terendah", True)):
            optimum = exact[field].min() if lower else exact[field].max()
            winners = ", ".join(f"K={k}" for k in exact.loc[exact[field].eq(optimum), "k"])
            readings([(metric, f"{winners} · {format_value(optimum)}" if winners else "N/A")])
    with relations_panel:
        title("Korelasi terkuat berdasarkan nilai absolut")
        for field, label in [("pearson_r", "Pearson"), ("spearman_r", "Spearman")]:
            values = core[field].dropna()
            if not values.empty:
                best = core.loc[values.abs().idxmax()]
                readings([(label, f"{PRIMARY_FEATURES[best.feature]} · {format_value(best[field])}")])
            else:
                st.caption(f"{label} tidak terdefinisi untuk sampel ini.")
        overlap = config["window_size"] - config["stride"]
        st.caption(f"DO turut membentuk kanal merah. Dua window berurutan dalam satu segmen berbagi {overlap}/{config['window_size']} titik. "
                   "Hubungan ini bersifat deskriptif dan tidak membuktikan sebab-akibat.")


def evaluation_samples(summary, assessment):
    with st.container(border=True, gap="small"):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown("**Metrik K-Means per subset**", width="content")
            groups = summary.subset.astype(str).unique()
            subgroup = st.selectbox("Kelompok evaluasi K-Means", groups, index=list(groups).index("all"),
                                    format_func=lambda key: "Seluruh window valid" if key == "all" else f"{key} window",
                                    width=210, label_visibility="collapsed")
            field = st.selectbox("Metrik K-Means", list(METRICS), format_func=METRICS.get,
                                 width=180, label_visibility="collapsed")
        subset_scores = summary.loc[summary.subset.astype(str).eq(subgroup)]
        columns = {"windows": "Window", "k": "K", "status_ok": "Valid", "status_partial": "Parsial",
                   "status_skipped": "Dilewati", f"{field}_n": "Skor valid", f"{field}_mean": "Rerata",
                   f"{field}_median": "Median", f"{field}_std": "Simpangan baku"}
        numeric_table(subset_scores[list(columns)].rename(columns=columns))
    with st.container(border=True, gap="small"):
        title("Korelasi dan perbandingan sampel")
        a, b, c = st.columns(3)
        source = a.selectbox("Sumber fitur", list(GLCM_SOURCE_NAMES), format_func=GLCM_SOURCE_NAMES.get)
        target = b.selectbox("Statistik DO", list(TARGETS), format_func=TARGETS.get)
        group = c.selectbox("Skema window", list(SAMPLES), format_func=SAMPLES.get)
        subset = assessment.loc[assessment.source.eq(source) & assessment.do_statistic.eq(target)]
        columns = {"feature": "Fitur", "sampling": "Skema", "n_pairs": "Pasangan valid",
                   "pearson_r": "Pearson r", "spearman_r": "Spearman ρ"}
        current = subset.loc[subset.sampling.eq(group), ["feature", "n_pairs", "pearson_r", "spearman_r"]].copy()
        current["feature"] = current.feature.map(FEATURES)
        current = current.rename(columns=columns)
        chart, results = st.columns([1, 1.1])
        with chart:
            render(correlation_chart(current).properties(height=306), "Koefisien Pearson dan Spearman, skala −1 sampai 1")
        with results:
            numeric_table(current)
        feature = st.selectbox("Fitur untuk perbandingan tiga skema", list(FEATURES), format_func=FEATURES.get)
        comparison = subset.loc[subset.feature.eq(feature), ["sampling", "n_pairs", "pearson_r", "spearman_r"]].copy()
        comparison["sampling"] = comparison.sampling.map(SAMPLES)
        numeric_table(comparison.rename(columns=columns))


def overview(root, scope, config, checked):
    k = config["primary_k"]
    metrics = segmentation_metrics(root)
    examples = table(root, "outputs/evaluation/observed_do_examples.csv")
    candidates = demo_candidates(metadata(root), metrics, examples, k)
    st.html('<div class="intro"><h1>Dari data kualitas air ke citra RGB</h1>'
            '<p>Setiap citra merangkum perubahan oksigen terlarut (DO), temperatur, dan pH di kolam ikan nila. '
            'Analisis ini mengukur korelasi fitur tekstur dengan rerata DO.</p></div>')
    with toolbar():
        row = choose_window(root, scope, "studio")
        with st.container(horizontal=True, key="presets", vertical_alignment="center", gap="xsmall"):
            for name, window in candidates.items():
                if not name.startswith("Silhouette"):
                    st.button(name, on_click=set_window, args=(scope, window),
                              type="primary" if window == row.window_id else "secondary")
        mode = preview_mode("segment", scope)
    ws = row.window_id
    values = window_values(root, ws)
    original = png_array(image_file(root, "rgb", ws))
    bounds = preview_bounds(original)
    rgb = contrast_preview(original, bounds) if mode == CONTRAST else original
    story = window_story(row, values, config["interval_minutes"], rgb, mode)
    centroid, labels = stored_segmentation(root, ws, k)
    if labels is not None:
        shown = contrast_preview(centroid, bounds) if mode == CONTRAST else centroid
        pair = picture(shown, "Centroid") + picture(label_colors(labels), "Peta label")
    else:
        pair = "Segmentasi tidak tersedia pada window ini."
    features = table(root, "outputs/features/glcm_mean_features.csv")
    matched = features.loc[features.window_id.eq(ws) & features.source.eq(LABEL_SOURCE)]
    means = matched.iloc[0] if not matched.empty else {}
    texture = "".join(f'<tr><td>{name}</td><td>{format_value(means.get(field, np.nan))}</td></tr>'
                      for field, name in PRIMARY_FEATURES.items())
    scores = primary_correlations(table(root, "outputs/evaluation/glcm_do_correlations.csv"))
    rates = "".join(
        f'<tr><td>{PRIMARY_FEATURES[item.feature]}</td><td>{format_value(item.pearson_r)}</td>'
        f'<td>{format_value(item.spearman_r)}</td><td>{format_value(item.n_pairs, 0)}</td></tr>'
        for item in scores.itertuples()
    )
    st.html(f"""<div class="workflow">{story}
    <section><header><em>04</em>Segmentasi K-Means<small>K={k}</small></header>
      <div class="seg-pair">{pair}</div>
      <footer>K-Means mengelompokkan piksel berdasarkan warna. Label klaster tidak menyatakan kadar DO.</footer>
    </section>
    <section><header><em>05</em>Fitur tekstur GLCM<small>{escape(ws)}</small></header>
      <table><thead><tr><th>Fitur peta label</th><th>Rerata fitur</th></tr></thead><tbody>{texture}</tbody></table>
      <footer>Rerata DO window ini {format_value(row.do_mean, 3)} mg/L. Tiap fitur dirata-ratakan dari sudut yang valid.</footer>
    </section>
    <section><header><em>06</em>Korelasi dengan rerata DO<small>{checked[-1]} window</small></header>
      <table><thead><tr><th>Fitur</th><th>Pearson r</th><th>Spearman ρ</th><th>Pasangan</th></tr></thead>
      <tbody>{rates}</tbody></table>
      <footer>DO ikut membentuk citra dan window saling tumpang tindih. Korelasi ini bersifat deskriptif.</footer>
    </section></div>""")
    if mode == CONTRAST and bounds[1] > bounds[0]:
        st.caption("Preview kontras hanya mengubah tampilan. Analisis tetap menggunakan intensitas asli.")
    else:
        show_preview_detail(mode, bounds)
