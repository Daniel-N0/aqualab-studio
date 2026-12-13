"""Halaman segmentasi, fitur tekstur, evaluasi, dan demonstrasi."""
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from skimage.feature import graycomatrix

from src.glcm import GLCM_SOURCE_NAMES, rendered_centroid_palette
from src.gui_science import (
    CONTRAST, PRIMARY, chart_style, comparison_png, contrast_preview, correlation_chart,
    demo_candidates, gray_preview, CLUSTERS, label_colors, preview_bounds, score_chart,
)
from src.gui_views import (
    FEATURES, METRICS, SAMPLES, TARGETS, array_file, choose_window, display_png, format_value,
    gasf_panels, image_file, label_and_k, label_legend, matched_array, metadata, metric_cards,
    png_array, preview_mode, render, readings, title, toolbar, workspace, picture, series_chart, set_window, show_preview_detail,
    table, window_detail, window_values,
)


def segmentation_metrics(root):
    return table(root, "outputs/segmentation/segmentation_metrics.csv")


def stored_segmentation(root, window, k):
    path = image_file(root, f"segmentation/k{k}", window)
    labels = label_and_k(root, window, k)
    if not path.is_file() or np.any(labels < 0):
        return None, None
    return png_array(path), labels


def show_segment_metrics(record, row):
    title("Metrik Window", row.window_id)
    metric_cards([("Rerata DO", f"{format_value(row.do_mean, 3)} mg/L"), ("Silhouette", format_value(record.silhouette))])
    metric_cards([("Davies–Bouldin", format_value(record.davies_bouldin)), ("Inertia", format_value(record.inertia))])
    if record.status != "ok":
        st.caption("N/A berarti skor tidak terdefinisi untuk konfigurasi ini.")
        if pd.notna(record.reason):
            with st.expander("Detail metrik yang tidak tersedia"):
                st.write(record.reason)


def image_comparison(root, ws, k, mode, *, demo=False):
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
        tiles += picture(right, "Rekonstruksi centroid", f"K = {k}")
        if demo:
            tiles += picture(colored, "Peta label", f"K = {k}")
    st.html(f'<div class="pair {"demo" if demo else ""}">{tiles}</div>')
    if right is None:
        st.info(f"Rekonstruksi K={k} tidak tersedia untuk window ini.")
    elif demo:
        label_legend(k)
    show_preview_detail(mode, bounds)
    with st.container(horizontal=True, horizontal_alignment="center"):
        st.download_button("Unduh RGB asli", path.read_bytes(), file_name=f"{ws}-rgb.png", mime="image/png",
                           on_click="ignore", icon=":material/download:")
        if right is not None:
            payload = image_file(root, f"segmentation/k{k}", ws).read_bytes()
            st.download_button("Unduh centroid asli", payload, file_name=f"{ws}-centroid-k{k}.png",
                               mime="image/png", on_click="ignore", icon=":material/download:")
            st.download_button("Unduh perbandingan", comparison_png(left, right, colored, ws, k, mode),
                               file_name=f"{ws}-perbandingan-k{k}-{'preview' if mode == CONTRAST else 'asli'}.png",
                               mime="image/png", on_click="ignore", icon=":material/ios_share:")
    return reconstruction, labels, bounds


def segment_view(root, scope, config):
    k_options = config["k_values"]
    with toolbar():
        row = choose_window(root, scope, "segment")
        k = st.selectbox("K untuk melihat peta label dan centroid", k_options, width=95, label_visibility="collapsed",
                         index=k_options.index(config["primary_k"]), format_func=lambda value: f"K={value}",
                         key=f"segment-k:{scope}", persist_state="session")
        mode = preview_mode("segmentation", scope)
        compare = st.toggle("Bandingkan semua K", key=f"all-k:{scope}", persist_state="session", width="content")
    ws = row.window_id
    stage, dock = workspace()
    metrics = segmentation_metrics(root)
    selected = metrics.loc[metrics.window_id.eq(ws)]
    record = selected.loc[selected.k.eq(k)].iloc[0]
    with stage:
        window_detail(row, config["window_size"])
        reconstruction, labels, bounds = image_comparison(root, ws, k, mode)
        if compare:
            for option, col in zip(k_options, st.columns(len(k_options)), strict=True):
                with col:
                    bitmap, _ = stored_segmentation(root, ws, option)
                    if bitmap is not None:
                        display_png(contrast_preview(bitmap, bounds) if mode == CONTRAST else bitmap, f"Centroid K={option}")
                    else:
                        st.caption(f"Centroid K={option} tidak tersedia.")
            st.dataframe(selected[["k", *METRICS]].rename(columns={"k": "K", **METRICS}), hide_index=True)
    with dock:
        title("Inspektor Klaster", f"{ws} · K={k}")
        if labels is not None:
            palette = rendered_centroid_palette(labels, reconstruction, k)
            counts = np.bincount(labels.ravel(), minlength=k)
            st.html('<div class="map">' + picture(label_colors(labels), "Peta label") +
                    '<div><strong>Peta Label Klaster</strong><br>Warna label mengikuti legenda di bawah. '
                    'Angka RGB menunjukkan centroid asli.</div></div>')
            entries = ""
            for i, (rgb, count) in enumerate(zip(palette, counts, strict=True)):
                color = tuple(map(int, rgb))
                entries += (f'<div class="cluster"><i style="--swatch:{CLUSTERS[i]}"></i>'
                            f'<div>Klaster {i}<small>RGB{color}</small></div>'
                            f'<div>{count} px<small>{format_value(100 * count / labels.size, 1)}%</small></div></div>')
            st.html(entries)
        show_segment_metrics(record, row)
        st.caption("ID klaster berlaku dalam citra ini. Kelompok piksel ditentukan oleh jarak warna RGB.")
        with st.expander("Cara membaca metrik"):
            st.write("Silhouette tinggi menandakan pemisahan lebih baik. Davies–Bouldin rendah menunjukkan "
                     "klaster rapat relatif terhadap jarak antarcentroid. Inertia mengukur sebaran dalam klaster.")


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


def glcm_view(root, scope, config):
    with toolbar():
        row = choose_window(root, scope, "glcm")
        controls = st.container(horizontal=True, vertical_alignment="center")
    ws = row.window_id
    payload = array_file(root / "outputs/features/glcm_representations.npz")
    index = np.flatnonzero(payload["window_ids"] == ws)[0]
    k, levels = config["primary_k"], config["glcm_levels"]
    choices = {
        "segmented_labels_k3": (payload["labels"][index], k),
        "centroid_grayscale_k3": (payload["centroid_grayscale"][index], levels),
        "rgb_grayscale": (payload["rgb_grayscale"][index], levels),
    }
    available = [source for source, (values, _) in choices.items() if (values >= 0).all()]
    with controls:
        source = st.selectbox("Representasi GLCM", available, format_func=GLCM_SOURCE_NAMES.get, width=225,
                              label_visibility="collapsed", key=f"glcm-source:{scope}", persist_state="session")
        angle = st.selectbox("Sudut GLCM", config["angles_degrees"], format_func=lambda value: f"{value}°",
                             width=100, label_visibility="collapsed", key=f"glcm-angle:{scope}", persist_state="session")
        st.caption(f"Jarak {config['glcm_distance']} px · symmetric · normed")
    current, n = choices[source]
    matrix = graycomatrix(current.astype(np.uint8), [config["glcm_distance"]], [np.deg2rad(angle)],
                          levels=n, symmetric=True, normed=True)[:, :, 0, 0]
    features = table(root, "outputs/features/glcm_per_angle.csv")
    observation = features.loc[features.window_id.eq(ws) & features.source.eq(source)
                               & features.angle_degrees.eq(angle)].iloc[0]
    means = table(root, "outputs/features/glcm_mean_features.csv")
    mean = means.loc[means.window_id.eq(ws) & means.source.eq(source)].iloc[0]
    stage, dock = workspace()
    categorical = source == "segmented_labels_k3"
    with stage:
        title("Analisis Ko-okurensi", f"{ws} · {n} level")
        a, b = st.columns(2, gap="medium")
        with a:
            display_png(label_colors(current) if categorical else gray_preview(current, n), "Citra masukan", GLCM_SOURCE_NAMES[source])
            if categorical:
                label_legend(n)
            else:
                st.caption(f"Level 0–{n - 1} direntangkan ke 0–255 untuk tampilan.")
        with b:
            st.html(f'<div class="plate"><figcaption>Matriks GLCM <span>{angle}° · {n} × {n}</span></figcaption>'
                    + probability_grid(matrix) + '</div>')
            st.caption(f"Baris i, kolom j mulai dari 0 · biru lebih terang berarti P lebih besar (maks. {format_value(matrix.max())}).")
        with st.expander("Probabilitas setiap pasangan level (i, j)", expanded=n > 4):
            grid = pd.DataFrame(matrix).to_html(float_format=lambda x: format_value(x, 6), border=0)
            st.html(f'<div style="overflow:auto;max-height:210px;font:12px var(--mono)">{grid}</div>')
    with dock:
        title("Inspektor Tekstur", f"{angle}° · {ws}")
        main = ("contrast", "correlation_corrected", "energy_uts", "homogeneity_uts")

        def feature_table(names):
            return pd.DataFrame({"Fitur": [FEATURES[name] for name in names],
                                 "Nilai": [format_value(observation[name]) for name in names]})

        st.dataframe(feature_table(main), hide_index=True)
        st.caption(f"Correlation terkoreksi rata-rata {format_value(mean.correlation_corrected)} · "
                   f"{int(mean.correlation_valid_angles)}/{int(mean.correlation_total_angles)} sudut valid.")
        if not observation.correlation_valid:
            st.info("Correlation N/A. Varians salah satu marginal pada arah ini berada pada atau di bawah ambang.")
        with st.expander("Rerata lintas sudut"):
            st.dataframe(pd.DataFrame({"Fitur": list(FEATURES.values()), "Rerata": [format_value(mean[f]) for f in FEATURES]}), hide_index=True)
        with st.expander("Fitur tambahan dan cara membaca"):
            st.dataframe(feature_table([name for name in FEATURES if name not in main]), hide_index=True)
            st.markdown("- **Contrast** membobot perbedaan level yang lebar.\n"
                        "- **Correlation** mengukur hubungan linear pasangan level jika kedua varians valid.\n"
                        "- **Energy UTS** adalah ASM (jumlah kuadrat probabilitas). Energy scikit-image adalah akar ASM.\n"
                        "- **Homogeneity UTS** memberi bobot lebih tinggi pada pasangan dekat diagonal dengan penyebut 1 + |i − j|. "
                        "Versi scikit-image menggunakan kuadrat selisih level.")
            st.caption("Urutan label dapat memengaruhi fitur yang memakai jarak antarnomor label. "
                       "Grayscale RGB membaca tekstur input, sedangkan grayscale centroid membaca tekstur rekonstruksi.")


def evaluation_view(root, config):
    evaluation = "outputs/evaluation"
    summary = table(root, f"{evaluation}/kmeans_summary.csv")
    membership = table(root, f"{evaluation}/glcm_sample_membership.csv")
    with toolbar():
        st.markdown("**Evaluasi K-Means**", width="content")
        groups = summary.subset.astype(str).unique()
        subgroup = st.selectbox("Kelompok evaluasi K-Means", groups, index=list(groups).index("all"),
                                format_func=lambda option: "Seluruh window valid" if option == "all" else f"{option} window",
                                width=210, label_visibility='collapsed')
    stage, dock = workspace()
    with stage:
        overview, distributions, relationships = st.tabs(["Ringkasan K-Means", "Distribusi", "Korelasi GLCM"])
    with overview:
        exact = summary.loc[summary.subset.astype(str).eq(subgroup)]
        fields = {"k": "K", "windows": "Window", "status_ok": "Valid", "status_partial": "Parsial",
                  "status_skipped": "Terlewati", "silhouette_mean": "Silhouette · rerata",
                  "davies_bouldin_mean": "Davies–Bouldin · rerata", "inertia_mean": "Inertia · rerata"}
        for col, (field, chart_title, lower, limits) in zip(st.columns(2), (
            ("silhouette_mean", "Silhouette Score", False, None),
            ("davies_bouldin_mean", "Davies–Bouldin Index", True, None),
        ), strict=True):
            with col:
                st.markdown(f"**{chart_title}**")
                render(score_chart(exact, field, "Rerata skor", lower_is_better=lower, limits=limits), f"{chart_title} per K")
                optimum = exact[field].min() if lower else exact[field].max()
                winners = ", ".join(f"K={k}" for k in exact.loc[exact[field].eq(optimum), "k"])
                if winners:
                    st.caption(f"{winners} memiliki rerata {'terendah' if lower else 'tertinggi'} ({format_value(optimum)}).")
        st.dataframe(exact[list(fields)].rename(columns=fields), hide_index=True)
        with st.expander("Statistik lengkap per K"):
            st.dataframe(exact, hide_index=True)
        st.markdown("**Sensitivitas terhadap anomali · semua window, scaler tetap**")
        st.dataframe(table(root, "data/processed/anomaly_sensitivity.csv"), hide_index=True)
        pairs = table(root, f"{evaluation}/glcm_sensitivity_pairing.csv")
        st.caption(f"{int(pairs.same_values_fixed_scaler.sum())} pasangan identik dari {len(pairs)} pasangan waktu. "
                   "Lihat Korelasi GLCM untuk membandingkan ketiga skema.")
    with dock:
        title("Ringkasan Evaluasi", "Rerata")
        readings([("Subset K-Means", f"{int(exact.windows.iloc[0])} window"), ("K utama", config["primary_k"])])
        for field, label, lower in (("silhouette_mean", "Silhouette tertinggi", False),
                                    ("davies_bouldin_mean", "DBI terendah", True)):
            optimum = exact[field].min() if lower else exact[field].max()
            winners = ", ".join(f"K={k}" for k in exact.loc[exact[field].eq(optimum), "k"])
            readings([(label, f"{winners} · {format_value(optimum)}")])
        st.caption("Silhouette membandingkan kedekatan piksel terhadap cluster sendiri dan cluster tetangga. "
                   "Davies–Bouldin menilai sebaran cluster relatif terhadap jarak centroid. "
                   "Karena dasar penilaiannya berbeda, dua metrik dapat memilih K berbeda. " + f"K={config['primary_k']} tetap menjadi konfigurasi utama sesuai rancangan UTS.")
        st.markdown("**Sampel GLCM · semua data**")
        readings([(name, int(membership.sampling.eq(key).sum())) for key, name in SAMPLES.items()])
        st.caption("Subset di toolbar hanya mengatur K-Means. DO turut membentuk RGB. Korelasi bersifat deskriptif.")
    with distributions:
        scores = segmentation_metrics(root)
        ids = table(root, f"{evaluation}/temporal_subsets.csv")
        scores = scores.loc[scores.window_id.isin(ids.loc[ids.subset.astype(str).eq(subgroup), "window_id"])]
        metric = st.selectbox("Metrik per window", list(METRICS), format_func=METRICS.get, width=320)
        current = scores[["k", metric]].dropna().assign(K=lambda df: "K=" + df.k.astype(str))
        if not current.empty:
            plot = alt.Chart(current).mark_boxplot(color=PRIMARY).encode(
                x=alt.X("K:N", title=None), y=alt.Y(f"{metric}:Q", title=METRICS[metric], scale=alt.Scale(zero=False)))
            render(chart_style(plot.properties(height=220)), f"Distribusi {METRICS[metric]}")
        d_source, d_group = st.columns(2)
        source = d_source.selectbox("Sumber distribusi GLCM", list(GLCM_SOURCE_NAMES), format_func=GLCM_SOURCE_NAMES.get)
        sampling = d_group.selectbox("Sampel distribusi GLCM", list(SAMPLES), format_func=SAMPLES.get)
        dist = table(root, f"{evaluation}/glcm_distribution_summary.csv")
        dist = dist.loc[dist.source.eq(source) & dist.sampling.eq(sampling)].copy()
        dist["feature"] = dist.feature.map(FEATURES)
        st.dataframe(dist.drop(columns=["source", "sampling"]).rename(columns={"feature": "Fitur", "valid": "Valid",
                                                                              "invalid": "N/A"}), hide_index=True)
    with relationships:
        assessment = table(root, f"{evaluation}/glcm_do_correlations.csv")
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
        render(correlation_chart(current), "Koefisien Pearson dan Spearman, skala −1 sampai 1")
        coefficient_fields = ["Pearson r", "Spearman ρ"]
        st.dataframe(current.assign(**{field: current[field].map(format_value) for field in coefficient_fields}), hide_index=True)
        feature = st.selectbox("Fitur untuk perbandingan tiga skema", list(FEATURES), format_func=FEATURES.get)
        comparison = subset.loc[subset.feature.eq(feature), ["sampling", "n_pairs", "pearson_r", "spearman_r"]].copy()
        comparison["sampling"] = comparison.sampling.map(SAMPLES)
        st.dataframe(comparison.rename(columns=columns), hide_index=True, column_config={field: st.column_config.NumberColumn(field, format="%.4f") for field in coefficient_fields})
        overlap = config["window_size"] - config["stride"]
        st.caption(f"DO ikut membentuk kanal merah. Window bertetangga berbagi {overlap}/{config['window_size']} titik. "
                   "Window terpisah pun dapat berkaitan secara temporal. Pearson dan Spearman mengukur asosiasi deskriptif dengan DO. Correlation GLCM mengukur hubungan antarpasangan piksel.")


def demo_view(root, scope, config):
    k = config["primary_k"]
    examples = table(root, "outputs/evaluation/observed_do_examples.csv")
    metrics = segmentation_metrics(root)
    candidates = demo_candidates(metadata(root), metrics, examples, k)
    with toolbar():
        row = choose_window(root, scope, "demo")
        mode = preview_mode("demo", scope)
        st.caption("Kontras hanya untuk visualisasi" if mode == CONTRAST else "Intensitas PNG asli")
    ws = row.window_id
    stage, dock = workspace()
    with stage:
        with st.container(horizontal=True, gap="xxsmall", key="presets"):
            for name, window in candidates.items():
                label = name.replace("Silhouette", f"Silhouette K={k}")
                st.button(label, on_click=set_window, args=(scope, window),
                          type="primary" if ws == window else "secondary")
        st.html('<div class="flow">Deret waktu <b>→</b> GASF <b>→</b> RGB <b>→</b> K-Means <b>→</b> GLCM</div>')
        image_comparison(root, ws, k, mode, demo=True)
        with st.expander("Dari deret waktu ke matriks GASF"):
            series_chart(window_values(root, ws), row)
            gasf_panels(matched_array(root, "outputs/gasf/gasf_matrices.npz", "gasf", ws))
    with dock:
        st.subheader(f"{ws} · rerata DO {format_value(row.do_mean, 3)} mg/L")
        window_detail(row, config["window_size"])
        matches = examples.loc[examples.window_id.eq(ws)]
        if not matches.empty:
            example = matches.iloc[0]
            st.caption(f"{example.category} · terdekat persentil {example.reference_quantile * 100:.0f} dataset aktif.")
        else:
            st.caption(" · ".join(name for name, window in candidates.items() if ws == window) or "Window pilihan pengguna")
        record = metrics.loc[metrics.window_id.eq(ws) & metrics.k.eq(k)].iloc[0]
        show_segment_metrics(record, row)
        features = table(root, "outputs/features/glcm_mean_features.csv")
        detail = features.loc[features.window_id.eq(ws) & features.source.eq("segmented_labels_k3")]
        title("Tekstur Peta Label", f"K={k} · rerata")
        if not detail.empty:
            readings([(FEATURES[f], format_value(detail.iloc[0][f])) for f in
                      ("contrast", "energy_uts", "homogeneity_uts", "correlation_corrected")])
        st.caption("Kategori DO relatif terhadap distribusi window. Label menunjukkan kelompok piksel dalam citra. "
                   "Gunakan pencarian ID untuk memilih window sendiri.")
