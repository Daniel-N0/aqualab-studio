"""Komponen bersama dan halaman dari data hingga citra RGB."""
import base64
from html import escape


import altair as alt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from src.data_processing import CHANNELS, LABELS, summarize_segments
from src.demo_workspace import SUMMARY, read_json
from src.gui_science import (
    CLUSTERS, CONTRAST, ORIGINAL, TIMELINES, UNITS, chart_style, contrast_preview,
    display_limits, heatmap, label_colors, nearest_png, preview_bounds,
    timeline_chart, timeline_frame, window_chart, window_label,
)

FEATURES = {
    "contrast": "Contrast", "dissimilarity": "Dissimilarity",
    "homogeneity_uts": "Homogeneity UTS", "homogeneity_skimage": "Homogeneity scikit-image",
    "energy_uts": "Energy UTS", "asm": "ASM", "energy_skimage": "Energy scikit-image",
    "correlation_corrected": "Correlation terkoreksi", "correlation_skimage": "Correlation bawaan",
}
TARGETS = {"do_mean": "Rerata DO", "do_min": "Minimum DO", "do_max": "Maksimum DO", "do_std": "Simpangan baku DO"}
SAMPLES = {"overlapping": "Bertumpang tindih", "without_anomalies": "Tanpa anomali",
           "nonoverlapping": "Tanpa tumpang tindih"}
METRICS = {"silhouette": "Silhouette", "davies_bouldin": "Davies–Bouldin", "inertia": "Inertia"}


def format_value(value, decimals=4):
    if pd.isna(value) or not np.isfinite(value):
        return "N/A"
    return f"{float(value):,.{decimals}f}".translate(str.maketrans(",.", ".,"))


@st.cache_data(show_spinner=False, max_entries=64)
def table_file(path):
    return pd.read_csv(path)


@st.cache_data(show_spinner=False, max_entries=12)
def array_file(path):
    with np.load(path) as archive:
        return dict(archive)


def table(root, path):
    return table_file(root / path)


def metadata(root):
    return table(root, "data/processed/window_metadata.csv")


def image_file(root, area, window_id):
    return root / "outputs" / area / f"{window_id}.png"


@st.cache_data(show_spinner=False, max_entries=96)
def png_array(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def toolbar():
    return st.container(horizontal=True, key="toolbar", vertical_alignment="center", gap="small")


def workspace():
    left, right = st.columns([3, 1], gap=None)
    return left.container(key="stage", gap="small"), right.container(key="inspector", gap="small")


def title(text, meta=""):
    st.html(f'<div class="heading"><strong>{escape(str(text))}</strong><small>{escape(str(meta))}</small></div>')


def readings(items):
    st.html('<dl class="readings">' + "".join(
        f'<div><dt>{escape(str(key))}</dt><dd>{escape(str(value))}</dd></div>' for key, value in items
    ) + '</dl>')


def picture(image, caption, meta="", cls=""):
    data = base64.b64encode(nearest_png(image, 16)).decode()
    return (f'<figure class="plate {cls}"><figcaption>{escape(caption)}<span>{escape(meta)}</span></figcaption>'
            f'<img alt="{escape(caption)}" src="data:image/png;base64,{data}"></figure>')


def display_png(image, caption, meta="", cls=""):
    st.html(picture(image, caption, meta, cls))


def label_legend(k):
    chips = "".join(f'<span><i style="--swatch:{color}"></i>Label {i}</span>'
                    for i, color in enumerate(CLUSTERS[:k]))
    st.html(f'<div class="aq-legend" aria-label="Legenda peta label">{chips}</div>')


def preview_mode(name, scope):
    return st.radio("Mode tampilan citra", (ORIGINAL, CONTRAST), horizontal=True, index=int(name == "demo"), label_visibility="collapsed", width="content", key=f"image:{name}:{scope}", persist_state="session")


def show_preview_detail(mode, bounds):
    if mode == CONTRAST:
        low, high = bounds
        text = (f"P1–P99 RGB asli {format_value(low, 1)}–{format_value(high, 1)}. "
                "Rentang yang sama diterapkan pada semua kanal dan pembanding.")
        if high <= low:
            text = "P1 dan P99 berimpit. Intensitas asli digunakan."
        st.caption(f"Preview kontras — hanya untuk visualisasi. {text}")


def matched_array(root, path, array_name, window):
    data = array_file(root / path)
    index = int(np.flatnonzero(data["window_ids"] == window)[0])
    return data[array_name][index]


def set_window(scope, window):
    st.session_state[f"window:{scope}"] = window


def _select_window(scope, widget):
    set_window(scope, st.session_state[widget])


def choose_window(root, scope, section):
    rows = metadata(root)
    choices = rows.window_id.tolist()
    scope_key, widget = f"window:{scope}", f"window-picker:{section}:{scope}"
    active = st.session_state.get(scope_key)
    if active not in choices:
        active = choices[len(choices) // 2]
        set_window(scope, active)
    if st.session_state.get(widget) != active:
        st.session_state[widget] = active
    index = choices.index(active)
    row = rows.iloc[index]
    st.selectbox("ID window", choices, key=widget, format_func={
        entry.window_id: window_label(entry) for _, entry in rows.iterrows()
    }.get, on_change=_select_window, args=(scope, widget), label_visibility="collapsed", width=315)
    st.button("Sebelumnya", key=f"prev:{section}:{scope}", icon=":material/chevron_left:",
              on_click=set_window, args=(scope, choices[max(0, index - 1)]), disabled=index == 0, help="Window sebelumnya")
    st.button("Berikutnya", key=f"next:{section}:{scope}", icon=":material/chevron_right:",
              on_click=set_window, args=(scope, choices[min(len(choices) - 1, index + 1)]),
              disabled=index + 1 == len(choices), help="Window berikutnya")
    return row


def window_detail(row, count):
    st.caption(f"{row.node_id} · Segmen {row.segment_id} · {count} titik · "
               f"{row.start_timestamp.replace('T', ' ')} s.d. {row.end_timestamp.replace('T', ' ')} · "
               f"Rerata DO {format_value(row.do_mean, 3)} mg/L")


def metric_cards(values):
    for col, (label, value) in zip(st.columns(len(values), gap='xxsmall'), values, strict=True):
        col.metric(label, value)


def section(title, detail):
    st.title(title)
    st.caption(detail)


def render(chart, description):
    if chart is None:
        st.caption(f"{description} belum tersedia.")
    else:
        st.altair_chart(chart, theme=None, width="stretch", alt=description)


def timeline_choice(frame, key):
    mode = st.radio("Tampilan deret", TIMELINES, horizontal=True, key=key,
                    persist_state="session", label_visibility="collapsed", width="content")
    if mode == "Per segmen":
        counts = frame.groupby("segment_id").size().sort_values(ascending=False, kind="stable")
        segment = st.selectbox("Segmen", counts.index, format_func=lambda v: f"{v} · {counts[v]} titik",
                               label_visibility="collapsed", width=165, key=key + "-id", persist_state="session")
        frame = frame.loc[frame.segment_id.eq(segment)]
    return frame, mode


def open_sample(scope, sample):
    set_window(scope, sample)
    st.session_state["navigation"] = "Segmentasi K-Means"


def dashboard(result, scope, open_demo, config):
    root = result.root
    summary = read_json(root / SUMMARY)
    qc = summary["quality_control"]
    comparison = table(root, "outputs/evaluation/kmeans_summary.csv")
    actual = comparison.loc[comparison.subset.astype(str).eq("all")]
    windows = metadata(root)
    sample = windows.assign(distance=(windows.do_mean - windows.do_mean.median()).abs()).sort_values(
        ["distance", "window_id"]).window_id.iloc[0]
    k = config["primary_k"]
    original = png_array(image_file(root, "rgb", sample))
    render_path = image_file(root, f"segmentation/k{k}", sample)
    samples = [("RGB GASF", original)]
    if render_path.is_file():
        samples.extend([(f"Centroid K={k}", png_array(render_path)),
                        ("Peta label", label_colors(label_and_k(root, sample, k)))])
    stage, dock = workspace()
    with stage:
        with st.container(border=True, gap="small"):
            title("Sinyal Oksigen Terlarut (DO) & Segmentasi Waktu", "mg/L")
            with st.container(horizontal=True, vertical_alignment="center"):
                frame, mode = timeline_choice(cleaned_timeline(root), f"home:{scope}")
                if mode == TIMELINES[0]:
                    st.caption("Garis putus-putus menandai pergantian segmen.")
            render(timeline_chart(frame, "do_mean", mode, height=260), "DO berdasarkan urutan pengamatan")
        with st.container(border=True, gap="small"):
            title("Sampel Pengolahan Citra", f"{sample} · terdekat dengan median DO")
            with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
                st.html('<div class="strip">' + '<b>→</b>'.join(picture(data, name) for name, data in samples)
                        + '</div>', width="content")
                st.button("Buka segmentasi", icon=":material/arrow_forward:", on_click=open_sample, args=(scope, sample))
    with dock:
        title("Integritas Dataset")
        metric_cards([("Data awal", qc["records_before"]), ("Data bersih", qc["records_after"])])
        metric_cards([("Window valid", len(windows)), ("Segmen kontinu", qc["segments"])])
        readings([("Interval", f"{config['interval_minutes']} menit"), ("Observasi / window", config["window_size"])])
        title("Ringkasan Evaluasi", f"n = {len(windows)}")
        st.caption("Rerata seluruh window · metrik yang terdefinisi")
        rows = ""
        for item in actual.itertuples():
            rows += (f'<tr><td>K={item.k}</td><td class="win{item.silhouette_mean == actual.silhouette_mean.max()}">'
                     f'{format_value(item.silhouette_mean)}</td><td class="win{item.davies_bouldin_mean == actual.davies_bouldin_mean.min()}">'
                     f'{format_value(item.davies_bouldin_mean)}</td></tr>')
        st.html('<table class="results"><tr><th>K</th><th>Silhouette ↑</th><th>DBI ↓</th></tr>' + rows + '</table>')
        st.caption(f"K={k} digunakan untuk analisis tekstur utama. DBI adalah indeks Davies–Bouldin.")
        st.button("Mulai Demonstrasi", type="primary", icon=":material/play_arrow:", on_click=open_demo, width="stretch")


def dataset_details(data, dataset, result, config):
    raw, parsed, cleaned, duplicate, anomalies, rejected, qc, windows = data
    stage, dock = workspace()
    with dock:
        title("Inspektor Dataset", "Skema valid")
        metric_cards([("Data awal", len(raw)), ("Data bersih", len(cleaned))])
        readings([("Duplikasi disisihkan", qc["duplicate_records_removed"]),
                  ("Anomali dipertahankan", int(anomalies.retained.sum())),
                  ("Ditolak", len(rejected)), ("Segmen kontinu", qc["segments"]),
                  ("Window valid", windows), ("Interval", f"{config['interval_minutes']} menit"),
                  ("Observasi / window", config["window_size"]),
                  ("Rentang", f"{(config['window_size'] - 1) * config['interval_minutes']} menit")])
        title("Sumber Data")
        st.text(dataset.name)
        st.caption("Hasil tersedia untuk CSV ini." if result else "Belum ada hasil.")
        with st.expander("Detail reproduksibilitas"):
            st.code(f"SHA-256 {dataset.digest}", language=None, wrap_lines=True)
            if result:
                st.write(result.origin)
            st.json(config)
    with stage:
        title("Inspeksi Data", f"{len(raw)} baris · {len(raw.columns)} kolom asli")
        preview, stats, review, continuity = st.tabs(["Pratinjau", "Statistik", "Anomali dan duplikasi", "Kontinuitas"])
        with preview:
            all_columns = st.checkbox("Tampilkan semua kolom")
            fields = {"timestamp": "Timestamp", "do_mean": "DO (mg/L)", "temp_mean": "Temperatur (°C)", "ph_mean": "pH"}
            frame = raw if all_columns else cleaned[list(fields)].rename(columns=fields)
            st.dataframe(frame, height=458, hide_index=True)
            st.caption("Semua baris dari CSV masukan." if all_columns else "Semua rekaman setelah pemeriksaan kualitas.")
        with stats:
            st.dataframe(parsed[CHANNELS].describe().T.rename(index=dict(zip(CHANNELS, LABELS, strict=True))))
            st.dataframe(raw.isna().sum().rename("Jumlah kosong").to_frame())
        with review:
            st.markdown("Untuk timestamp duplikat pada node yang sama, dipilih reading_count tertinggi. "
                        "Jika seri, baris yang muncul lebih dahulu di CSV dipilih.")
            fields = ["timestamp", "node_id", "do_min", "temp_mean", "temp_max", "retained"]
            st.dataframe(anomalies[fields], hide_index=True)
            st.dataframe(duplicate[["timestamp", "node_id", "reading_count", "selected"]], hide_index=True)
            st.caption(f"{len(rejected)} rekaman gagal pemeriksaan dasar. "
                       "Tanda anomali yang lolos pemeriksaan nilai utama tetap digunakan.")
            if not rejected.empty:
                with st.expander("Rekaman gagal pemeriksaan"):
                    st.dataframe(rejected, hide_index=True)
        with continuity:
            segments = summarize_segments(cleaned)
            gap = pd.to_datetime(segments.start_timestamp) - pd.to_datetime(segments.groupby("node_id").end_timestamp.shift())
            segments["Selisih dari segmen sebelumnya (menit)"] = gap.dt.total_seconds() / 60
            st.dataframe(segments, hide_index=True)
            st.caption("Urutan waktu pada setiap node membentuk segmen baru ketika selisih berbeda dari interval pengamatan.")


def cleaned_timeline(root):
    return timeline_frame(table(root, "data/processed/cleaned_data.csv"))


def window_values(root, window, *, normalized=False):
    path = "outputs/gasf/gasf_matrices.npz" if normalized else "data/processed/windows.npz"
    name = "normalized_values" if normalized else "values"
    return matched_array(root, path, name, window)


def series_chart(values, row, reference=None, *, normalized=False):
    for i, col in enumerate(st.columns(3)):
        with col:
            st.markdown(f"**{LABELS[i]}**")
            actual = values[:, i]
            bounds = [-1.06, 1.06] if normalized else display_limits(actual if reference is None else reference[:, i])
            render(window_chart(actual, row, i, bounds, normalized=normalized), f"{LABELS[i]} per timestep")
            low, high = actual.min(), actual.max()
            st.caption(f"Min {format_value(low, 4)} · maks {format_value(high, 4)} · "
                       f"Δ {format_value(high - low, 4)}" + ("" if normalized else f" {UNITS[CHANNELS[i]]}"))


def time_series(root, scope):
    cleaned = cleaned_timeline(root)
    with toolbar():
        row = choose_window(root, scope, "time")
        scale = st.radio("Skala sumbu Y", ("Global", "Lokal"), horizontal=True, width="content",
                         key=f"yscale:{scope}", persist_state="session", label_visibility="collapsed")
        mode = st.radio("Tampilan deret", ("Window", *TIMELINES), horizontal=True, width="content",
                        key=f"timeline:{scope}", persist_state="session", label_visibility="collapsed")
    values = window_values(root, row.window_id)
    frame = cleaned.loc[cleaned.segment_id.eq(row.segment_id)] if mode == "Per segmen" else cleaned
    stage, dock = workspace()
    with stage:
        for i, channel in enumerate(CHANNELS):
            visible = values[:, i] if mode == "Window" else frame[channel]
            limits = display_limits(cleaned[channel] if scale == "Global" else visible)
            with st.container(border=True, gap="xxsmall"):
                title(LABELS[i], f"{mode} · {UNITS[channel]}")
                chart = (window_chart(visible, row, i, limits) if mode == "Window" else
                         timeline_chart(frame, channel, mode, zoom=True, height=145, limits=limits))
                render(chart, LABELS[i])
    with dock:
        title("Statistik Window", row.window_id)
        window_detail(row, len(values))
        st.metric("Rerata DO", f"{format_value(row.do_mean, 3)} mg/L")
        for i, name in enumerate(LABELS):
            series = values[:, i]
            title(name, UNITS[CHANNELS[i]])
            readings([("Min / maks", f"{format_value(series.min())} / {format_value(series.max())}"),
                      ("Rerata / Δ", f"{format_value(series.mean())} / {format_value(np.ptp(series))}")])
        st.caption(f"SD DO {format_value(row.do_std)} mg/L. Skala lokal mengikuti deret yang terlihat. "
                   "Mode per segmen mengikuti ID segmen window. Gulir untuk zoom pada deret panjang.")


def gasf_panels(matrices, local=False):
    for i, col in enumerate(st.columns(3)):
        with col:
            matrix = matrices[:, :, i]
            minimum, maximum = float(matrix.min()), float(matrix.max())
            domain = [minimum, maximum] if local and minimum < maximum else [-1, 1]
            st.markdown(f"**{LABELS[i]}**")
            render(heatmap(matrix, domain), f"Matriks GASF {LABELS[i]}")
            st.caption(f"Min {format_value(minimum)} · maks {format_value(maximum)}  \n"
                       f"Rerata {format_value(matrix.mean())} · SD {format_value(matrix.std())}"
                       + (" · kanal konstan, skala absolut" if local and minimum == maximum else ""))


def gasf_view(root, scope):
    with toolbar():
        row = choose_window(root, scope, "gasf")
        scale = st.radio("Skala warna GASF", ("Absolut [−1, 1]", "Lokal per parameter"), horizontal=True,
                         key=f"gasf-scale:{scope}", persist_state="session", width="content", label_visibility="collapsed")
        channel = st.selectbox("Deret pembanding", LABELS, width=180, label_visibility="collapsed")
    ws = row.window_id
    values = window_values(root, ws)
    normalized = window_values(root, ws, normalized=True)
    matrices = matched_array(root, "outputs/gasf/gasf_matrices.npz", "gasf", ws)
    i = list(LABELS).index(channel)
    stage, dock = workspace()
    with stage:
        a, b = st.columns(2)
        with a.container(border=True):
            title("01   Deret waktu asli", channel)
            render(window_chart(values[:, i], row, i, display_limits(values[:, i])), channel)
        with b.container(border=True):
            title("02   Normalisasi Min–Max", "[−1, 1]")
            render(window_chart(normalized[:, i], row, i, [-1.06, 1.06], normalized=True), channel)
        with st.container(border=True):
            title("03   Matriks GASF", f"{len(values)} × {len(values)} · {scale}")
            gasf_panels(matrices, scale.startswith("Lokal"))
    with dock:
        title("Inspektor GASF", ws)
        window_detail(row, len(values))
        title("Normalisasi global")
        st.write("Batas Min–Max berasal dari seluruh data bersih. Rentang di bawah menunjukkan hasil normalisasi window aktif.")
        for j, name in enumerate(LABELS):
            readings([(name, f"{format_value(normalized[:, j].min())} … {format_value(normalized[:, j].max())}")])
        if scale.startswith("Lokal"):
            st.caption("Batas warna berbeda antarkanal. Gunakan legenda masing-masing matriks.")
        title("Transformasi angular")
        st.latex(r"G_{ij} = \cos(\varphi_i+\varphi_j)")
        st.latex(r"\varphi_i = \arccos(x_i)")
        st.write("Diagonal bernilai $2x_i^2-1$. Membalik tanda seluruh deret menghasilkan GASF yang sama. "
                 "Baca konsentrasi DO dari deret asli.")


def rgb_view(root, scope):
    with toolbar():
        row = choose_window(root, scope, "rgb")
        mode = preview_mode("rgb", scope)
        path = image_file(root, "rgb", row.window_id)
        st.download_button("Unduh PNG asli", path.read_bytes(), file_name=path.name, mime="image/png",
                           icon=":material/download:", on_click="ignore")
    original = png_array(path)
    bounds = preview_bounds(original)
    current = contrast_preview(original, bounds) if mode == CONTRAST else original
    stage, dock = workspace()
    with stage:
        title("Komposisi Kanal RGB", f"{row.window_id} · {mode}")
        main, channels = st.columns([3, 1])
        with main:
            display_png(current, "RGB gabungan", f"{len(original)} × {len(original)} px", "rgb")
        with channels:
            for i, name in enumerate(LABELS):
                display_png(current[:, :, i], f"{'RGB'[i]} · {name}", "", "channel")
        show_preview_detail(mode, bounds)
    with dock:
        title("Inspektor Piksel", "uint8 · asli")
        xcol, ycol = st.columns(2)
        x = xcol.number_input("X · kolom", 0, original.shape[1]-1, 0)
        y = ycol.number_input("Y · baris", 0, original.shape[0]-1, 0)
        readings([("RGB asli", str(tuple(map(int, original[y, x]))))])
        st.caption("Koordinat (0, 0) berada di kiri atas. Nilai piksel selalu dibaca dari PNG asli.")
        title("Statistik Intensitas", "min / rerata / maks")
        for i, name in enumerate(LABELS):
            channel = original[:, :, i]
            readings([(f"{'RGB'[i]} · {name}", f"{channel.min()} / {format_value(channel.mean(), 1)} / {channel.max()}")])
        title("Histogram", "Asli")
        h = pd.DataFrame({letter: np.bincount(original[:, :, i].ravel(), minlength=256)
                          for i, letter in enumerate("RGB")}).rename_axis("intensitas").reset_index()
        chart = alt.Chart(h.melt("intensitas", var_name="Kanal", value_name="Piksel")).mark_line().encode(
            x=alt.X("intensitas:Q", title="Intensitas uint8"), y=alt.Y("Piksel:Q", title="Piksel"),
            color=alt.Color("Kanal:N", scale=alt.Scale(domain=list("RGB"), range=["#F78585", "#6BDDB4", "#93CCFF"])),
            tooltip=["Kanal:N", "intensitas:Q", "Piksel:Q"])
        render(chart_style(chart.properties(height=125)), "Histogram intensitas asli")


        with st.expander("Pemetaan RGB"):
            st.latex(r"I = \mathrm{round}(127.5(G+1))")
            window_detail(row, len(original))


def label_and_k(root, window, k):
    data = array_file(root / "outputs/segmentation/label_maps.npz")
    index = np.flatnonzero(data["window_ids"] == window)[0]
    position = np.flatnonzero(data["k_values"] == k)[0]
    return data["labels"][index, position]
