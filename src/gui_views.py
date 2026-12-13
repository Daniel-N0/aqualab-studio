"""Komponen bersama untuk tampilan dari data hingga citra RGB."""
import base64
from html import escape


import altair as alt
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from src.data_processing import CHANNELS, LABELS, summarize_segments
from src.gui_science import (
    CLUSTERS, CONTRAST, ORIGINAL, PALETTE, UNITS, chart_style, contrast_preview,
    display_limits, heatmap, nearest_png, preview_bounds,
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


def numeric_table(frame, decimals=4, **options):
    """Localize decimal separators while retaining numeric values for sorting and export."""
    columns = frame.select_dtypes(include="floating").columns
    style = frame.style.format({name: lambda v: format_value(v, decimals) for name in columns}, na_rep="N/A")
    st.dataframe(style, hide_index=True, width="stretch", **options)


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
    label = "Mode tampilan citra" if name == "segment" else "Mode tampilan kanal"
    return st.radio(label, (ORIGINAL, CONTRAST), horizontal=True, index=int(name == "segment"),
                    label_visibility="collapsed", width="content", key=f"image:{name}:{scope}", persist_state="session")


def show_preview_detail(mode, bounds):
    if mode == CONTRAST:
        low, high = bounds
        if high <= low:
            st.caption("P1 dan P99 sama. Citra ditampilkan dengan intensitas asli.")
        else:
            st.caption(f"Preview kontras hanya mengubah tampilan. Semua kanal memakai rentang P1–P99 "
                       f"RGB asli ({format_value(low, 1)}–{format_value(high, 1)}).")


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


def metric_cards(values):
    for col, (label, value) in zip(st.columns(len(values), gap='xxsmall'), values, strict=True):
        col.metric(label, value)


def render(chart, description):
    if chart is None:
        st.caption(f"{description} belum tersedia.")
    else:
        st.altair_chart(chart, theme=None, width="stretch", alt=description)


def dataset_metrics(data, extra=()):
    raw, _, cleaned, *_, windows = data
    with st.container(key="summary"):
        metric_cards([("Data awal", len(raw)), ("Data bersih", len(cleaned)), ("Window valid", windows), *extra])


def data_view(data, result, row, config, *, quality=None, controls=None):
    raw, parsed, cleaned, duplicate, anomalies, rejected, qc, windows = data
    if quality is not False:
        metric_cards([("Segmen kontinu", qc["segments"]), ("Duplikat disisihkan", qc["duplicate_records_removed"]),
                      ("Anomali dipertahankan", int(anomalies.retained.sum())), ("Baris ditolak", len(rejected))])
    if not quality:
        frame = timeline_frame(cleaned)
        mode = "Ringkas"
        if result:
            mode = controls.radio("Tampilan deret", ("Window", "Ringkas", "Waktu aktual"),
                                  horizontal=True, label_visibility="collapsed", key="data_timeline", width="content")
        if mode == "Window":
            values = window_values(result.root, row.window_id)
            title("Pengamatan dalam window", f"{row.node_id} · {row.segment_id} · {len(values)} titik")
            metric_cards([("Rerata DO", f"{format_value(row.do_mean, 3)} mg/L"),
                          ("Rerata temperatur", f"{format_value(row.temp_mean, 3)} °C"),
                          ("Rerata pH", format_value(row.ph_mean, 3))])
        elif not frame.empty:
            title("Seluruh data bersih", f"{len(frame)} pengamatan · {qc['segments']} segmen")
            st.caption(f"{frame.timestamp.iloc[0]} hingga {frame.timestamp.iloc[-1]}. "
                       "Garis terputus saat jeda antarrekaman berbeda dari interval pengamatan.")
        if not frame.empty:
            columns = st.columns(len(CHANNELS))
            for i, channel in enumerate(CHANNELS):
                with columns[i].container(border=True, gap="xxsmall"):
                    title(LABELS[i], UNITS[channel])
                    chart = (window_chart(values[:, i], row, i, display_limits(values[:, i])).properties(height=235)
                             if mode == "Window" else timeline_chart(frame, channel, mode, height=235))
                    render(chart, LABELS[i])
    if quality is not False:
        preview, stats, review, continuity = st.tabs(["Pratinjau", "Statistik", "Anomali dan duplikasi", "Kontinuitas"])
        with preview:
            all_columns = st.checkbox("Tampilkan CSV asli sebelum pemeriksaan")
            fields = {"timestamp": "Timestamp", "do_mean": "DO (mg/L)", "temp_mean": "Temperatur (°C)", "ph_mean": "pH"}
            frame = raw if all_columns else cleaned[list(fields)].rename(columns=fields)
            if all_columns:
                st.dataframe(frame, height=425, hide_index=True)
            else:
                numeric_table(frame, decimals=3, height=425)

        with stats:
            title("Statistik sebelum penghapusan duplikat")
            st.dataframe(parsed[CHANNELS].describe().T.rename(index=dict(zip(CHANNELS, LABELS, strict=True))))
            title("Nilai kosong dalam CSV asli")
            st.dataframe(raw.isna().sum().rename("Jumlah kosong").to_frame())
        with review:
            title("Rekaman yang ditandai")
            st.caption("Rekaman dengan anomali tetap digunakan jika nilai utama DO, temperatur, dan pH valid.")
            fields = ["timestamp", "node_id", "do_min", "temp_mean", "temp_max", "retained"]
            st.dataframe(anomalies[fields], hide_index=True)
            title("Timestamp duplikat")
            st.caption("Untuk node dan waktu yang sama, dipilih baris dengan reading_count tertinggi. "
                       "Jika nilainya sama, dipilih baris pertama di CSV.")
            st.dataframe(duplicate[["timestamp", "node_id", "reading_count", "selected"]], hide_index=True)
            if not rejected.empty:
                with st.expander("Rekaman gagal pemeriksaan"):
                    st.dataframe(rejected, hide_index=True)
        with continuity:
            segments = summarize_segments(cleaned)
            gap = pd.to_datetime(segments.start_timestamp) - pd.to_datetime(segments.groupby("node_id").end_timestamp.shift())
            segments["Selisih dari segmen sebelumnya (menit)"] = gap.dt.total_seconds() / 60
            st.dataframe(segments, hide_index=True)
            st.caption(f"Pada setiap node, segmen baru dimulai jika jarak waktu antarrekaman berbeda dari {config['interval_minutes']} menit.")


def window_values(root, window, *, normalized=False):
    path = "outputs/gasf/gasf_matrices.npz" if normalized else "data/processed/windows.npz"
    name = "normalized_values" if normalized else "values"
    return matched_array(root, path, name, window)


def gasf_panels(matrices, local=False):
    for i, col in enumerate(st.columns(3)):
        with col:
            matrix = matrices[:, :, i]
            minimum, maximum = float(matrix.min()), float(matrix.max())
            domain = [minimum, maximum] if local and minimum < maximum else [-1, 1]
            title(f"{'RGB'[i]} · {LABELS[i]}")
            render(heatmap(matrix, domain), f"Matriks GASF {LABELS[i]}")


def transformation_view(root, scope, row, controls, *, pixels=False):
    ws = row.window_id
    path = image_file(root, "rgb", ws)
    original = png_array(path)
    if pixels:
        pixel_view(original, scope, controls)
        return
    with controls:
        channel = st.radio("Deret pembanding", LABELS, horizontal=True, width="content",
                           label_visibility="collapsed", key="channel", persist_state="session")
        scale = st.radio("Skala warna GASF", ("Absolut [−1, 1]", "Lokal per parameter"),
                         key=f"gasf-scale:{scope}", persist_state="session", horizontal=True,
                         label_visibility="collapsed", width="content")
        st.download_button("Unduh PNG asli", path.read_bytes(), file_name=path.name, mime="image/png",
                           icon=":material/download:", on_click="ignore")
    if scale.startswith("Lokal"):
        st.caption("Skala lokal hanya mengubah tampilan matriks. Kanal konstan memakai skala absolut.")
    values = window_values(root, ws)
    normalized = window_values(root, ws, normalized=True)
    matrices = matched_array(root, "outputs/gasf/gasf_matrices.npz", "gasf", ws)
    i = list(LABELS).index(channel)
    with st.container():
        a, b = st.columns(2)
        with a.container(border=True):
            title("Deret waktu asli", channel)
            render(window_chart(values[:, i], row, i, display_limits(values[:, i])), channel)
        with b.container(border=True):
            title("Normalisasi Min–Max", "[−1, 1]")
            render(window_chart(normalized[:, i], row, i, [-1.06, 1.06], normalized=True), channel)
        with st.container(border=True):
            title("Matriks GASF dan citra RGB", f"{ws} · {len(values)} × {len(values)} px")
            maps, rgb = st.columns([3, 1])
            with maps:
                gasf_panels(matrices, scale.startswith("Lokal"))
            with rgb:
                display_png(original, "RGB gabungan", "Intensitas asli", "channel")
            st.caption("Setiap nilai GASF berasal dari dua pengamatan yang telah dinormalisasi. Intensitas merah tidak menunjukkan kadar DO secara langsung.")


def pixel_view(original, scope, controls):
    with controls:
        mode = preview_mode("rgb", scope)
    bounds = preview_bounds(original)
    current = contrast_preview(original, bounds) if mode == CONTRAST else original
    with st.container(border=True, gap="xsmall"):
        title("Intensitas per kanal", "Skala abu-abu")
        for i, col in enumerate(st.columns(3)):
            with col:
                display_png(current[:, :, i], f"{'RGB'[i]} · {LABELS[i]}", "", "channel")
        show_preview_detail(mode, bounds)
    pixel, stats, histogram = st.columns([1, 1, 1.35])
    with pixel.container(border=True, gap="xsmall"):
        title("Nilai piksel asli", "uint8")
        xcol, ycol = st.columns(2)
        x = xcol.number_input("X · kolom", 0, original.shape[1]-1, 0)
        y = ycol.number_input("Y · baris", 0, original.shape[0]-1, 0)
        readings([("RGB asli", str(tuple(map(int, original[y, x]))))])
        st.caption("Titik (0, 0) berada di kiri atas.")
    with stats.container(border=True, gap="xsmall"):
        title("Intensitas asli", "Min / rerata / maks")
        for i, name in enumerate(LABELS):
            channel = original[:, :, i]
            readings([(f"{'RGB'[i]} · {name}", f"{channel.min()} / {format_value(channel.mean(), 1)} / {channel.max()}")])
    with histogram.container(border=True, gap="xsmall"):
        title("Histogram intensitas asli")
        h = pd.DataFrame({letter: np.bincount(original[:, :, i].ravel(), minlength=256)
                          for i, letter in enumerate("RGB")}).rename_axis("intensitas").reset_index()
        chart = alt.Chart(h.melt("intensitas", var_name="Kanal", value_name="Piksel")).mark_line().encode(
            x=alt.X("intensitas:Q", title="Intensitas uint8"), y=alt.Y("Piksel:Q", title="Piksel"),
            color=alt.Color("Kanal:N", scale=alt.Scale(domain=list("RGB"), range=list(PALETTE))),
            tooltip=["Kanal:N", "intensitas:Q", "Piksel:Q"])
        render(chart_style(chart.properties(height=125)), "Histogram intensitas asli")


def label_and_k(root, window, k):
    data = array_file(root / "outputs/segmentation/label_maps.npz")
    index = np.flatnonzero(data["window_ids"] == window)[0]
    position = np.flatnonzero(data["k_values"] == k)[0]
    return data["labels"][index, position]


def signal_trace(series, name, unit, color):
    """Plot actual samples in time order with separate vertical scales."""
    low, high = display_limits(series)
    x = np.linspace(1, 399, len(series))
    y = 54 - (series - low) * 52 / (high - low)
    coords = " ".join(f"{a:.2f},{b:.2f}" for a, b in zip(x, y, strict=True))
    points = "".join(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="2.1"/>'
                     for a, b in zip(x, y, strict=True))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 56" preserveAspectRatio="none">'
           f'<polygon points="1,56 {coords} 399,56" fill="{color}" opacity=".09"/>'
           f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2" '
           f'vector-effect="non-scaling-stroke"/><g fill="{color}">{points}</g></svg>')
    encoded = base64.b64encode(svg.encode()).decode()
    return (f'<div class="trace" style="color:{color}"><div><b>{name}</b>'
            f'<small>{format_value(series.min(), 3)} – {format_value(series.max(), 3)} {unit}</small></div>'
            f'<img alt="Deret {name}" src="data:image/svg+xml;base64,{encoded}"></div>')


def window_story(row, values, interval, rgb, mode):
    times = pd.date_range(row.start_timestamp, row.end_timestamp, periods=len(values)).strftime("%H:%M")
    rows = "".join(
        f"<tr><td>{t}</td>" + "".join(f"<td>{format_value(v, 3)}</td>" for v in sample) + "</tr>"
        for t, sample in zip(times, values, strict=True)
    )
    signals = "".join(signal_trace(values[:, i], name, unit, PALETTE[i])
                      for i, (name, unit) in enumerate(zip(LABELS, ("mg/L", "°C", ""), strict=True)))
    channels = []
    for i, name in enumerate(LABELS):
        tint = np.zeros_like(rgb)
        tint[:, :, i] = rgb[:, :, i]
        channels.append(picture(tint, f"{'RGB'[i]} · {name}"))
    return f"""
    <section><header><em>01</em>Data tabular<small>{len(values)} baris</small></header>
      <div class="samples" tabindex="0" aria-label="Pengamatan dalam window">
        <table><thead><tr><th>Waktu</th><th>DO (mg/L)</th><th>Temperatur (°C)</th><th>pH</th></tr></thead>
        <tbody>{rows}</tbody></table>
      </div><footer>Satu window memuat {len(values)} pengamatan berjarak {interval} menit.</footer>
    </section>
    <section><header><em>02</em>Deret waktu<small>Min – maks</small></header>
      <div class="traces">{signals}</div>
      <footer>{times[0]}–{times[-1]} · Tiap grafik memakai skala vertikal berbeda.</footer>
    </section>
    <section><header><em>03</em>Transformasi GASF<small>{len(values)} × {len(values)} px</small></header>
      <div class="rgb-build"><div class="planes">{''.join(channels)}</div>
        {picture(rgb, "Citra RGB", mode)}</div>
      <footer>GASF mengubah pasangan nilai yang telah dinormalisasi menjadi intensitas piksel.</footer>
    </section>"""
