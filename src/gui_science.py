"""Skala tampilan, representasi citra dan grafik interaktif Aqualab."""
from io import BytesIO

import altair as alt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from src.data_processing import CHANNELS, LABELS


PRIMARY = "#93CCFF"
INK = "#E2E8F0"
LINE = "#2B323B"
PALETTE = ("#FF9092", "#64DEB3", "#93CCFF")
CLUSTERS = ("#38BDF8", "#34D399", "#FBBF24", "#A78BFA")
CLUSTER_RGB = np.array([tuple(bytes.fromhex(color[1:])) for color in CLUSTERS], dtype=np.uint8)
UNITS = dict(zip(CHANNELS, ("mg/L", "°C", "tanpa satuan"), strict=True))
MONTHS = "Jan Feb Mar Apr Mei Jun Jul Agu Sep Okt Nov Des".split()
ORIGINAL = "Intensitas asli"
CONTRAST = "Preview kontras"
TIMELINES = ("Ringkas", "Waktu aktual", "Per segmen")


def window_label(row):
    start, end = (pd.Timestamp(row[key]) for key in ("start_timestamp", "end_timestamp"))

    def date(time):
        return f"{time.day} {MONTHS[time.month - 1]} {time.year}"

    finish = end.strftime("%H.%M")
    if end.date() != start.date():
        finish = f"{date(end)}, {finish}"
    return f"{row.window_id} — {date(start)}, {start:%H.%M}–{finish}"


def display_limits(values):
    low, high = map(float, (np.min(values), np.max(values)))
    pad = (high - low) * .055 or max(abs(low) * .01, .001)
    return [low - pad, high + pad]


def preview_bounds(original):
    """Pilih batas P1–P99 dari semua komponen RGB pada referensi yang sama."""
    return tuple(np.percentile(original, [1, 99]))


def contrast_preview(image, bounds):
    low, high = bounds
    if high <= low:
        return image.copy()
    return np.rint((image.astype(float) - low) * (255 / (high - low))).clip(0, 255).astype(np.uint8)


def label_colors(labels):
    return CLUSTER_RGB[labels]


def gray_preview(values, levels):
    return np.rint(values.astype(float) * (255 / (levels - 1))).clip(0, 255).astype(np.uint8)


def nearest_png(values, factor=12):
    out = BytesIO()
    bitmap = Image.fromarray(np.ascontiguousarray(values, dtype=np.uint8))
    bitmap.resize((bitmap.width * factor, bitmap.height * factor), Image.Resampling.NEAREST).save(out, format="PNG")
    return out.getvalue()


def comparison_png(original, segment, labels, window, k, mode):
    """Simpan salinan presentasi yang berlabel jelas, terpisah dari unduhan PNG ilmiah."""
    side, gap = 288, 18
    canvas = Image.new("RGB", (side * 3 + gap * 4, side + 104), "#181C20")
    draw = ImageDraw.Draw(canvas)
    draw.text((gap, 14), f"Aqualab Studio | {window} | K={k}", fill=INK, font=ImageFont.load_default(size=23))
    note = "Preview kontras | khusus visualisasi" if mode == CONTRAST else ORIGINAL
    draw.text((gap, 45), note, fill=INK, font=ImageFont.load_default(size=15))
    for i, (pixels, label) in enumerate(zip(
        (original, segment, labels), ("RGB GASF", "Rekonstruksi centroid", "Peta label"), strict=True
    )):
        x = gap + i * (side + gap)
        image = Image.fromarray(pixels).resize((side, side), Image.Resampling.NEAREST)
        canvas.paste(image, (x, 69))
        draw.text((x, side + 76), label, fill=INK, font=ImageFont.load_default(size=15))
    out = BytesIO()
    canvas.save(out, format="PNG")
    return out.getvalue()


def timeline_frame(cleaned):
    frame = cleaned.sort_values(["timestamp", "node_id", "segment_id"], kind="stable").reset_index(drop=True)
    return frame.assign(observation=np.arange(1, len(frame) + 1), plotted_time=pd.to_datetime(frame.timestamp))


def chart_style(chart):
    return (chart.configure(background="transparent", font="Instrument Sans").configure_axis(labelFontSize=12, titleFontSize=12, labelFont="Fragment Mono", labelColor="#ADBCCE", titleColor=INK,
                                 gridColor=LINE, domainColor=LINE, tickColor=LINE)
            .configure_view(stroke=None).configure_legend(labelColor=INK, titleColor=INK, labelFontSize=12, titleFontSize=12))


def timeline_chart(frame, channel, mode, *, zoom=False, height=245, limits=None):
    compact = mode == TIMELINES[0]
    x = (alt.X("observation:Q", title="Urutan pengamatan", scale=alt.Scale(nice=False), axis=alt.Axis(format="d", tickCount=8))
         if compact else alt.X("plotted_time:T", title="Waktu aktual", scale=alt.Scale(type="time"),
                               axis=alt.Axis(format="%d/%m %H:%M")))
    y = alt.Y(f"{channel}:Q", title=f"{LABELS[CHANNELS.index(channel)]} · {UNITS[channel]}",
              scale=alt.Scale(zero=False, domain=limits) if limits else alt.Scale(zero=False))
    colors = alt.value(PALETTE[CHANNELS.index(channel)])
    marks = alt.Chart(frame).encode(x=x, y=y, color=colors, detail="segment_id:N",
                                    order=alt.Order("observation:Q"))
    lines = marks.mark_line(clip=True, strokeWidth=1.6)
    points = marks.mark_circle(size=10, opacity=.48, clip=True).encode(tooltip=[
        alt.Tooltip("timestamp:N", title="Timestamp asli"), alt.Tooltip("segment_id:N", title="Segmen"),
        alt.Tooltip("node_id:N", title="Node"),
        alt.Tooltip(f"{channel}:Q", title=UNITS[channel], format=".4f")])
    chart = lines + points
    if compact:
        starts = frame.loc[frame.segment_id.ne(frame.segment_id.shift()), ["observation", "segment_id", "timestamp"]]
        starts = starts.iloc[1:].assign(observation=lambda part: part.observation - .5)
        bounds = alt.Chart(starts).mark_rule(color="#64748B", strokeDash=[3, 4], clip=True).encode(
            x=x, tooltip=[alt.Tooltip("segment_id:N", title="Segmen baru"),
                          alt.Tooltip("timestamp:N", title="Mulai segmen")])
        chart = bounds + chart
    if zoom:
        chart = chart.interactive(bind_y=False)
    return chart_style(chart.properties(height=height))


def window_chart(values, row, index, limits, *, normalized=False):
    channel = CHANNELS[index]
    timestamps = pd.date_range(row.start_timestamp, row.end_timestamp, periods=len(values)).strftime("%Y-%m-%d %H:%M:%S")
    frame = pd.DataFrame({"step": np.arange(1, len(values) + 1), "timestamp": timestamps, "value": values})
    unit = "Nilai Min–Max" if normalized else UNITS[channel]
    line = alt.Chart(frame).mark_line(point=alt.OverlayMarkDef(color=PALETTE[index]), color=PALETTE[index], clip=True).encode(
        x=alt.X("step:Q", title="Urutan pengamatan", axis=alt.Axis(values=[1, 6, 12, 18, len(values)])),
        y=alt.Y("value:Q", title=unit, scale=alt.Scale(domain=limits, nice=False, zero=False)),
        tooltip=[alt.Tooltip("step:Q", title="Urutan pengamatan"), alt.Tooltip("timestamp:N", title="Waktu"),
                 alt.Tooltip("value:Q", title=unit, format=".5f")])
    return chart_style(line.properties(height=145))


def heatmap(values, domain, *, probability=False):
    size = len(values)
    start = 0 if probability else 1
    axes = np.arange(start, start + size)
    ii, jj = np.meshgrid(axes, axes, indexing="ij")
    data = pd.DataFrame({"i": ii.ravel(), "j": jj.ravel(), "value": values.ravel()})
    ticks = list(axes if size <= 4 else axes[::max(1, (size - 1) // 5)])
    title = "Probabilitas" if probability else "GASF"
    scale = alt.Scale(domain=domain, scheme="blues" if probability else "redblue", reverse=not probability)
    base = alt.Chart(data).encode(
        x=alt.X("j:O", title="Level tetangga (j)" if probability else "Indeks waktu j", axis=alt.Axis(values=ticks, labelAngle=0)),
        y=alt.Y("i:O", title="Level referensi (i)" if probability else "Indeks waktu i", axis=alt.Axis(values=ticks)))
    cells = base.mark_rect().encode(color=alt.Color("value:Q", title=title, scale=scale,
                                                   legend=alt.Legend(gradientLength=105, orient="right")),
                                    tooltip=["i:O", "j:O", alt.Tooltip("value:Q", title=title, format=".5f")])
    if probability and size <= 4:
        cells += base.mark_text(fontSize=13).encode(
            text=alt.Text("value:Q", format=".3f"),
            color=alt.condition(alt.datum.value > domain[1] * .58, alt.value("white"), alt.value("#172033")))
    return chart_style(cells.properties(height=225))


def score_chart(frame, field, title, *, lower_is_better=False, limits=None):
    scores = frame.dropna(subset=[field]).assign(K=lambda df: "K=" + df.k.astype(str))
    if scores.empty:
        return None
    best = scores[field].min() if lower_is_better else scores[field].max()
    view = alt.Chart(scores).encode(
        x=alt.X("K:N", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{field}:Q", title=title, scale=alt.Scale(domain=limits, nice=False) if limits else alt.Scale(zero=True)))
    bars = view.mark_bar(size=36, cornerRadiusEnd=3).encode(
        color=alt.condition(alt.datum[field] == best, alt.value(PRIMARY), alt.value("#426992")),
        tooltip=["K:N", alt.Tooltip(f"{field}:Q", title=title, format=".4f")])
    label = view.mark_text(dy=-8, color=INK, fontSize=12).encode(text=alt.Text(f"{field}:Q", format=".3f"))
    return chart_style((bars + label).properties(height=156))


def correlation_chart(data):
    long = data.melt(id_vars=["Fitur", "Pasangan valid"], value_vars=["Pearson r", "Spearman ρ"],
                     var_name="Metrik", value_name="Koefisien")
    long["Label"] = long.Koefisien.map(lambda value: f"{value:.3f}" if np.isfinite(value) else "N/A")
    base = alt.Chart(long).encode(x=alt.X("Metrik:N", title=None, axis=alt.Axis(labelAngle=0)),
                                  y=alt.Y("Fitur:N", title=None, sort=None))
    rect = base.mark_rect(stroke="white").encode(
        color=alt.condition("isValid(datum.Koefisien)",
                            alt.Color("Koefisien:Q", scale=alt.Scale(domain=[-1, 1], scheme="redblue"),
                                      legend=alt.Legend(gradientLength=110)), alt.value("#E2E8F0")),
        tooltip=["Fitur:N", "Metrik:N", "Label:N", alt.Tooltip("Pasangan valid:Q")])
    text = base.mark_text().encode(text="Label:N",
                                  color=alt.condition("abs(datum.Koefisien) > 0.63", alt.value("white"), alt.value("#172033")))
    return chart_style((rect + text).properties(height=230))


def demo_candidates(windows, metrics, examples, k):
    """Gunakan P10/P90 tersimpan, lalu pilih ekstrem dengan tie-break ID."""
    result = dict(zip(examples.category, examples.window_id, strict=True))
    for label, frame, name, ascending in (
        ("Variasi DO tertinggi", windows, "do_std", False),
        ("Silhouette tertinggi", metrics.loc[metrics.k.eq(k)], "silhouette", False),
        ("Silhouette terendah", metrics.loc[metrics.k.eq(k)], "silhouette", True),
    ):
        ordered = frame.dropna(subset=[name]).sort_values([name, "window_id"], ascending=[ascending, True])
        if not ordered.empty:
            result[label] = ordered.window_id.iloc[0]
    return result
