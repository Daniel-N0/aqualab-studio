"""Pembacaan, eksplorasi, quality control, dan pembentukan window."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


CHANNELS = ["do_mean", "temp_mean", "ph_mean"]
LABELS = ["DO", "Temperatur", "pH"]
REQUIRED_COLUMNS = [
    "timestamp", "node_id", *CHANNELS, "reading_count", "valid_window",
    "do_min", "do_max", "temp_min", "temp_max", "ph_min", "ph_max",
]


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def load_dataset(path):
    source = pd.read_csv(path, dtype={"timestamp": "string", "node_id": "string"})
    missing_columns = sorted(set(REQUIRED_COLUMNS).difference(source.columns))
    if missing_columns:
        raise ValueError(f"Kolom wajib tidak ditemukan: {', '.join(missing_columns)}")
    parsed = source.copy()
    parsed["_source_row"] = np.arange(2, len(source) + 2)
    parsed["_time"] = pd.to_datetime(source.timestamp, format="ISO8601", errors="coerce")
    if not pd.api.types.is_datetime64_dtype(parsed["_time"].dtype) or isinstance(
        parsed["_time"].dtype, pd.DatetimeTZDtype
    ):
        raise ValueError("Dataset proyek harus berisi timestamp tanpa zona waktu.")
    for column in source.columns.difference(["timestamp", "node_id"]):
        parsed[column] = pd.to_numeric(source[column], errors="coerce")
    return source, parsed


def sort_records(frame):
    return frame.sort_values(["node_id", "_time", "_source_row"], kind="stable").reset_index(drop=True)


def segment_records(frame, interval_minutes):
    result = sort_records(frame)
    elapsed = result.groupby("node_id", sort=False)["_time"].diff()
    boundary = elapsed.ne(pd.Timedelta(minutes=interval_minutes))
    result["segment_id"] = boundary.cumsum().map(lambda i: f"S{i:03d}")
    return result


def summarize_segments(frame):
    segments = frame.groupby(["segment_id", "node_id"], sort=False)
    return segments.agg(
        start_timestamp=("timestamp", "first"),
        end_timestamp=("timestamp", "last"),
        record_count=("timestamp", "size"),
    ).reset_index()


def flag_anomalies(frame):
    flags = pd.DataFrame(index=frame.index)
    flags["do_min_zero"] = frame.do_min.eq(0)
    for channel in ["do", "temp", "ph"]:
        low, center, high = (frame[f"{channel}_{name}"] for name in ("min", "mean", "max"))
        flags[f"{channel}_mean_outside_range"] = center.lt(low) | center.gt(high)
        flags[f"{channel}_mean_above_max_by_001"] = np.isclose(center - high, 0.01, rtol=0, atol=1e-8)
    flags["anomaly_flag"] = flags.any(axis=1)
    return flags


def save_figure(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_eda(source, parsed, folder, interval_minutes):
    folder.mkdir(parents=True, exist_ok=True)
    numerical = parsed[source.columns.difference(["timestamp", "node_id"])]
    finite = numerical.replace([np.inf, -np.inf], np.nan)
    descriptive = finite.describe().T
    descriptive.to_csv(folder / "descriptive_statistics.csv")
    structure = pd.DataFrame({
        "source_dtype": source.dtypes.astype(str), "parsed_dtype": parsed[source.columns].dtypes.astype(str),
        "missing": source.isna().sum(), "parsed_missing": parsed[source.columns].isna().sum(),
        "infinity": np.isinf(numerical).sum().reindex(source.columns, fill_value=0),
    })
    structure.rename_axis("column").to_csv(folder / "data_structure.csv")

    ordered = sort_records(parsed.dropna(subset=["node_id", "_time"]))
    duplicates = ordered.duplicated(["node_id", "_time"], keep=False)
    unique = ordered.drop_duplicates(["node_id", "_time"])
    segments = segment_records(unique, interval_minutes)
    segment_summary = summarize_segments(segments)
    intervals = unique.groupby("node_id", sort=False)["_time"].diff().dt.total_seconds() / 60
    intervals.value_counts().sort_index().rename_axis("interval_minutes").to_csv(
        folder / "timestamp_intervals.csv", header=["count"]
    )
    breaks = unique.loc[intervals.gt(interval_minutes), ["node_id", "timestamp"]].copy()
    breaks.insert(1, "previous_timestamp", unique.groupby("node_id", sort=False).timestamp.shift())
    breaks["gap_minutes"] = intervals
    breaks.to_csv(folder / "time_gaps.csv", index=False)
    segment_summary.to_csv(folder / "observed_segments.csv", index=False)
    for column in ["valid_window", "reading_count"]:
        parsed[column].value_counts(dropna=False).sort_index().rename_axis(column).to_csv(
            folder / f"{column}_distribution.csv", header=["count"]
        )
    flags = flag_anomalies(parsed)
    flags.sum().rename_axis("check").to_csv(folder / "consistency_checks.csv", header=["count"])
    extremes = []
    for name in finite:
        scores = finite[name]
        q1, q3 = scores.quantile([0.25, 0.75])
        iqr = q3 - q1
        flagged = scores[(scores < q1 - 1.5 * iqr) | (scores > q3 + 1.5 * iqr)]
        for index, value in flagged.items():
            extremes.append({"source_row": parsed.at[index, "_source_row"], "feature": name,
                             "value": value, "lower": q1 - 1.5 * iqr, "upper": q3 + 1.5 * iqr})
    pd.DataFrame(extremes, columns=["source_row", "feature", "value", "lower", "upper"]).to_csv(
        folder / "iqr_extremes_for_review.csv", index=False
    )

    observed = ordered.merge(segments[["node_id", "_time", "segment_id"]], on=["node_id", "_time"])
    for column, label in zip(CHANNELS, LABELS, strict=True):
        fig, ax = plt.subplots(figsize=(10, 3.3))
        for _, group in observed.groupby("segment_id", sort=False):
            ax.plot(group._time, group[column], linewidth=0.9, marker=".", markersize=2, color="#146D74")
        ax.set(title=f"Deret waktu {label} per segmen", xlabel="Tanggal pengamatan", ylabel=label)
        fig.autofmt_xdate()
        save_figure(fig, folder / f"timeseries_{column}.png")
    for plot_kind in ("histogram", "boxplot"):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
        for ax, column, label in zip(axes, CHANNELS, LABELS, strict=True):
            if plot_kind == "histogram":
                sns.histplot(finite[column], bins=25, ax=ax, color="#146D74")
            else:
                sns.boxplot(y=finite[column], ax=ax, color="#6CA6A0")
            ax.set_title(label)
        save_figure(fig, folder / f"{plot_kind}.png")
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(finite[CHANNELS + ["reading_count"]].corr(), vmin=-1, vmax=1, center=0,
                annot=True, cmap="vlag", ax=ax)
    ax.set_title("Korelasi Pearson pada data sebelum QC")
    save_figure(fig, folder / "correlation_heatmap.png")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, (_, group) in enumerate(segments.groupby("segment_id", sort=False)):
        ax.plot([group._time.min(), group._time.max()], [i, i], "o-", color="#146D74")
    ax.set(yticks=range(len(segment_summary)), yticklabels=segment_summary.segment_id,
           xlabel="Tanggal pengamatan", ylabel="Segmen", title="Cakupan setiap segmen pengamatan")
    fig.autofmt_xdate()
    save_figure(fig, folder / "time_segments.png")
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.bar(range(1, len(breaks) + 1), breaks["gap_minutes"] / 60, color="#B36A35")
    if len(breaks):
        ax.set_yscale("log")
    ax.set(xlabel="Urutan jeda", ylabel="Durasi (jam, skala log)", title="Jeda antarpengamatan")
    save_figure(fig, folder / "time_gaps.png")

    actual = {
        "records": len(source), "columns": len(source.columns),
        "unique_timestamps": int(parsed._time.nunique()), "nodes": int(source.node_id.nunique()),
        "duplicate_keys": int(ordered.loc[duplicates, ["node_id", "_time"]].drop_duplicates().shape[0]),
        "duplicate_candidate_records": int(duplicates.sum()), "segments": len(segment_summary),
        "missing_values": int(source.isna().sum().sum()),
        "nonfinite_numeric_values": int(np.isinf(numerical).sum().sum()),
        "invalid_timestamps": int(parsed._time.isna().sum()), "iqr_review_flags": len(extremes),
        "time_gaps": len(breaks),
    }
    audit = {"records": 897, "columns": 26, "unique_timestamps": 895, "nodes": 1,
             "duplicate_keys": 2, "segments": 8, "missing_values": 0}
    comparison = pd.DataFrame({"initial_audit": audit, "observed": {key: actual[key] for key in audit}})
    comparison["match"] = comparison.initial_audit.eq(comparison.observed)
    comparison.rename_axis("metric").to_csv(folder / "audit_comparison.csv")
    write_json(folder / "eda_summary.json", actual)
    return actual


def clean_records(parsed, interval_minutes):
    working = parsed.copy()
    eligible = working["_time"].notna() & working.node_id.fillna("").str.strip().ne("")
    eligible &= np.isfinite(working[CHANNELS]).all(axis=1)
    flags = flag_anomalies(working)
    working = working.join(flags)
    working["eligible"] = eligible
    candidates = working.loc[eligible].copy()
    candidates["reading_priority"] = candidates.reading_count.where(
        np.isfinite(candidates.reading_count), -np.inf
    )
    candidates = candidates.sort_values(
        ["node_id", "_time", "reading_priority", "_source_row"],
        ascending=[True, True, False, True], kind="stable",
    )
    keys = ["node_id", "_time"]
    candidate_dupes = candidates.duplicated(keys, keep=False)
    selected = ~candidates.duplicated(keys, keep="first")
    duplicates = candidates.loc[candidate_dupes].assign(selected=selected[candidate_dupes])
    duplicates["decision_rule"] = "highest finite reading_count, then earliest CSV row"
    cleaned = segment_records(candidates.loc[selected].drop(columns="reading_priority"), interval_minutes)
    selected_rows = set(cleaned["_source_row"])
    anomalies = working.loc[working.anomaly_flag].copy()
    anomalies["retained"] = anomalies["_source_row"].isin(selected_rows)
    rejected = working.loc[~eligible].copy()
    rejected["decision_rule"] = "missing node/timestamp or nonfinite main parameter"
    report = {
        "records_before": len(parsed), "records_after": len(cleaned),
        "ineligible_records": len(rejected), "duplicate_records_removed": int((~selected).sum()),
        "duplicate_candidate_records": len(duplicates), "flagged_records": len(anomalies),
        "flagged_records_retained": int(anomalies.retained.sum()), "segments": cleaned.segment_id.nunique(),
    }
    return cleaned, duplicates, anomalies, rejected, report


def save_qc(cleaned, duplicates, anomalies, rejected, report, folder, logs):
    folder.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    for name, frame in {"cleaned_data": cleaned, "duplicate_records": duplicates,
                        "anomaly_records": anomalies}.items():
        frame.drop(columns=["_time", "reading_priority"], errors="ignore").to_csv(
            folder / f"{name}.csv", index=False
        )
    duplicate_path = folder / "duplicate_records.csv"
    (logs / duplicate_path.name).write_bytes(duplicate_path.read_bytes())
    rejected.drop(columns="_time").to_csv(logs / "rejected_records.csv", index=False)
    summarize_segments(cleaned).to_csv(folder / "continuous_segments.csv", index=False)
    pd.Series(report, name="count").rename_axis("metric").to_csv(folder / "quality_control_report.csv")


def build_windows(cleaned, size, stride, interval_minutes):
    if size < 2 or stride < 1 or interval_minutes < 1:
        raise ValueError("Ukuran window, langkah geser, atau interval tidak valid.")
    metadata, values = [], []
    step = pd.Timedelta(minutes=interval_minutes)
    grouped = cleaned.groupby(["node_id", "segment_id"], sort=False)
    for (node, segment), group in grouped:
        if not group["_time"].diff().iloc[1:].eq(step).all():
            raise ValueError(f"Segmen {segment} mengandung timestamp yang tidak berurutan.")
        data = group[CHANNELS].to_numpy(dtype=float)
        times = group.timestamp.to_numpy()
        source_rows = group["_source_row"].to_numpy()
        for start in range(0, len(group) - size + 1, stride):
            stop = start + size
            sample = data[start:stop]
            do = sample[:, 0]
            values.append(sample)
            metadata.append({
                "window_id": f"W{len(values):04d}", "segment_id": segment, "node_id": node,
                "start_timestamp": times[start], "end_timestamp": times[stop - 1],
                "do_mean": do.mean(), "do_min": do.min(), "do_max": do.max(), "do_std": do.std(ddof=0),
                "temp_mean": sample[:, 1].mean(), "ph_mean": sample[:, 2].mean(),
                "first_source_row": source_rows[start], "last_source_row": source_rows[stop - 1],
                "timestamp_span_minutes": (size - 1) * interval_minutes,
                "aggregate_coverage_minutes": size * interval_minutes,
            })
    array = np.stack(values) if values else np.empty((0, size, len(CHANNELS)), dtype=float)
    fields = ["window_id", "segment_id", "node_id", "start_timestamp", "end_timestamp",
              "do_mean", "do_min", "do_max", "do_std", "temp_mean", "ph_mean", "first_source_row",
              "last_source_row", "timestamp_span_minutes", "aggregate_coverage_minutes"]
    return pd.DataFrame(metadata, columns=fields), array


def save_windows(metadata, values, folder):
    metadata.to_csv(folder / "window_metadata.csv", index=False)
    np.savez_compressed(
        folder / "windows.npz", values=values, channels=np.array(CHANNELS),
        window_ids=metadata.window_id.to_numpy(dtype=str),
    )


def compare_anomaly_sensitivity(cleaned, full_metadata, config):
    interval, size, stride = (config[key] for key in ("interval_minutes", "window_size", "stride"))
    filtered = segment_records(cleaned.loc[~cleaned.anomaly_flag], interval)
    alternate, _ = build_windows(filtered, size, stride, interval)
    return pd.DataFrame([
        {"variant": name, "clean_records": len(data), "segments": data.segment_id.nunique(),
         "valid_windows": len(meta), "mean_window_do": meta.do_mean.mean(),
         "median_window_do": meta.do_mean.median()}
        for name, data, meta in (
            ("main_keep_flags", cleaned, full_metadata), ("exclude_flagged_rows", filtered, alternate)
        )
    ])
