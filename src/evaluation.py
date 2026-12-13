"""Evaluasi deskriptif, audit subset temporal, dan grafik hasil."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns

from src.data_processing import save_figure, write_json
from src.refinement import (
    evaluate_glcm, plot_glcm_associations, plot_glcm_diagnostics, plot_glcm_distributions,
    plot_glcm_formulas, plot_glcm_representations,
)


def select_subsets(metadata, requested):
    if metadata.empty:
        raise ValueError("Tidak ada window untuk evaluasi.")
    chosen = {}
    for size in requested:
        if 0 < size <= len(metadata):
            positions = np.rint(np.linspace(0, len(metadata) - 1, num=size)).astype(int)
            chosen[str(size)] = metadata.iloc[positions].window_id.tolist()
    chosen["all"] = metadata.window_id.tolist()
    return chosen


def select_nonoverlapping(metadata):
    ordered = metadata.assign(_start=pd.to_datetime(metadata.start_timestamp, format="ISO8601"),
                              _end=pd.to_datetime(metadata.end_timestamp, format="ISO8601"))
    selected = []
    for _, group in ordered.groupby(["node_id", "segment_id"], sort=False):
        previous_end = None
        for _, row in group.sort_values("_start", kind="stable").iterrows():
            if previous_end is None or row["_start"] > previous_end:
                selected.append(row["window_id"])
                previous_end = row["_end"]
    return selected


def evaluate_experiment(metadata, metrics, features, sensitivity_ids, config, outputs):
    evaluation = outputs / "evaluation"
    figures = outputs / "figures"
    subsets = select_subsets(metadata, config["subset_sizes"])
    memberships, table, times = [], [], []
    for subset, ids in subsets.items():
        selected = metadata.set_index("window_id").loc[ids].reset_index()
        for rank, row in enumerate(selected.itertuples(index=False), start=1):
            memberships.append({"subset": subset, "rank": rank, "window_id": row.window_id,
                                "segment_id": row.segment_id, "start_timestamp": row.start_timestamp})
        group = metrics[metrics.window_id.isin(ids)]
        shared = group.drop_duplicates("window_id").seconds_shared_distances.sum()
        for k, cluster in group.groupby("k", sort=True):
            result = {"subset": subset, "windows": len(ids), "k": k,
                      "status_ok": int(cluster.status.eq("ok").sum()),
                      "status_partial": int(cluster.status.eq("partial").sum()),
                      "status_skipped": int(cluster.status.eq("skipped").sum())}
            for name in ("silhouette", "davies_bouldin", "inertia"):
                result[f"{name}_n"] = int(cluster[name].count())
                result[f"{name}_mean"] = cluster[name].mean()
                result[f"{name}_median"] = cluster[name].median()
                result[f"{name}_std"] = cluster[name].std()
            table.append(result)
            times.append({"subset": subset, "windows": len(ids), "k": str(k),
                          "segmentation_and_metrics_seconds": cluster.seconds_compute.sum(),
                          "shared_distance_seconds": shared,
                          "total_compute_seconds": cluster.seconds_compute.sum() + shared})
        times.append({"subset": subset, "windows": len(ids), "k": "all_k",
                      "segmentation_and_metrics_seconds": group.seconds_compute.sum(),
                      "shared_distance_seconds": shared,
                      "total_compute_seconds": group.seconds_compute.sum() + shared})
    summary = pd.DataFrame(table)
    timings = pd.DataFrame(times)
    summary.to_csv(evaluation / "kmeans_summary.csv", index=False)
    timings.to_csv(evaluation / "subset_processing_times.csv", index=False)
    pd.DataFrame(memberships).to_csv(evaluation / "temporal_subsets.csv", index=False)
    pd.DataFrame([{"requested_windows": size, "status": "available" if str(size) in subsets else "unavailable"}
                  for size in config["subset_sizes"]]).to_csv(evaluation / "subset_availability.csv", index=False)

    nonoverlap_ids = select_nonoverlapping(metadata)
    samples = {"overlapping": metadata.window_id.tolist(), "without_anomalies": sensitivity_ids,
               "nonoverlapping": nonoverlap_ids}
    correlations, validity = evaluate_glcm(features, samples, outputs)
    metadata[["do_mean", "do_min", "do_max", "do_std", "temp_mean", "ph_mean"]].describe().T.to_csv(
        evaluation / "window_descriptive_statistics.csv"
    )
    metadata[metadata.window_id.isin(nonoverlap_ids)].to_csv(evaluation / "nonoverlapping_windows.csv", index=False)
    neighbor_overlap = max(config["window_size"] - config["stride"], 0)
    overview = {
        "valid_windows": len(metadata), "nonoverlapping_windows": len(nonoverlap_ids),
        "glcm_sample_counts": {group: len(ids) for group, ids in samples.items()},
        "shared_points_between_neighbors": neighbor_overlap,
        "shared_fraction_between_neighbors": neighbor_overlap / config["window_size"],
        "subset_counts": {group: len(ids) for group, ids in subsets.items()},
        "missing_primary_features": int(len(metadata) - features.source.eq(
            f"segmented_labels_k{config['primary_k']}").sum()),
    }
    write_json(evaluation / "experiment_summary.json", overview)

    kmeans_distributions(metrics, summary, figures)
    plot_glcm_distributions(features, figures)
    plot_glcm_associations(correlations, samples, figures)
    plot_glcm_formulas(features, figures)
    plot_glcm_diagnostics(outputs / "features", validity, figures)
    plot_glcm_representations(metadata, outputs, config)
    timing_figure(timings, figures)
    levels = plot_do_examples(metadata, outputs, config["primary_k"])
    levels.to_csv(evaluation / "observed_do_examples.csv", index=False)
    return summary, correlations, overview


def kmeans_distributions(metrics, summary, figures):
    scores = [("silhouette", "Silhouette"), ("davies_bouldin", "Davies–Bouldin"), ("inertia", "Inertia")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
    for ax, (score, label) in zip(axes, scores, strict=True):
        valid = metrics.dropna(subset=[score])
        if len(valid):
            sns.boxplot(data=valid, x="k", y=score, ax=ax, color="#6CA6A0")
        ax.set(xlabel="K", ylabel=label, title=label)
    save_figure(fig, figures / "kmeans_metric_distributions.png")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
    for ax, (score, label) in zip(axes, scores, strict=True):
        for k, group in summary.groupby("k"):
            ordered = group.sort_values("windows")
            ax.plot(ordered.windows, ordered[f"{score}_mean"], marker="o", label=f"K = {k}")
        ax.set(xlabel="Jumlah window", ylabel=f"Rata-rata {label}")
    axes[0].legend()
    save_figure(fig, figures / "kmeans_metric_comparison.png")


def timing_figure(timings, figures):
    total = timings[timings.k.eq("all_k")].sort_values("windows")
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    ax.bar(total.windows.astype(str), total.total_compute_seconds, color="#146D74")
    ax.set(xlabel="Jumlah window", ylabel="Detik", title="Waktu segmentasi dan evaluasi tiga K")
    save_figure(fig, figures / "subset_processing_times.png")


def plot_do_examples(metadata, outputs, primary_k):
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 6.5))
    records = []
    for row_index, (label, quantile) in enumerate((("DO relatif rendah", 0.10), ("DO relatif tinggi", 0.90))):
        target = float(metadata.do_mean.quantile(quantile))
        nearest = metadata.loc[(metadata.do_mean - target).abs().idxmin()]
        window = nearest.window_id
        records.append({"category": label, "reference_quantile": quantile, "quantile_do": target,
                        "window_id": window, "actual_do": nearest.do_mean, "segment_id": nearest.segment_id})
        paths = [outputs / "rgb" / f"{window}.png", outputs / "segmentation" / f"k{primary_k}" / f"{window}.png"]
        for column, (path, display) in enumerate(zip(paths, ("RGB", f"K = {primary_k}"), strict=True)):
            ax = axes[row_index, column]
            if path.exists():
                with Image.open(path) as image:
                    ax.imshow(np.asarray(image), interpolation="nearest")
            ax.set_axis_off()
            ax.set_title(f"{label} ({nearest.do_mean:.2f})\n{window} · {display}")
    save_figure(fig, outputs / "figures" / "observed_do_examples.png")
    return pd.DataFrame(records)
