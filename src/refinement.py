"""Evaluasi deskriptif dan visualisasi untuk penyempurnaan GLCM."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.data_processing import build_windows, save_figure, segment_records
from src.glcm import DO_STATISTICS, GLCM_FEATURES, GLCM_SOURCE_NAMES
from src.imaging import scale_minmax


GLCM_SAMPLE_NAMES = {
    "overlapping": "Bertumpang tindih",
    "without_anomalies": "Tanpa rekaman bertanda",
    "nonoverlapping": "Tanpa tumpang tindih",
}


def pair_without_anomalies(metadata, windows, cleaned, scaler, config, folder):
    interval = config["interval_minutes"]
    filtered = segment_records(cleaned.loc[~cleaned.anomaly_flag], interval)
    alternate, values = build_windows(filtered, config["window_size"], config["stride"], interval)
    keys = ["node_id", "start_timestamp", "end_timestamp"]
    positions = pd.MultiIndex.from_frame(metadata[keys]).get_indexer(pd.MultiIndex.from_frame(alternate[keys]))
    if (positions < 0).any() or len(np.unique(positions)) != len(positions):
        raise ValueError("Window sensitivitas tidak memiliki pasangan unik di data utama.")
    matched = windows[positions]
    identical = np.array_equal(values, matched) and np.array_equal(
        scale_minmax(values, **scaler), scale_minmax(matched, **scaler)
    )
    if not identical:
        raise ValueError("Nilai window sensitivitas berubah walaupun timestamp sama.")
    paired = alternate[keys].assign(
        window_id=metadata.window_id.iloc[positions].to_numpy(),
        sensitivity_window_id=alternate.window_id,
        original_segment_id=metadata.segment_id.iloc[positions].to_numpy(),
        sensitivity_segment_id=alternate.segment_id,
        same_values_fixed_scaler=identical,
    )
    paired.to_csv(folder / "glcm_sensitivity_pairing.csv", index=False)
    return paired.window_id.tolist()


def correlate_features(features, sample_name):
    records = []
    for source, group in features.groupby("source", sort=False):
        for feature in GLCM_FEATURES:
            for target in DO_STATISTICS:
                pairs = group[[feature, target]].replace([np.inf, -np.inf], np.nan).dropna()
                eligible = len(pairs) >= 2 and pairs.nunique().min() > 1
                records.append({
                    "sampling": sample_name, "source": source, "feature": feature, "do_statistic": target,
                    "n_pairs": len(pairs),
                    "pearson_r": pairs[feature].corr(pairs[target], method="pearson") if eligible else np.nan,
                    "spearman_r": pairs[feature].corr(pairs[target], method="spearman") if eligible else np.nan,
                    "status": "ok" if eligible else "koefisien tidak terdefinisi",
                })
    return records


def evaluate_glcm(features, samples, outputs):
    evaluation = outputs / "evaluation"
    statistics, coefficients, validity, membership = [], [], [], []
    for sample, ids in samples.items():
        membership.extend({"sampling": sample, "window_id": window} for window in ids)
        group = features[features.window_id.isin(ids)]
        coefficients.extend(correlate_features(group, sample))
        for source, block in group.groupby("source", sort=False):
            for feature in GLCM_FEATURES:
                values = block[feature].dropna()
                statistics.append({
                    "sampling": sample, "source": source, "feature": feature, "windows": len(block),
                    "valid": len(values), "invalid": len(block) - len(values),
                    "mean": values.mean(), "std": values.std(), "min": values.min(),
                    "q25": values.quantile(.25), "median": values.median(),
                    "q75": values.quantile(.75), "max": values.max(),
                })
            valid = block.correlation_valid_angles
            total = block.correlation_total_angles
            validity.append({
                "sampling": sample, "source": source, "windows": len(block),
                "angles_total": int(total.sum()), "angles_valid": int(valid.sum()),
                "angles_invalid": int((total - valid).sum()), "windows_all_valid": int(valid.eq(total).sum()),
                "windows_partially_valid": int((valid.gt(0) & valid.lt(total)).sum()),
                "windows_none_valid": int(valid.eq(0).sum()),
                "windows_valid_before": int(block.correlation_skimage.notna().sum()),
                "windows_valid_after": int(block.correlation_corrected.notna().sum()),
                "uncorrected_mean": block.correlation_skimage.mean(),
                "corrected_mean": block.correlation_corrected.mean(),
                "uncorrected_median": block.correlation_skimage.median(),
                "corrected_median": block.correlation_corrected.median(),
                "uncorrected_std": block.correlation_skimage.std(),
                "corrected_std": block.correlation_corrected.std(),
            })

    correlations = pd.DataFrame(coefficients)
    keys = ["sampling", "source", "do_statistic"]
    for column, method in [("pearson_r", "pearson"), ("spearman_r", "spearman")]:
        correlations[f"{method}_abs_rank"] = correlations[column].abs().groupby(
            [correlations[key] for key in keys]
        ).rank(method="min", ascending=False).astype("Int64")
    stats = pd.DataFrame(statistics)
    validity_table = pd.DataFrame(validity)
    correlations.to_csv(evaluation / "glcm_do_correlations.csv", index=False)
    stats.to_csv(evaluation / "glcm_distribution_summary.csv", index=False)
    validity_table.to_csv(evaluation / "glcm_zero_variance_summary.csv", index=False)
    pd.DataFrame(membership).to_csv(evaluation / "glcm_sample_membership.csv", index=False)

    columns = [*keys, "n_pairs", "pearson_r", "spearman_r"]
    original = correlations.loc[correlations.feature.eq("correlation_skimage"), columns]
    corrected = correlations.loc[correlations.feature.eq("correlation_corrected"), columns]
    change = original.merge(corrected, on=keys, suffixes=("_before", "_after"), validate="one_to_one")
    for column in ["n_pairs", "pearson_r", "spearman_r"]:
        change[f"{column}_delta"] = change[f"{column}_after"] - change[f"{column}_before"]
    change.to_csv(evaluation / "glcm_correlation_conventions.csv", index=False)
    return correlations, validity_table


def annotated_matrix(ax, matrix, *, cmap="RdBu_r", bound=1, precision=2):
    pixels = ax.imshow(matrix.to_numpy(dtype=float), cmap=plt.get_cmap(cmap).with_extremes(bad="#E6E8EC"),
                       vmin=-bound, vmax=bound, aspect="auto")
    ax.set(xticks=range(len(matrix.columns)), xticklabels=matrix.columns,
           yticks=range(len(matrix.index)), yticklabels=matrix.index)
    for y, row in enumerate(matrix.to_numpy()):
        for x, value in enumerate(row):
            ax.text(x, y, "–" if not np.isfinite(value) else f"{value:.{precision}f}",
                    ha="center", va="center", fontsize=8,
                    color="white" if np.isfinite(value) and abs(value) > bound * .65 else "#182533")
    return pixels


def plot_glcm_associations(correlations, samples, folder):
    data = correlations[correlations.do_statistic.eq("do_mean")]
    figlabels = {key: f"n={len(ids)}" for key, ids in samples.items()}
    for column, method in [("pearson_r", "Pearson"), ("spearman_r", "Spearman")]:
        fig, axes = plt.subplots(1, 3, figsize=(13.8, 5.1), layout="constrained")
        for n, (ax, (source, title)) in enumerate(zip(axes, GLCM_SOURCE_NAMES.items(), strict=True)):
            subset = data[data.source.eq(source)]
            matrix = subset.pivot(index="feature", columns="sampling", values=column)
            matrix = matrix.reindex(index=GLCM_FEATURES, columns=samples).rename(columns=figlabels)
            plotted = annotated_matrix(ax, matrix)
            ax.set_title(title)
            if n:
                ax.tick_params(labelleft=False)
        fig.colorbar(plotted, ax=axes, label="Koefisien", shrink=.78)
        fig.supxlabel("Urutan kelompok: utama, tanpa anomali, tanpa tumpang tindih")
        fig.suptitle(f"Korelasi {method} fitur GLCM terhadap rerata DO aktual")
        fig.savefig(folder / f"feature_do_{column}.png", dpi=170)
        plt.close(fig)

    anchor = data[data.sampling.eq("overlapping")]
    for sample, filename in [("nonoverlapping", "overlap_vs_nonoverlap"),
                             ("without_anomalies", "anomaly_sensitivity")]:
        selected = data[data.sampling.eq(sample)].merge(anchor, on=["source", "feature"],
                                                        suffixes=("_other", "_main"), validate="one_to_one")
        fig, axes = plt.subplots(1, 2, figsize=(11, 5.5), layout="constrained")
        for idx, (ax, (column, label)) in enumerate(zip(axes, [("pearson_r", "Pearson"), ("spearman_r", "Spearman")])):
            selected["delta"] = selected[f"{column}_other"] - selected[f"{column}_main"]
            matrix = selected.pivot(index="feature", columns="source", values="delta")
            matrix = matrix.reindex(index=GLCM_FEATURES, columns=GLCM_SOURCE_NAMES).rename(
                columns={"segmented_labels_k3": "Label", "centroid_grayscale_k3": "Centroid", "rgb_grayscale": "RGB"}
            )
            plot = annotated_matrix(ax, matrix, bound=1, precision=3)
            ax.set_title(label)
            if idx:
                ax.tick_params(labelleft=False)
        fig.colorbar(plot, ax=axes, label="Δ koefisien", shrink=.8)
        fig.suptitle(f"{GLCM_SAMPLE_NAMES[sample]} ({len(samples[sample])}) dikurangi utama ({len(samples['overlapping'])})")
        fig.savefig(folder / f"{filename}.png", dpi=170)
        plt.close(fig)


def plot_glcm_distributions(features, folder):
    for source, block in features.groupby("source", sort=False):
        fig, axes = plt.subplots(3, 3, figsize=(11, 7.6), layout="constrained")
        for ax, feature in zip(axes.ravel(), GLCM_FEATURES, strict=True):
            ax.hist(block[feature].dropna(), bins=24, color="#146D74")
            ax.set(title=feature.replace("_", " "), ylabel="Jumlah window")
        fig.suptitle(f"Distribusi fitur tekstur: {GLCM_SOURCE_NAMES[source]}")
        fig.savefig(folder / f"glcm_distribution_{source}.png", dpi=170)
        plt.close(fig)


def plot_glcm_formulas(features, folder):
    fig, axes = plt.subplots(2, 3, figsize=(10.7, 6.2), layout="constrained")
    for index, (source, label) in enumerate(GLCM_SOURCE_NAMES.items()):
        group = features[features.source.eq(source)]
        for row, name in enumerate(("energy", "homogeneity")):
            ax = axes[row, index]
            ax.plot([0, 1], [0, 1], "--", color="#82929A", linewidth=1)
            ax.scatter(group[f"{name}_skimage"], group[f"{name}_uts"], s=8, alpha=.45, color="#146D74")
            ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel=f"{name.capitalize()} scikit-image",
                   ylabel=f"{name.capitalize()} UTS", title=label)
    fig.suptitle("Perbandingan konvensi rumus dalam setiap representasi")
    fig.savefig(folder / "glcm_formula_comparison.png", dpi=170)
    plt.close(fig)


def plot_glcm_diagnostics(features_folder, validity, figure_folder):
    diagnostic = pd.read_csv(features_folder / "glcm_label_permutation_summary.csv")
    if len(diagnostic):
        tab = diagnostic.assign(fraction=diagnostic.changed_windows / diagnostic.windows)
        matrix = tab.pivot(index="feature", columns="permutation", values="fraction").reindex(GLCM_FEATURES)
        fig, ax = plt.subplots(figsize=(8, 5.1))
        annotated_matrix(ax, matrix)
        ax.set(title="Proporsi window yang berubah setelah permutasi label K=3",
               xlabel="Pemetaan untuk label awal 0–1–2")
        save_figure(fig, figure_folder / "glcm_label_permutation.png")

    base = validity[validity.sampling.eq("overlapping")].set_index("source").reindex(GLCM_SOURCE_NAMES)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    x = np.arange(len(base))
    axes[0].bar(x, base.angles_valid, color="#146D74", label="Valid")
    axes[0].bar(x, base.angles_invalid, bottom=base.angles_valid, color="#B5573B", label="Varians marginal nol")
    axes[0].set(ylabel="Pasangan window–sudut", xticks=x, xticklabels=["Label", "Centroid", "RGB"])
    axes[0].legend()
    angle_rows = pd.read_csv(features_folder / "glcm_per_angle.csv")
    bad = angle_rows.loc[~angle_rows.correlation_valid]
    if len(bad):
        first = bad.iloc[0]
        sample = angle_rows.loc[angle_rows.window_id.eq(first.window_id) & angle_rows.source.eq(first.source)]
        axes[1].plot(sample.angle_degrees, sample.correlation_skimage, "o--", label="Bawaan")
        axes[1].plot(sample.angle_degrees, sample.correlation_corrected, "s-", label="Sudut valid")
        for row in sample.loc[~sample.correlation_valid].itertuples():
            axes[1].annotate("NaN", (row.angle_degrees, row.correlation_skimage),
                             xytext=(0, -13), textcoords="offset points", ha="center")
        axes[1].set(ylim=(-1.1, 1.18), xticks=sample.angle_degrees, xlabel="Sudut (°)",
                    ylabel="GLCM Correlation", title=f"{first.window_id} · {GLCM_SOURCE_NAMES[first.source]}")
        axes[1].legend(loc="lower left")
    else:
        axes[1].text(.5, .5, "Semua sudut valid", ha="center")
    fig.suptitle("Dampak varians marginal nol pada fitur Correlation")
    fig.savefig(figure_folder / "glcm_zero_variance.png", dpi=170)
    plt.close(fig)


def plot_glcm_representations(metadata, outputs, config):
    k = config["primary_k"]
    figure_folder = outputs / "figures"
    with np.load(outputs / "features" / "glcm_representations.npz") as images:
        eligible = np.flatnonzero((images["labels"] >= 0).all(axis=(1, 2)))
        if not len(eligible):
            return
        index = int(eligible[np.argmin(np.abs(metadata.do_mean.iloc[eligible].to_numpy() - metadata.do_mean.median()))])
        window = metadata.window_id.iloc[index]
        with Image.open(outputs / "rgb" / f"{window}.png") as raw:
            original = np.asarray(raw)
        with Image.open(outputs / "segmentation" / f"k{k}" / f"{window}.png") as reconstructed:
            centroid = np.asarray(reconstructed)
        variants = [(original, "RGB GASF", None), (centroid, "RGB centroid K=3", None),
                    (images["labels"][index], "Peta label K=3", k - 1),
                    (images["centroid_grayscale"][index], "Grayscale centroid", config["glcm_levels"] - 1),
                    (images["rgb_grayscale"][index], "Grayscale RGB GASF", config["glcm_levels"] - 1)]
    fig, axes = plt.subplots(1, 5, figsize=(12, 3.1), layout="constrained")
    for ax, (image, title, high) in zip(axes, variants, strict=True):
        ax.imshow(image, cmap="gray" if high is not None else None, interpolation="nearest", vmin=0, vmax=high)
        ax.set(title=title)
        ax.set_axis_off()
    fig.suptitle(f"Tiga representasi untuk ekstraksi GLCM · {window} (24 × 24 piksel)")
    fig.savefig(figure_folder / "glcm_representations.png", dpi=170)
    plt.close(fig)
