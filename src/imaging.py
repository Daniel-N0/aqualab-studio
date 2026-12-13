"""Normalisasi, GASF, pembentukan RGB, segmentasi, dan fitur tekstur."""
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, pairwise_distances, silhouette_score
from threadpoolctl import threadpool_limits

from src.data_processing import CHANNELS, LABELS, save_figure, write_json


def fit_scaler(cleaned):
    data = cleaned[CHANNELS].to_numpy(dtype=float)
    if data.size == 0 or not np.isfinite(data).all():
        raise ValueError("Scaler memerlukan data bersih yang finite.")
    return {"minimum": data.min(axis=0).tolist(), "maximum": data.max(axis=0).tolist()}


def scale_minmax(values, minimum, maximum):
    values = np.asarray(values, dtype=float)
    minimum = np.asarray(minimum, dtype=float)
    maximum = np.asarray(maximum, dtype=float)
    if not (np.isfinite(values).all() and np.isfinite(minimum).all() and np.isfinite(maximum).all()):
        raise ValueError("Nilai dan batas scaler harus finite.")
    span = maximum - minimum
    if np.any(span < 0):
        raise ValueError("Batas minimum melebihi maksimum.")
    if np.any(values < minimum - 1e-10) or np.any(values > maximum + 1e-10):
        raise ValueError("Nilai berada di luar batas scaler.")
    fraction = np.divide(values - minimum, span, out=np.full_like(values, 0.5), where=span > 0)
    return np.clip(2 * fraction - 1, -1, 1)


def save_scaler(scaler, output):
    write_json(output, {
        "mode": "global_per_channel_from_cleaned_data",
        "channels": dict(zip(CHANNELS, zip(scaler["minimum"], scaler["maximum"], strict=True), strict=True)),
        "range": [-1, 1], "constant_channel_value": 0,
    })


def gasf(values):
    if values.ndim < 2 or not np.isfinite(values).all():
        raise ValueError("GASF memerlukan array finite dengan sumbu timestep dan kanal.")
    if np.any(np.abs(values) > 1 + 1e-12):
        raise ValueError("Input GASF di luar [-1, 1].")
    angles = np.arccos(np.clip(values, -1, 1))
    return np.cos(angles[..., :, None, :] + angles[..., None, :, :])


def validate_gasf(matrices, n_windows, size):
    if matrices.shape != (n_windows, size, size, 3):
        raise ValueError(f"Dimensi GASF tidak sesuai: {matrices.shape}")
    if not (np.isfinite(matrices).all() and np.all(np.abs(matrices) <= 1)):
        raise ValueError("GASF memuat nilai non-finit atau di luar rentang.")
    if not np.allclose(matrices, matrices.swapaxes(1, 2), rtol=0, atol=1e-12):
        raise ValueError("GASF tidak simetris.")


def save_gasf(values, normalized, metadata, matrices, folder):
    ids = metadata.window_id.to_numpy(dtype=str)
    np.savez_compressed(folder / "gasf_matrices.npz", gasf=matrices, normalized_values=normalized,
                        window_ids=ids, channels=np.array(CHANNELS))
    local = scale_minmax(values, values.min(axis=1, keepdims=True), values.max(axis=1, keepdims=True))
    alternate = gasf(local)
    mean_delta = np.abs(matrices - alternate).mean(axis=(1, 2))
    comparison = pd.DataFrame(mean_delta, columns=[f"{channel}_gasf_mae" for channel in CHANNELS])
    comparison.insert(0, "window_id", ids)
    comparison["global_mean_scaled_do"] = normalized[:, :, 0].mean(axis=1)
    comparison["local_mean_scaled_do"] = local[:, :, 0].mean(axis=1)
    comparison["actual_window_do"] = metadata.do_mean
    comparison.to_csv(folder / "global_vs_local_scaling.csv", index=False)
    comparison.drop(columns="window_id").describe().T.to_csv(folder / "scaling_comparison_summary.csv")

    index = int(np.argsort(metadata.do_mean.to_numpy(), kind="stable")[len(metadata) // 2])
    fig, axes = plt.subplots(3, 3, figsize=(10, 9), layout="constrained")
    for col, label in enumerate(LABELS):
        axes[0, col].plot(np.linspace(0, metadata.timestamp_span_minutes.iloc[index], values.shape[1]), values[index, :, col], marker=".", color="#146D74")
        axes[0, col].set(title=label, xlabel="Menit sejak titik pertama")
        for row, image, title in ((1, matrices, "GASF global"), (2, alternate, "GASF per window")):
            mapped = axes[row, col].imshow(image[index, :, :, col], vmin=-1, vmax=1,
                                           cmap="coolwarm", interpolation="nearest")
            axes[row, col].set(title=title, xlabel="Timestep", ylabel="Timestep")
    fig.colorbar(mapped, ax=list(axes[1:].ravel()), label="Hubungan angular", shrink=0.8)
    fig.suptitle(f"Deret waktu dan transformasi {ids[index]}")
    fig.savefig(folder / "timeseries_vs_gasf.png", dpi=150)
    plt.close(fig)


def gasf_to_rgb(matrices):
    if not np.isfinite(matrices).all() or np.any(np.abs(matrices) > 1 + 1e-12):
        raise ValueError("Matriks untuk RGB harus finite dan berada dalam [-1, 1].")
    return np.rint((np.clip(matrices, -1, 1) + 1) * 127.5).astype(np.uint8)


def save_rgb(rgb, metadata, folder, size):
    expected = (len(metadata), size, size, 3)
    if rgb.dtype != np.uint8 or rgb.shape != expected:
        raise ValueError(f"Dimensi atau tipe RGB salah: {rgb.shape}, {rgb.dtype}")
    records = []
    for window, image in zip(metadata.window_id, rgb, strict=True):
        path = folder / f"{window}.png"
        Image.fromarray(image).save(path, format="PNG")
        with Image.open(path) as stored:
            decoded = np.asarray(stored)
            if stored.mode != "RGB" or decoded.dtype != np.uint8 or not np.array_equal(decoded, image):
                raise ValueError(f"PNG tidak valid: {window}")
        records.append({"window_id": window, "filename": path.name, "height": size, "width": size,
                        "channels": 3, "dtype": "uint8", "verified_lossless": True})
    pd.DataFrame(records).to_csv(folder / "rgb_manifest.csv", index=False)


def segment_image(image, k, random_state, n_init, distances=None, unique_colors=None):
    shape = image.shape[:2]
    pixels = image.reshape(-1, 3).astype(np.float64)
    if unique_colors is None:
        unique_colors = len(np.unique(pixels, axis=0))
    outcome = {"k": k, "unique_colors": unique_colors, "effective_clusters": 0,
               "silhouette": np.nan, "davies_bouldin": np.nan, "inertia": np.nan,
               "status": "skipped", "reason": ""}
    if unique_colors < k:
        outcome["reason"] = "Jumlah warna unik kurang dari K"
        return outcome, None, None

    model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init, algorithm="lloyd")
    raw = model.fit_predict(pixels)
    centers = model.cluster_centers_
    luminance = centers @ np.array([0.2125, 0.7154, 0.0721])
    order = np.lexsort((centers[:, 2], centers[:, 1], centers[:, 0], luminance))
    canonical = np.empty_like(order)
    canonical[order] = np.arange(k)
    labels = canonical[raw]
    n_labels = len(np.unique(labels))
    outcome.update(effective_clusters=n_labels, inertia=float(model.inertia_))
    if 2 <= n_labels < len(pixels):
        if distances is None:
            distances = pairwise_distances(pixels)
        outcome["silhouette"] = float(silhouette_score(distances, labels, metric="precomputed"))
        outcome["davies_bouldin"] = float(davies_bouldin_score(pixels, labels))
        outcome["status"] = "ok" if n_labels == k else "partial"
        if n_labels != k:
            outcome["reason"] = "Jumlah cluster aktual lebih kecil daripada K"
    else:
        outcome["status"] = "partial"
        outcome["reason"] = "Jumlah cluster aktual tidak memenuhi syarat evaluasi internal"
    colors = np.rint(centers[raw]).clip(0, 255).astype(np.uint8)
    return outcome, labels.reshape(shape).astype(np.uint8), colors.reshape(image.shape)


def run_segmentation(rgb, metadata, config, folder, show_progress=True):
    keys = config["k_values"]
    label_maps = np.full((len(rgb), len(keys), *rgb.shape[1:3]), fill_value=-1, dtype=np.int16)
    metrics = []
    for k in keys:
        (folder / f"k{k}").mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for index, (window, image) in enumerate(zip(metadata.window_id, rgb, strict=True)):
            shared_start = perf_counter()
            pixels = image.reshape(-1, 3).astype(np.float64)
            unique_count = len(np.unique(pixels, axis=0))
            distances = pairwise_distances(pixels) if unique_count >= min(keys) else None
            shared_seconds = perf_counter() - shared_start
            for pos, k in enumerate(keys):
                started = perf_counter()
                outcome, labels, segmented = segment_image(
                    image, k, config["seed"], config["n_init"], distances, unique_count
                )
                outcome["seconds_compute"] = perf_counter() - started
                outcome["seconds_shared_distances"] = shared_seconds
                outcome["window_id"] = window
                metrics.append(outcome)
                if labels is not None:
                    label_maps[index, pos] = labels
                    Image.fromarray(segmented).save(folder / f"k{k}" / f"{window}.png")
            if show_progress and (index + 1) % 100 == 0:
                print(f"Segmentasi {index + 1}/{len(rgb)} window", flush=True)

    frame = pd.DataFrame(metrics)
    frame.to_csv(folder / "segmentation_metrics.csv", index=False)
    np.savez_compressed(folder / "label_maps.npz", labels=label_maps, k_values=np.asarray(keys),
                        window_ids=metadata.window_id.to_numpy(dtype=str))
    chosen = int(np.argsort(metadata.do_mean.to_numpy(), kind="stable")[len(metadata) // 2])
    plot_segmented_example(rgb[chosen], metadata.window_id.iloc[chosen], keys, folder)
    return frame, label_maps


def plot_segmented_example(image, window, keys, folder):
    fig, axes = plt.subplots(1, 1 + len(keys), figsize=(10, 2.9), squeeze=False)
    axes = axes.ravel()
    axes[0].imshow(image, interpolation="nearest")
    axes[0].set_title("RGB asli")
    for ax, k in zip(axes[1:], keys, strict=True):
        path = folder / f"k{k}" / f"{window}.png"
        if path.exists():
            with Image.open(path) as segmented:
                ax.imshow(np.asarray(segmented), interpolation="nearest")
        else:
            ax.text(0.5, 0.5, "Dilewati", ha="center")
        ax.set_title(f"K = {k}")
    for ax in axes:
        ax.set_axis_off()
    fig.suptitle(f"Segmentasi {window}")
    save_figure(fig, folder / "segment_results.png")
