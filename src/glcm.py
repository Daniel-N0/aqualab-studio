"""Fitur GLCM UTS dan diagnostik pembanding."""
from itertools import permutations

import numpy as np
import pandas as pd
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import graycomatrix, graycoprops


GLCM_FEATURES = (
    "contrast", "dissimilarity", "homogeneity_uts", "homogeneity_skimage",
    "energy_uts", "asm", "energy_skimage", "correlation_corrected", "correlation_skimage",
)
GLCM_SOURCE_NAMES = {
    "segmented_labels_k3": "Peta label K=3",
    "centroid_grayscale_k3": "Grayscale centroid K=3",
    "rgb_grayscale": "Grayscale RGB GASF",
}
DO_STATISTICS = ("do_mean", "do_min", "do_max", "do_std")


def glcm_statistics(matrix, variance_tolerance):
    """Hitung fitur dari GLCM (level, level, 1 jarak, sudut)."""
    if not np.isfinite(variance_tolerance) or variance_tolerance < 0:
        raise ValueError("Toleransi varians harus finite dan nonnegatif.")
    totals = matrix.sum(axis=(0, 1), dtype=float)
    probability = np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals > 0)
    levels = np.arange(matrix.shape[0], dtype=float)
    rows = levels[:, None, None, None]
    cols = levels[None, :, None, None]
    row_offset = rows - (probability * rows).sum(axis=(0, 1))
    col_offset = cols - (probability * cols).sum(axis=(0, 1))
    row_var = (probability * row_offset**2).sum(axis=(0, 1))[0]
    col_var = (probability * col_offset**2).sum(axis=(0, 1))[0]
    covariance = (probability * row_offset * col_offset).sum(axis=(0, 1))[0]
    populated = totals[0] > 0
    valid = populated & (row_var > variance_tolerance) & (col_var > variance_tolerance)
    corrected = np.divide(covariance, np.sqrt(row_var * col_var), out=np.full_like(row_var, np.nan), where=valid)
    reason = np.select([~populated, ~valid], ["no_pixel_pairs", "marginal_variance_at_or_below_tolerance"], default="")
    asm = graycoprops(matrix, "ASM")[0]
    features = {
        "contrast": graycoprops(matrix, "contrast")[0],
        "dissimilarity": graycoprops(matrix, "dissimilarity")[0],
        "homogeneity_uts": (probability / (1 + np.abs(rows - cols))).sum(axis=(0, 1))[0],
        "homogeneity_skimage": graycoprops(matrix, "homogeneity")[0],
        "energy_uts": asm,
        "asm": asm,
        "energy_skimage": graycoprops(matrix, "energy")[0],
        "correlation_corrected": corrected,
        "correlation_skimage": graycoprops(matrix, "correlation")[0],
    }
    return features, {"marginal_variance_i": row_var, "marginal_variance_j": col_var,
                      "correlation_valid": valid, "correlation_invalid_reason": reason}


def texture_features(image, levels, config):
    matrix = graycomatrix(image, distances=[config["glcm_distance"]],
                          angles=np.deg2rad(config["angles_degrees"]), levels=levels,
                          symmetric=True, normed=True)
    return glcm_statistics(matrix, config["glcm_variance_tolerance"])


def aggregate_glcm(features, validity):
    valid_count = int(validity["correlation_valid"].sum())
    values = {
        name: float(array.mean()) if name != "correlation_corrected"
        else float(array[validity["correlation_valid"]].mean()) if valid_count else np.nan
        for name, array in features.items()
    }
    values["correlation_valid_angles"] = valid_count
    values["correlation_total_angles"] = len(validity["correlation_valid"])
    return values


def quantize_grayscale(rgb, levels):
    return np.floor(rgb2gray(rgb) * levels).clip(0, levels - 1).astype(np.uint8)


def reconstruct_centroids(label_map, palette):
    return palette[label_map]


def rendered_centroid_palette(label_map, reconstructed, k):
    """Baca RGB centroid uint8 aktual dari hasil segmentasi yang tersimpan."""
    palette = np.zeros((k, 3), dtype=np.uint8)
    for label in np.unique(label_map):
        palette[label] = reconstructed[label_map == label][0]
    if not np.array_equal(reconstruct_centroids(label_map, palette), reconstructed):
        raise ValueError("Peta label tidak konsisten dengan RGB centroid yang tersimpan.")
    return palette


def label_permutations(label_map, palette, base, config):
    rendered = reconstruct_centroids(label_map, palette)
    k = len(palette)
    tolerance = config["glcm_invariance_atol"]
    for permutation in permutations(range(k)):
        permutation = np.asarray(permutation)
        relabeled = permutation[label_map]
        repalette = np.empty_like(palette)
        repalette[permutation] = palette
        equal = bool(np.array_equal(reconstruct_centroids(relabeled, repalette), rendered))
        if not equal:
            raise ValueError("Rekonstruksi berubah setelah permutasi label dan centroid.")
        new, _ = texture_features(relabeled.astype(np.uint8), k, config)
        for feature in GLCM_FEATURES:
            old_scores = base[feature]
            new_scores = new[feature]
            jointly_valid = np.isfinite(old_scores) & np.isfinite(new_scores)
            same_mask = bool(np.array_equal(np.isfinite(old_scores), np.isfinite(new_scores)))
            maximum_delta = float(np.max(np.abs(new_scores[jointly_valid] - old_scores[jointly_valid]))) if jointly_valid.any() else np.nan
            changed = not same_mask or (jointly_valid.any() and maximum_delta > tolerance)
            yield {
                "permutation": "-".join(map(str, permutation)), "feature": feature,
                "same_validity_mask": same_mask, "comparable_angles": int(jointly_valid.sum()),
                "max_abs_delta": maximum_delta, "changed": bool(changed),
                "reconstructed_rgb_identical": equal,
            }


def run_features(rgb, labels, metadata, config, folder, segmentation_folder):
    angles = config["angles_degrees"]
    levels = config["glcm_levels"]
    k = config["primary_k"]
    if k != 3:
        raise ValueError("Eksperimen permutasi Fase 15 menetapkan K utama = 3.")
    k_pos = config["k_values"].index(k)
    detail, summary, coverage, permutations_rows = [], [], [], []
    gray_original = np.stack([quantize_grayscale(image, levels) for image in rgb])
    gray_centroid = np.full(gray_original.shape, -1, dtype=np.int16)
    label_maps = labels[:, k_pos]
    for index, window in enumerate(metadata.window_id):
        label_map = label_maps[index]
        variants = [("rgb_grayscale", gray_original[index], levels)]
        available = bool((label_map >= 0).all())
        coverage.append({"window_id": window, "segmented_labels_available": available,
                         "centroid_grayscale_available": available, "rgb_grayscale_available": True})
        if available:
            with Image.open(segmentation_folder / f"k{k}" / f"{window}.png") as stored:
                segmented = np.asarray(stored)
            palette = rendered_centroid_palette(label_map, segmented, k)
            gray_centroid[index] = quantize_grayscale(reconstruct_centroids(label_map, palette), levels)
            variants = [("segmented_labels_k3", label_map, k),
                        ("centroid_grayscale_k3", gray_centroid[index], levels), *variants]

        for source, image, image_levels in variants:
            values, validity = texture_features(image.astype(np.uint8), image_levels, config)
            for pos, angle in enumerate(angles):
                detail.append({"window_id": window, "source": source, "angle_degrees": angle,
                               **{key: scores[pos] for key, scores in values.items()},
                               **{key: field[pos] for key, field in validity.items()}})
            summary.append({"window_id": window, "source": source, **aggregate_glcm(values, validity)})
            if source == "segmented_labels_k3":
                permutations_rows.extend({"window_id": window, **record}
                                         for record in label_permutations(label_map, palette, values, config))

    detail_frame = pd.DataFrame(detail).merge(metadata, on="window_id", validate="many_to_one")
    summary_frame = pd.DataFrame(summary).merge(metadata, on="window_id", validate="many_to_one")
    if len(detail_frame) != len(summary_frame) * len(angles):
        raise ValueError("Fitur GLCM tidak lengkap per sudut.")
    detail_frame.to_csv(folder / "glcm_per_angle.csv", index=False)
    summary_frame.to_csv(folder / "glcm_mean_features.csv", index=False)
    pd.DataFrame(coverage).to_csv(folder / "feature_coverage.csv", index=False)
    permutation_columns = ["window_id", "permutation", "feature", "same_validity_mask", "comparable_angles",
                           "max_abs_delta", "changed", "reconstructed_rgb_identical"]
    diagnostics = pd.DataFrame(permutations_rows, columns=permutation_columns)
    diagnostics.to_csv(folder / "glcm_label_permutations.csv", index=False)
    diagnostics.groupby(["permutation", "feature"], sort=True).agg(
        windows=("window_id", "size"), changed_windows=("changed", "sum"),
        max_abs_delta=("max_abs_delta", "max"), reconstruction_matches=("reconstructed_rgb_identical", "sum"),
    ).reset_index().to_csv(folder / "glcm_label_permutation_summary.csv", index=False)
    np.savez_compressed(folder / "glcm_representations.npz", labels=label_maps,
                        centroid_grayscale=gray_centroid, rgb_grayscale=gray_original,
                        window_ids=metadata.window_id.to_numpy(dtype=str))
    return summary_frame
