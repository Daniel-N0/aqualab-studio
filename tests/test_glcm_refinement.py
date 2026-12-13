import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.glcm import aggregate_glcm, glcm_statistics, label_permutations, texture_features


VARIANCE_TOLERANCE = 1e-12


def test_uts_energy_and_homogeneity_manual_glcm():
    p = np.array([[1/4, 0, 1/4], [0, 0, 0], [1/4, 0, 1/4]])[:, :, None, None]
    measures, flags = glcm_statistics(p, VARIANCE_TOLERANCE)
    expected = {"contrast": 2, "dissimilarity": 1, "homogeneity_uts": 2/3,
                "homogeneity_skimage": 3/5, "energy_uts": 1/4, "asm": 1/4,
                "energy_skimage": 1/2, "correlation_corrected": 0, "correlation_skimage": 0}
    for feature, value in expected.items():
        assert measures[feature][0] == pytest.approx(value)
    assert np.array_equal(measures["energy_uts"], measures["asm"])
    assert flags["correlation_valid"].tolist() == [True]


def test_glcm_label_permutation_and_centroid_invariance():
    config = {"glcm_distance": 1, "angles_degrees": [0, 45, 90, 135],
              "glcm_variance_tolerance": 1e-12, "glcm_invariance_atol": 1e-12}
    labels = np.array([[0,0,2,2], [0,0,1,2], [1,0,1,1], [2,0,2,1]], dtype=np.uint8)
    palette = np.array([[5, 10, 20], [40, 50, 60], [150, 160, 180]], dtype=np.uint8)
    features, _ = texture_features(labels, 3, config)
    rows = pd.DataFrame(label_permutations(labels, palette, features, config))
    assert rows.permutation.nunique() == 6
    assert rows.reconstructed_rgb_identical.all()
    assert not rows.loc[rows.feature.isin(["asm", "energy_uts", "energy_skimage"]), "changed"].any()
    assert rows.loc[rows.feature.eq("homogeneity_uts"), "changed"].any()
    assert rows.loc[rows.feature.eq("correlation_corrected"), "changed"].any()
    assert not rows.loc[rows.permutation.eq("2-1-0"), "changed"].any()


def test_zero_marginal_variance_and_partial_angle_aggregation():
    constant = np.array([[1, 0], [0, 0]])
    anticorrelated = np.array([[0, 1/2], [1/2, 0]])
    asymmetric = np.array([[1/2, 1/2], [0, 0]])
    matrices = np.stack([constant, anticorrelated, asymmetric], axis=-1)[:, :, None, :]
    features, flags = glcm_statistics(matrices, VARIANCE_TOLERANCE)
    assert flags["correlation_valid"].tolist() == [False, True, False]
    assert flags["correlation_invalid_reason"][[0,2]].tolist() == ["marginal_variance_at_or_below_tolerance"] * 2
    assert flags["marginal_variance_i"][2] == 0 and flags["marginal_variance_j"][2] > 0
    np.testing.assert_allclose(features["correlation_corrected"], [np.nan, -1, np.nan], equal_nan=True)
    np.testing.assert_allclose(features["correlation_skimage"], [1, -1, 1])
    result = aggregate_glcm(features, flags)
    assert result["correlation_valid_angles"] == 1
    assert result["correlation_total_angles"] == 3
    assert result["correlation_corrected"] == -1
    assert result["correlation_skimage"] == pytest.approx(1/3)


def test_entirely_undefined_and_near_zero_variance_angles():
    tiny = np.array([[1-1e-14, 0], [0, 1e-14]])
    constant = np.array([[1, 0], [0, 0]])
    matrices = np.stack([tiny, constant], axis=-1)[:, :, None, :]
    features, flags = glcm_statistics(matrices, VARIANCE_TOLERANCE)
    assert 0 < flags["marginal_variance_i"][0] <= VARIANCE_TOLERANCE
    result = aggregate_glcm(features, flags)
    assert result["correlation_valid_angles"] == 0
    assert np.isnan(result["correlation_corrected"])
    assert np.isfinite(result["homogeneity_uts"])
    assert result["energy_uts"] == result["asm"]


def test_cli_notebook_reproduce_research_outputs():
    cli_path = os.getenv("PCD_PHASE15_CLI")
    notebook_path = os.getenv("PCD_PHASE15_NOTEBOOK")
    if not cli_path or not notebook_path:
        pytest.skip("Siapkan artefak CLI dan notebook penelitian untuk uji kesetaraan integrasi.")
    left, right = Path(cli_path), Path(notebook_path)
    csv_paths = (
        "data/processed/cleaned_data.csv", "data/processed/window_metadata.csv",
        "outputs/features/glcm_per_angle.csv", "outputs/features/glcm_mean_features.csv",
        "outputs/features/glcm_label_permutation_summary.csv", "outputs/features/glcm_label_permutations.csv",
        "outputs/evaluation/kmeans_summary.csv", "outputs/evaluation/glcm_do_correlations.csv",
        "outputs/evaluation/glcm_distribution_summary.csv", "outputs/evaluation/glcm_correlation_conventions.csv",
        "outputs/evaluation/glcm_sample_membership.csv", "outputs/evaluation/glcm_sensitivity_pairing.csv",
        "outputs/evaluation/glcm_zero_variance_summary.csv",
    )
    for name in csv_paths:
        pd.testing.assert_frame_equal(pd.read_csv(left / name), pd.read_csv(right / name),
                                      check_exact=False, rtol=1e-10, atol=1e-12)
    for name in (
        "outputs/gasf/gasf_matrices.npz", "outputs/segmentation/label_maps.npz",
        "outputs/features/glcm_representations.npz",
    ):
        with np.load(left / name) as a, np.load(right / name) as b:
            assert a.files == b.files
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])
    for group in ("rgb", "segmentation/k2", "segmentation/k3", "segmentation/k4"):
        relative = Path("outputs") / group
        expected = sorted((left / relative).glob("*.png"))
        actual = sorted((right / relative).glob("*.png"))
        assert len(expected) == len(actual) > 0
        for a, b in zip(expected, actual, strict=True):
            assert a.name == b.name and a.read_bytes() == b.read_bytes()
