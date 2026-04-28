"""Tests for kelly_solver/features.py."""

import numpy as np
import pytest

from kelly_solver.data_gen import generate_instance
from kelly_solver.features import (
    extract_features,
    extract_features_batch,
    FEATURE_NAMES,
    N_FEATURES,
)


@pytest.fixture
def sample_instance():
    rng = np.random.default_rng(42)
    return generate_instance(20, "gnd2", 0.025, "medium", 0, rng)


class TestExtractFeatures:
    def test_output_shape(self, sample_instance):
        features = extract_features(sample_instance)
        assert features.shape == (N_FEATURES,)
        assert N_FEATURES == 14

    def test_all_finite(self, sample_instance):
        features = extract_features(sample_instance)
        assert np.all(np.isfinite(features)), \
            f"Non-finite features: {features}"

    def test_feature_names_count(self):
        assert len(FEATURE_NAMES) == 14

    def test_std_nonnegative(self, sample_instance):
        """Standard deviation features should be non-negative."""
        features = extract_features(sample_instance)
        # std features are at indices 1, 5, 7, 11, 13
        std_indices = [1, 5, 7, 11, 13]
        for idx in std_indices:
            assert features[idx] >= 0, \
                f"Feature {FEATURE_NAMES[idx]} is negative: {features[idx]}"

    def test_mean_mu_positive(self, sample_instance):
        """Mean expected return should be positive for positive-edge bets."""
        features = extract_features(sample_instance)
        mean_mu_idx = FEATURE_NAMES.index("mean_mu")
        assert features[mean_mu_idx] > 0

    def test_mean_p_in_range(self, sample_instance):
        """Mean win probability should be in (0, 1)."""
        features = extract_features(sample_instance)
        mean_p_idx = FEATURE_NAMES.index("mean_p")
        assert 0 < features[mean_p_idx] < 1

    def test_reproducibility(self, sample_instance):
        """Same instance should give same features."""
        f1 = extract_features(sample_instance)
        f2 = extract_features(sample_instance)
        assert np.allclose(f1, f2)

    def test_different_instances_different_features(self):
        """Different instances should generally give different features."""
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(123)
        inst1 = generate_instance(20, "gnd2", 0.025, "medium", 0, rng1)
        inst2 = generate_instance(20, "gnd2", 0.025, "medium", 1, rng2)
        f1 = extract_features(inst1)
        f2 = extract_features(inst2)
        assert not np.allclose(f1, f2)

    def test_all_regimes(self):
        """Feature extraction should work for all regimes."""
        from kelly_solver.data_gen import REGIMES
        for regime in REGIMES:
            rng = np.random.default_rng(42)
            inst = generate_instance(10, regime, 0.025, "medium", 0, rng)
            features = extract_features(inst)
            assert features.shape == (N_FEATURES,)
            assert np.all(np.isfinite(features)), \
                f"Non-finite features for regime {regime}"


class TestExtractFeaturesBatch:
    def test_output_shape(self):
        instances = [
            generate_instance(10, "gnd2", 0.025, "medium", i, np.random.default_rng(i))
            for i in range(5)
        ]
        X = extract_features_batch(instances)
        assert X.shape == (5, N_FEATURES)

    def test_all_finite(self):
        instances = [
            generate_instance(10, "gnd2", 0.025, "medium", i, np.random.default_rng(i))
            for i in range(3)
        ]
        X = extract_features_batch(instances)
        assert np.all(np.isfinite(X))

    def test_single_instance(self):
        inst = generate_instance(10, "gnd2", 0.025, "medium", 0, np.random.default_rng(42))
        X = extract_features_batch([inst])
        assert X.shape == (1, N_FEATURES)
        assert np.allclose(X[0], extract_features(inst))
