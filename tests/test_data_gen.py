"""Tests for kelly_solver/data_gen.py."""

import numpy as np
import pytest

from kelly_solver.data_gen import (
    generate_instance,
    generate_instances,
    generate_all_instances,
    REGIMES,
    VARIANCE_LEVELS,
    VARIANCE_LABELS,
    BetInstance,
)


class TestGenerateInstance:
    def test_basic_generation(self):
        rng = np.random.default_rng(42)
        inst = generate_instance(10, "gnd2", 0.01, "low", 0, rng)
        assert inst.N == 10
        assert len(inst.p_i) == 10
        assert len(inst.b_i) == 10

    def test_probabilities_in_range(self):
        rng = np.random.default_rng(42)
        for regime in REGIMES:
            inst = generate_instance(5, regime, 0.025, "medium", 0, rng)
            assert np.all(inst.p_i > 0) and np.all(inst.p_i < 1), \
                f"p_i out of range for regime {regime}"
            assert np.all(inst.b_i > 0), f"b_i not positive for regime {regime}"

    def test_q_in_range(self):
        rng = np.random.default_rng(42)
        inst = generate_instance(20, "gnd1", 0.05, "high", 0, rng)
        assert np.all(inst.q >= 0.1) and np.all(inst.q <= 0.9)

    def test_positive_edge_bets(self):
        """All bets should have positive expected return (mu_i > 0)."""
        rng = np.random.default_rng(42)
        for regime in REGIMES:
            inst = generate_instance(10, regime, 0.025, "medium", 0, rng)
            assert np.all(inst.mu_i > 0), \
                f"Non-positive edge bet found for regime {regime}"

    def test_side_assignment(self):
        """YES side: p_i = p_raw, NO side: p_i = 1 - p_raw."""
        rng = np.random.default_rng(42)
        inst = generate_instance(10, "gnd2", 0.025, "medium", 0, rng)
        for i in range(inst.N):
            if inst.side[i] == "YES":
                assert abs(inst.p_i[i] - inst.p_raw[i]) < 1e-10
                expected_b = (1.0 - inst.q[i]) / inst.q[i]
                assert abs(inst.b_i[i] - expected_b) < 1e-10
            else:
                assert abs(inst.p_i[i] - (1.0 - inst.p_raw[i])) < 1e-10
                expected_b = inst.q[i] / (1.0 - inst.q[i])
                assert abs(inst.b_i[i] - expected_b) < 1e-10

    def test_kelly_fraction_nonnegative(self):
        """Standalone Kelly fractions should be >= 0 (long-only)."""
        rng = np.random.default_rng(42)
        inst = generate_instance(10, "gnd2", 0.025, "medium", 0, rng)
        assert np.all(inst.f_star_i >= 0)

    def test_U_star_nonnegative(self):
        """Standalone optimal log wealth should be >= 0."""
        rng = np.random.default_rng(42)
        inst = generate_instance(10, "gnd2", 0.025, "medium", 0, rng)
        assert np.all(inst.U_star_i >= 0)

    def test_all_regimes(self):
        rng = np.random.default_rng(42)
        for regime in REGIMES:
            inst = generate_instance(5, regime, 0.025, "medium", 0, rng)
            assert inst.regime == regime
            assert inst.N == 5

    def test_reproducibility(self):
        """Same seed should produce same instance."""
        inst1 = generate_instance(10, "gnd2", 0.025, "medium", 0, np.random.default_rng(42))
        inst2 = generate_instance(10, "gnd2", 0.025, "medium", 0, np.random.default_rng(42))
        assert np.allclose(inst1.p_i, inst2.p_i)
        assert np.allclose(inst1.b_i, inst2.b_i)


class TestGenerateInstances:
    def test_correct_count(self):
        instances = generate_instances(10, 5, "gnd2", 0.025, "medium", base_seed=42)
        assert len(instances) == 5

    def test_different_instances(self):
        """Different instances should have different bet parameters."""
        instances = generate_instances(10, 3, "gnd2", 0.025, "medium", base_seed=42)
        assert not np.allclose(instances[0].p_i, instances[1].p_i)

    def test_instance_ids(self):
        instances = generate_instances(10, 5, "gnd2", 0.025, "medium", base_seed=42)
        for i, inst in enumerate(instances):
            assert inst.instance_id == i


class TestGenerateAllInstances:
    def test_total_count(self):
        """Should generate 12 * n_instances total instances."""
        n_instances = 3
        all_inst = generate_all_instances(N=5, n_instances=n_instances, base_seed=42)
        assert len(all_inst) == 12 * n_instances

    def test_all_regimes_present(self):
        all_inst = generate_all_instances(N=5, n_instances=2, base_seed=42)
        regimes_found = set(inst.regime for inst in all_inst)
        assert regimes_found == set(REGIMES)

    def test_all_variance_levels_present(self):
        all_inst = generate_all_instances(N=5, n_instances=2, base_seed=42)
        var_levels_found = set(inst.var_level for inst in all_inst)
        assert var_levels_found == set(VARIANCE_LEVELS)


class TestEdgeCases:
    def test_single_bet(self):
        rng = np.random.default_rng(42)
        inst = generate_instance(1, "gnd2", 0.025, "medium", 0, rng)
        assert inst.N == 1
        assert len(inst.p_i) == 1

    def test_large_N(self):
        rng = np.random.default_rng(42)
        inst = generate_instance(100, "gnd2", 0.025, "medium", 0, rng)
        assert inst.N == 100
        assert np.all(inst.p_i > 0) and np.all(inst.p_i < 1)

    def test_high_variance(self):
        rng = np.random.default_rng(42)
        inst = generate_instance(10, "gnd1", 0.05, "high", 0, rng)
        assert np.all(np.isfinite(inst.p_i))
        assert np.all(np.isfinite(inst.b_i))
