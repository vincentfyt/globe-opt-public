"""Independent arithmetic and saved-data contracts for the E1 extension."""
import math
import random

import numpy as np
import pytest

from experiments import extend_e1 as extension


def test_distribution_preserves_exact_zeros_and_uses_linear_quartiles():
    result = extension.distribution([0, 0, 1, 2, 4])
    assert result == dict(n=5, min=0, q25=0, median=1, q75=2, max=4,
                          zero_count=2, zero_share=.4, negative_count=0)
    assert extension.distribution([1e-16, -1e-16])["zero_count"] == 0
    assert extension.distribution([1e-16, -1e-16])["negative_count"] == 1


def test_marginal_effect_includes_covariance_and_converts_units():
    # b_width=2, b_interaction=3; at dispersion=.5, effect=3.5 pp/pp.
    # Var=4 + 2*.5*(-1) + .5**2*9 = 5.25, so ignoring covariance fails.
    result = extension.marginal_effect(np.array([2., 3.]), np.array([[4., -1.], [-1., 9.]]),
                                        ["width_to_income", extension.INTERACTION], .5)
    assert result["saving_pp_per_one_pp_width"] == 3.5
    assert result["standard_error_pp"] == math.sqrt(5.25)
    np.testing.assert_allclose(result["normal_95_percent_interval_pp"],
                               [3.5 - 1.96 * math.sqrt(5.25), 3.5 + 1.96 * math.sqrt(5.25)], rtol=0, atol=1e-12)


def saved_rows():
    summary = dict(instance="0", n="2", seed="19", t_min="0.15", numpy_version="x", scipy_version="y",
                   I_total="100", T_opt="15", T_baseline="20", saving=".25", n_qdmtt="0",
                   solver_route="linear", width_to_income="2", tau_dispersion=".1",
                   qdmtt_income_share="0", sheltered_share=".2")
    common = {key: summary[key] for key in ("instance", "seed", "t_min", "numpy_version", "scipy_version")}
    children = [dict(common, name="A", I="40", T_j="5", tags="starve|feed|box-upper"),
                dict(common, name="B", I="60", T_j="10", tags="box-lower")]
    return summary, children


def test_cure_hits_use_exact_saved_feed_tag_tokens():
    summary, children = saved_rows()
    assert extension.join_saved_rows([summary], children)[0]["any_at_I_star"] is True
    children[0]["tags"] = "not-feed|box-upper"
    assert extension.join_saved_rows([summary], children)[0]["any_at_I_star"] is False


def test_mismatched_saved_data_are_rejected():
    summary, children = saved_rows()
    children[0]["seed"] = "20"
    with pytest.raises(ValueError, match="metadata"):
        extension.join_saved_rows([summary], children)
    children[0]["seed"] = "19"
    children[0]["T_j"] = "6"
    with pytest.raises(ValueError, match="tax does not match"):
        extension.join_saved_rows([summary], children)


def test_interaction_fit_recovers_known_cross_term():
    # Statistical fixture only, not an economic generator. A nonzero known
    # interaction guards against accidentally fitting the additive model twice.
    rng = random.Random(3)
    rows = []
    for _ in range(100):
        row = {k: rng.random() for k in extension.PREDICTORS}
        row["saving"] = .2 + .3 * row["width_to_income"] - .4 * row["tau_dispersion"] + .8 * row["width_to_income"] * row["tau_dispersion"]
        rows.append(row)
    fitted, predicted, residual = extension.fit(rows, True)
    assert fitted["coefficients"][extension.INTERACTION]["estimate"] == pytest.approx(.8, abs=1e-12, rel=0)
    assert fitted["coefficients"]["width_to_income"]["estimate"] == pytest.approx(.3, abs=1e-12, rel=0)
    np.testing.assert_allclose(residual, 0, atol=1e-12, rtol=0)
    assert fitted["r_squared"] == pytest.approx(1, abs=1e-12, rel=0)


def test_residual_statistics_keep_direction_and_scale():
    result = extension.residual_summary([-1, 0, 2])
    assert result["mean_residual"] == pytest.approx(1 / 3)
    assert result["mae"] == 1
    assert result["rmse"] == math.sqrt(5 / 3)
    assert result["max_absolute_residual"] == 2
