"""Empirical E1 quantile boundaries, ties and joint-cell accounting."""
import numpy as np
import pytest
from experiments import e1_distribution as e1


def test_even_deciles_have_expected_members_and_full_count():
    edges, labels = e1.quantile_bins(list(range(20)), 10)
    np.testing.assert_allclose(edges, np.linspace(0, 19, 11), atol=1e-12, rtol=0)
    assert labels.tolist() == [i // 2 for i in range(20)]
    rows = [{"width_to_income": i, "saving": i / 100} for i in range(20)]
    result = e1.decile_table(rows, "width_to_income")
    assert [b["n"] for b in result["bins"]] == [2] * 10
    assert [b["median"] for b in result["bins"]] == pytest.approx([(.5 + 2*i)/100 for i in range(10)])
    assert result["median_shift"]["last_minus_first_nonempty"] == pytest.approx(.18)
    assert result["median_shift"]["strict_decreases"] == 0
    assert result["median_shift"]["peak_decile"] == 10


def test_ties_are_not_split_and_empty_bins_remain_explicit():
    rows = [{"sheltered_share": 1, "saving": v} for v in (0, .2, .4, .6)]
    result = e1.decile_table(rows, "sheltered_share")
    assert len(result["bins"]) == 10
    assert [b["n"] for b in result["bins"]] == [4] + [0] * 9
    assert result["bins"][0]["median"] == pytest.approx(.3)
    assert all(b["median"] is None for b in result["bins"][1:])
    assert result["median_shift"]["last_minus_first_nonempty"] == 0
    _, labels = e1.quantile_bins([0, 1, 1, 2], 2)
    assert labels.tolist() == [0, 0, 0, 1]


def test_saving_summary_uses_linear_quartiles_without_clipping():
    assert e1.saving_summary([-1, 0, 1, 2]) == dict(n=4, min=-1, q25=-.25, median=.5, q75=1.25, max=2)
    assert e1.saving_summary([]) == dict(n=0, min=None, q25=None, median=None, q75=None, max=None)


def test_joint_terciles_use_global_axes_and_account_for_all_cells():
    rows = [{"width_to_income": w, "tau_dispersion": t, "saving": (10*w+t)/100}
            for w in (1, 2, 3) for t in (1, 2, 3)]
    result = e1.two_way_table(rows)
    assert len(result["cells"]) == 9
    for cell in result["cells"]:
        assert cell["n"] == 1
        assert cell["median"] == (10*cell["width_tercile"]+cell["tau_tercile"])/100
    assert sum(c["n"] for c in result["cells"]) == len(rows)


def test_empty_or_nonfinite_binning_inputs_are_rejected():
    for values, count in (([],10), ([0,float("nan")],10), ([0,1],0)):
        with pytest.raises(ValueError, match="finite data"):
            e1.quantile_bins(values,count)
