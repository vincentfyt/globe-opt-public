"""Fixed budgets, nested inputs, conditioned boxes and paired E2 inference."""
import json
import random
import numpy as np
import pytest
from experiments import e2_fixed_income as e
from globe_opt.model import Jurisdiction,GlobeProblem


def test_budgets_drawn_first_and_reused_at_every_n_with_fixed_tax_and_s():
    seed=725
    rng=random.Random(seed)
    expected=[rng.uniform(100,120) for _ in range(60)]
    panels,_=e.generate_panels(seed,60)
    assert [p.I_total for p in panels]==expected
    for panel in panels:
        for n in e.NS:
            problem=e.prefix(panel,n)
            assert problem.I_total==panel.I_total
            assert problem.jurisdictions==panel.jurisdictions[:n]
            assert sum(j.I_min for j in problem.jurisdictions)<=problem.I_total<=sum(j.I_max for j in problem.jurisdictions)


def test_seeded_panel_generation_is_deterministic():
    assert e.generate_panels(20260918,20)==e.generate_panels(20260918,20)


def test_bound_conditioning_never_changes_income_or_tax_parameters():
    rows=tuple(Jurisdiction(str(i),.1,13,0,.4,7,9) for i in range(20))
    conditioned,record=e.condition_bounds(rows,110,random.Random(4))
    assert record['lower_redraws']>0
    for a,b in zip(rows,conditioned):
        assert (a.name,a.tau,a.S,a.D,a.phi)==(b.name,b.tau,b.S,b.D,b.phi)
    assert sum(j.I_min for j in conditioned)<=110
    assert sum(j.I_max for j in conditioned[:2])>=110


def test_bound_conditioning_redraws_inadequate_first_two_capacity():
    rows=tuple(Jurisdiction(str(i),.1,0,0,.4,0,10) for i in range(20))
    conditioned,record=e.condition_bounds(rows,110,random.Random(5))
    assert record['upper_redraws']>0
    assert record['lower_redraws']==0
    assert conditioned[2:]==rows[2:]
    assert sum(j.I_max for j in conditioned[:2])>=110


def test_bound_counts_include_entered_zero_and_count_fixed_box_once():
    problem=GlobeProblem((Jurisdiction('fixed',.1,0,0,0,0,0),Jurisdiction('free',.2,0,0,0,0,20)),20)
    assert e.bound_counts(problem,(0,20))=={'at_lower':1,'at_upper':2,'at_either':2}


def test_paired_bootstrap_preserves_known_within_panel_median_increments():
    # Panel heterogeneity is large, but every panel gets the same .02 step.
    # Paired resampling must retain this certainty rather than treating the
    # two sample medians as independent and adding spurious sampling noise.
    base=np.array([0.,.3,.6,.9])
    matrix=np.column_stack((base,base+.02,base+.02))
    boot=e.paired_medians(matrix,500,19)
    records=e.increments(matrix,boot,(2,3,4))
    assert records[0]['median_increment']==pytest.approx(.02)
    assert records[0]['simultaneous95_low']==pytest.approx(.02)
    assert records[0]['simultaneous95_high']==pytest.approx(.02)
    assert records[0]['distinguishable_from_zero'] is True
    assert records[1]['median_increment']==0
    assert records[1]['simultaneous95_low']==records[1]['simultaneous95_high']==0
    assert records[1]['distinguishable_from_zero'] is False


def test_small_end_to_end_run_writes_all_counts_and_enumeration(tmp_path):
    report=e.run(tmp_path,seed=91,panels=2,K=20,bootstrap=100)
    assert report['certificates']['total']==38
    assert report['enumeration']['count']==6
    assert report['enumeration']['objective_disagreements']==0
    assert len(report['curves'])==57
    assert len(report['increments'])==18
    assert [r['count'] for r in report['curves'] if r['group']=='all']==[2]*19
    assert json.loads((tmp_path/'report.json').read_text())['status']=='complete'
