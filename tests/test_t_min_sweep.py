"""Fixed-instance sweep protocol, event definitions and mandatory stop guard."""
from types import SimpleNamespace
import json
import random
import pytest
from experiments import t_min_sweep as sweep
from globe_opt.baseline import evaluate_baseline
from globe_opt.model import GlobeProblem,Jurisdiction
from globe_opt.routing import R_CONVEX_LINEAR


def test_rates_reuse_boxes_total_and_parameters():
    base=sweep.generate_seeded_problem(random.Random(20260916),1,n_min=3,n_max=3,
                                       sample_qdmtt=True,sample_zero_s=True)
    for rate in sweep.RATES:
        problem=sweep.rate_problem(base,rate)
        assert problem.jurisdictions is base.jurisdictions
        assert problem.I_total==base.I_total
        assert problem.t_min==rate


def test_event_distinguishes_any_fall_from_both_directions():
    falling=sweep.sequence_flags([5,4,3,2,1])
    assert falling['any_decrease'] is True
    assert falling['both_rises_and_falls'] is False
    mixed=sweep.sequence_flags([1,2,1,2,3])
    assert mixed['both_rises_and_falls'] is True
    assert mixed['fall_steps']==[1]
    assert mixed['rise_steps']==[0,2,3]
    assert sweep.sequence_flags([1,1-1e-12,1,1,1])['any_decrease'] is False


def test_total_tax_guard_never_uses_approximation_gap():
    with pytest.raises(sweep.ExperimentViolation,match='solver_bug_total_tax_decrease'):
        sweep.tax_monotonicity(10,9.99)
    assert sweep.tax_monotonicity(10,10+1e-12)>0


def test_enumeration_audit_distinguishes_approximation_from_agreement():
    result=SimpleNamespace(achieved=10.01,lower=9.99,evaluation=SimpleNamespace(collected_top_up_total=2))
    reference=SimpleNamespace(achieved=10,evaluation=SimpleNamespace(collected_top_up_total=1))
    report=sweep.verify_enumeration(result,reference)
    assert report['enum_objective_agrees'] is False
    assert report['enum_topup_agrees'] is False
    result.lower=10.005
    with pytest.raises(sweep.ExperimentViolation,match='solver_certificate'):
        sweep.verify_enumeration(result,reference)


def test_sweep_aborts_on_first_decrease_and_saves_evidence(tmp_path,monkeypatch):
    calls=[]
    def fake_solve(problem,**kwargs):
        calls.append(problem.t_min)
        evaluation=evaluate_baseline(problem)
        total=10 if len(calls)==1 else 9
        return SimpleNamespace(achieved=total,lower=total,gamma=0,eps_sum=0,
                               routes=(R_CONVEX_LINEAR,)*len(problem.jurisdictions),
                               allocation=tuple(r.I for r in evaluation.reports),
                               evaluation=SimpleNamespace(total=total,C_total=total,collected_top_up_total=0,reports=evaluation.reports))
    monkeypatch.setattr(sweep,'solve',fake_solve)
    assert sweep.main(['--instances','2','--n-min','5','--n-max','5','--output-dir',str(tmp_path)])==2
    assert calls==[.15,.175]
    bug=json.loads((tmp_path/'bug.json').read_text())
    assert bug['kind']=='solver_bug_total_tax_decrease'
    assert bug['completed_instances']==0
    assert bug['attempted_solution']['T']==9
    assert not (tmp_path/'report.json').exists()
