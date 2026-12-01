"""Fixed-income, matched-panel E2 through the public solver.

python -m experiments.e2_fixed_income --seed 20260918 --panels 200 --bootstrap 10000 --output-dir artifacts/experiments/e2
"""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import platform
import random
import numpy as np
import scipy
from experiments.run_batch import generate_seeded_problem, sample_income_upper, _instance_summary
from experiments.e1_distribution import saving_summary, write_csv, sha
from experiments.e1_freedom import freedom_measures
from experiments.t_min_sweep import tolerance, verify_enumeration, primitive_record
from globe_opt.baseline import evaluate_baseline
from globe_opt.classify import CLASSIFICATION_TOL
from globe_opt.enumeration import solve_enumeration
from globe_opt.model import GlobeProblem
from globe_opt.solver import solve

NS=tuple(range(2,21))
T_MIN=.15
BUDGET_RANGE=(100.,120.)


def condition_bounds(jurisdictions, total, rng):
    """Retain every tax/S draw and the budget; condition only bounding boxes.

    All twenty lower bounds must fit, and the first two upper bounds must
    accommodate total income. Then every prefix is feasible. No income draw
    is rejected; no upper-bound or cure formula is duplicated here.
    """
    rows=list(jurisdictions)
    lower_redraws=upper_redraws=0
    while math.fsum(j.I_min for j in rows)>total:
        lower_redraws+=1
        rows=[replace(j,I_min=rng.uniform(0,8)) for j in rows]
        rows=[replace(j,I_max=sample_income_upper(rng,j,T_MIN)) for j in rows]
        if lower_redraws>10000:
            raise RuntimeError('lower-bound conditioning did not converge')
    while math.fsum(j.I_max for j in rows[:2])<total:
        upper_redraws+=1
        rows[:2]=[replace(j,I_max=sample_income_upper(rng,j,T_MIN)) for j in rows[:2]]
        if upper_redraws>10000:
            raise RuntimeError('first-two capacity conditioning did not converge')
    return tuple(rows),dict(lower_redraws=lower_redraws,upper_redraws=upper_redraws)


def generate_panels(seed, count):
    if count<2:
        raise ValueError('at least two panels required')
    rng=random.Random(seed)
    # Draw the entire budget vector BEFORE any jurisdiction or conditioning
    # draw. This exact vector is used at EVERY n, without income resampling.
    budgets=[rng.uniform(*BUDGET_RANGE) for _ in range(count)]
    panels=[]
    diagnostics=[]
    for panel,total in enumerate(budgets):
        raw=generate_seeded_problem(rng,panel,t_min=T_MIN,sample_qdmtt=True,
                                    sample_zero_s=True,n_min=20,n_max=20)
        rows=list(raw.jurisdictions)
        rng.shuffle(rows)
        rows,record=condition_bounds(rows,total,rng)
        panels.append(GlobeProblem(rows,total,T_MIN))
        diagnostics.append(dict(panel=panel,discarded_generator_budget=raw.I_total,**record))
    return panels,diagnostics


def prefix(panel,n):
    return GlobeProblem(panel.jurisdictions[:n],panel.I_total,panel.t_min)


def bound_counts(problem,allocation):
    low=[abs(x-j.I_min)<=CLASSIFICATION_TOL for j,x in zip(problem.jurisdictions,allocation,strict=True)]
    high=[abs(x-j.I_max)<=CLASSIFICATION_TOL for j,x in zip(problem.jurisdictions,allocation,strict=True)]
    return dict(at_lower=sum(low),at_upper=sum(high),at_either=sum(a or b for a,b in zip(low,high,strict=True)))


def paired_medians(matrix,bootstrap,seed):
    """Resample independent panels, retaining within-panel matching over n."""
    rng=np.random.default_rng(seed)
    boot=np.empty((bootstrap,matrix.shape[1]))
    for start in range(0,bootstrap,500):
        stop=min(start+500,bootstrap)
        indices=rng.integers(0,len(matrix),size=(stop-start,len(matrix)))
        boot[start:stop]=np.median(matrix[indices],axis=1)
    return boot


def increments(matrix,boot,ns):
    med=np.median(matrix,axis=0)
    changes=np.diff(boot,axis=1)
    alpha=.05/(2*(len(ns)-1))
    rows=[]
    for k,(a,b) in enumerate(zip(ns,ns[1:])):
        lo,hi=np.quantile(changes[:,k],[.025,.975])
        family_lo,family_hi=np.quantile(changes[:,k],[alpha,1-alpha])
        rows.append(dict(n_from=a,n_to=b,median_increment=float(med[k+1]-med[k]),
                         ci95_low=float(lo),ci95_high=float(hi),
                         simultaneous95_low=float(family_lo),simultaneous95_high=float(family_hi),
                         distinguishable_from_zero=bool(family_lo>0 or family_hi<0)))
    return rows


def analyze(metadata,rows,audits,diagnostics,bootstrap,seed,allocations):
    matrix=np.array([[next(r['saving'] for r in rows if r['panel']==p and r['n']==n)
                      for n in NS] for p in range(metadata['panels'])],dtype=float)
    if np.isnan(matrix).any():
        # Saving statistics can still be computed, but a paired bootstrap must
        # explicitly handle missing panels; do not silently substitute zeros.
        raise RuntimeError('zero-baseline exclusion prevents complete paired inference')
    boot=paired_medians(matrix,bootstrap,seed+1)
    curve=[]
    for group in ('all','no_qdmtt','has_qdmtt'):
        for col,n in enumerate(NS):
            selected=[r for r in rows if r['n']==n and (group=='all' or (r['n_qdmtt']>0)==(group=='has_qdmtt'))]
            stats=saving_summary([r['saving'] for r in selected if r['saving'] is not None])
            item=dict(group=group,n=n,count=len(selected),**{'saving_'+k:v for k,v in stats.items() if k!='n'})
            for key in ('income_per_jurisdiction','within_panel_opt_income_median','sheltered_share','sheltered_share_opt',
                        'carve_out_intensity','slack_share','effective_width','at_lower','at_upper','at_either','bound_fraction'):
                item[key+'_median']=float(np.median([r[key] for r in selected])) if selected else None
            item['saving_median_upper_bound']=float(np.median([r['saving_upper_bound'] for r in selected])) if selected else None
            item['at_either_mean']=float(np.mean([r['at_either'] for r in selected])) if selected else None
            item['median_ci95_low'],item['median_ci95_high']=(map(float,np.quantile(boot[:,col],[.025,.975])) if group=='all' else (None,None))
            selected_panels={r['panel'] for r in selected}
            item['pooled_optimized_income_median']=float(np.median([r['I_opt'] for r in allocations if r['n']==n and r['panel'] in selected_panels])) if selected else None
            item['sparse_subgroup']=len(selected)<30
            curve.append(item)
    adjacent=increments(matrix,boot,NS)
    # A zero-containing interval is uncertainty, not evidence of equivalence.
    terminal=next((r['n_from'] for k,r in enumerate(adjacent)
                   if all(not a['distinguishable_from_zero'] for a in adjacent[k:])),None)
    return dict(metadata=metadata,status='complete',curves=curve,increments=adjacent,
                first_indistinguishable_transition=next((r['n_from'] for r in adjacent if not r['distinguishable_from_zero']),None),
                terminal_indistinguishable_from_n=terminal,
                zero_baseline_exclusions=sum(r['saving'] is None for r in rows),
                budget_distribution=saving_summary([r['I_total'] for r in rows if r['n']==2]),
                sampling={'lower_conditioned_panels':sum(d['lower_redraws']>0 for d in diagnostics),
                          'upper_conditioned_panels':sum(d['upper_redraws']>0 for d in diagnostics),
                          'lower_redraws':sum(d['lower_redraws'] for d in diagnostics),
                          'upper_redraws':sum(d['upper_redraws'] for d in diagnostics)},
                certificates={'tight':sum(r['objective_certified'] for r in rows),'total':len(rows),
                              'max_gamma':max(r['gamma'] for r in rows),
                              'max_saving_uncertainty':max(r['saving_upper_bound']-r['saving'] for r in rows),
                              'max_overall_median_uncertainty':max(r['saving_median_upper_bound']-r['saving_median'] for r in curve if r['group']=='all'),
                              'routes':dict(Counter(r['solver_route'] for r in rows))},
                enumeration={'selection':'Every panel at n=2,3,4','count':len(audits),
                             'objective_disagreements':sum(not r['enum_objective_agrees'] for r in audits),
                             'allocation_disagreements':sum(r['allocation_differs'] for r in audits),
                             'topup_disagreements':sum(not r['enum_topup_agrees'] for r in audits),
                             'bound_count_disagreements':sum(r['bound_count_differs'] for r in audits),
                             'tied_cases':[r for r in audits if r['enum_objective_agrees'] and r['allocation_differs']]})


def render(report):
    lines=['# E2: fixed-income jurisdiction count','',
           f"Seed {report['metadata']['seed']}; {report['metadata']['panels']} matched panels at each n=2..20; t_min=0.15.",
           'Saving is (derived-baseline T - optimized T) / derived-baseline T, not the marginal tax reduction from adding a jurisdiction. The baseline changes with n.','']
    def table(headers,data):
        lines.append('| '+' | '.join(headers)+' |')
        lines.append('| '+' | '.join('---' for _ in headers)+' |')
        lines.extend('| '+' | '.join(map(str,row))+' |' for row in data)
        lines.append('')
    for group in ('all','no_qdmtt','has_qdmtt'):
        lines+=['## '+group,'']
        table(['n','Count','Q25 saving %','Median %','Q75 %','Income/n median','Pooled optimum income median','Sheltered baseline %','Sheltered optimum %','Median at lower','Median at upper','Mean at either'],
              [[r['n'],r['count'],*[round(100*r[k],3) if r[k] is not None else None for k in ('saving_q25','saving_median','saving_q75')],
                round(r['income_per_jurisdiction_median'],3) if r['count'] else None,
                round(r['pooled_optimized_income_median'],3) if r['count'] else None,
                *[round(100*r[k],3) if r[k] is not None else None for k in ('sheltered_share_median','sheltered_share_opt_median')],
                r['at_lower_median'],r['at_upper_median'],r['at_either_mean']] for r in report['curves'] if r['group']==group])
    lines+=['## Adjacent median increments','',
            f"Paired panel bootstrap, {report['metadata']['bootstrap']} resamples. The decision uses a 95% Bonferroni family interval across all 18 transitions. An interval including zero is failure to distinguish, not proof of a zero increment. Pointwise intervals are also retained in increments.csv.",'']
    table(['From n','To n','Increment pp','Simultaneous low pp','High pp','Distinguishable'],
          [[r['n_from'],r['n_to'],*[round(100*r[k],3) for k in ('median_increment','simultaneous95_low','simultaneous95_high')],r['distinguishable_from_zero']] for r in report['increments']])
    lines+=['## Sampling and interpretation','',
            'Budgets are drawn first from Uniform(100,120), once per panel, and the identical budget vector is reused at every n. Each panel draws 20 jurisdictions from the extended generator and shuffles them, retaining the same tax/S parameters in all prefixes. The generator\'s original budget is discarded. Only bounds are redrawn when needed: all 20 lower bounds must fit the fixed income, and the first two upper bounds must accommodate it. Income is never rejected or redrawn.','',
            'This is a conditional box design, not the earlier unconditional n-specific sample. The original offset mixture (zero on half the panels; one or two on the other half) is drawn at n=20 and randomly ordered; hence the per-entry tax/S mixture is independent of prefix length. The first two capacity draws are conditioned and positive lower commitments accumulate as n grows. The feasible sets are consequently not nested by setting new income to zero.','',
            'As fixed income is spread across more jurisdictions, the same S law shelters more of the baseline. The tables report both baseline and optimum sheltering, as well as bounds, slack share and effective width in curves.csv. This single design cannot separate exhausted low-tax capacity from increased sheltering or accumulating lower commitments. It does not establish a capacity-saturation mechanism.','',
            'QDMTT membership changes as a panel grows. The two subgroup curves are conditional descriptions, not fixed matched subpanels or causal QDMTT effects. Subgroup counts below 30 are flagged sparse; no stable tail median is claimed for them.','',
            'Bound counts describe the returned optimum. Equal-cost allocations can have different bound counts and collected top-up; see the enumeration audit.','']
    for key in ('budget_distribution','sampling','certificates','enumeration'):
        lines+=['## '+key,'','```json',json.dumps(report[key],indent=2),'```','']
    return '\n'.join(lines)+'\n'


def run(output,seed=20260918,panels=200,K=20,bootstrap=10000):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    bases,diagnostics=generate_panels(seed,panels)
    metadata=dict(seed=seed,panels=panels,n=list(NS),t_min=T_MIN,K=K,bootstrap=bootstrap,
                  bootstrap_seed=seed+1,budget_uniform=list(BUDGET_RANGE),generator_version='e2-fixed-income-panels-v1',
                  python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                  source_hashes={str(p):sha(p) for p in [Path(__file__),Path('experiments/run_batch.py'),
                    Path('experiments/t_min_sweep.py'),Path('experiments/e1_distribution.py'),Path('experiments/e1_freedom.py'),*Path('globe_opt').glob('*.py')]})
    (output/'inputs.json').write_text(json.dumps(dict(metadata=metadata,conditioning=diagnostics,
                    panels=[primitive_record(p,i) for i,p in enumerate(bases)]),indent=2)+'\n',encoding='utf-8')
    rows=[]
    allocations=[]
    audits=[]
    for i,base in enumerate(bases):
        for n in NS:
            problem=prefix(base,n)
            result=solve(problem,K=K)
            baseline=evaluate_baseline(problem)
            if abs(math.fsum(result.allocation)-problem.I_total)>1e-6*max(1,problem.I_total):
                raise RuntimeError('allocation budget mismatch')
            if any(x<j.I_min-1e-6 or x>j.I_max+1e-6 for x,j in zip(result.allocation,problem.jurisdictions,strict=True)):
                raise RuntimeError('allocation outside bounds')
            bounds=bound_counts(problem,result.allocation)
            row=dict(panel=i,**_instance_summary(problem,result,baseline),**bounds,
                     **freedom_measures(problem.I_total,[j.I_min for j in problem.jurisdictions],[j.I_max for j in problem.jurisdictions]),
                     saving_upper_bound=(baseline.total-result.lower)/baseline.total if baseline.total else None,
                     income_per_jurisdiction=problem.I_total/n,within_panel_opt_income_median=float(np.median(result.allocation)),
                     sheltered_share_opt=math.fsum(min(j.S,x) for j,x in zip(problem.jurisdictions,result.allocation,strict=True))/problem.I_total,
                     bound_fraction=bounds['at_either']/n,objective_certified=result.gamma<=tolerance(result.achieved,result.lower))
            rows.append(row)
            for j,b,x in zip(problem.jurisdictions,baseline.reports,result.allocation,strict=True):
                allocations.append(dict(panel=i,n=n,jurisdiction=j.name,I_baseline=b.I,I_opt=x))
            if n<=4:
                ref=solve_enumeration(problem)
                audit=dict(panel=i,n=n,**verify_enumeration(result,ref),
                    allocation_differs=any(abs(a-b)>1e-6*max(1,j.I_max-j.I_min) for j,a,b in zip(problem.jurisdictions,result.allocation,ref.allocation,strict=True)),
                    bound_count_differs=bounds!=bound_counts(problem,ref.allocation),
                    public_bounds=bounds,enum_bounds=bound_counts(problem,ref.allocation),
                    public_allocation=list(result.allocation),enum_allocation=list(ref.allocation))
                audits.append(audit)
        if (i+1)%20==0:
            print(f'{i+1}/{panels} panels; {len(rows)} solves; {len(audits)} enumeration audits',flush=True)
    write_csv(output/'instances.csv',rows)
    write_csv(output/'allocations.csv',allocations)
    (output/'enumeration.json').write_text(json.dumps(audits,indent=2)+'\n',encoding='utf-8')
    report=analyze(metadata,rows,audits,diagnostics,bootstrap,seed,allocations)
    write_csv(output/'curves.csv',report['curves'])
    write_csv(output/'increments.csv',report['increments'])
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    (output/'report.md').write_text(render(report),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('zero_baseline_exclusions','first_indistinguishable_transition','terminal_indistinguishable_from_n','certificates')},indent=2))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=20260918)
    parser.add_argument('--panels',type=int,default=200)
    parser.add_argument('--K',type=int,default=20)
    parser.add_argument('--bootstrap',type=int,default=10000)
    parser.add_argument('--output-dir',type=Path,default=Path('artifacts/experiments/e2'))
    args=parser.parse_args()
    run(args.output_dir,args.seed,args.panels,args.K,args.bootstrap)


if __name__=='__main__':
    main()
