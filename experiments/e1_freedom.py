"""E1 budget-reachable widths and observed top-up mechanisms; saved data only.

python -m experiments.e1_freedom --input artifacts/experiments/e1/jurisdictions_instances.csv --jurisdictions artifacts/experiments/e1/jurisdictions.csv
No solves, regression fits or changes to earlier artifacts.
"""
from __future__ import annotations
import argparse
import json
import math
import platform
import scipy
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from experiments.e1_distribution import load_data, saving_summary, decile_table, sha, write_csv

GROUPS = ("both_zero", "positive_baseline_falls", "positive_baseline_rises_total_falls",
          "zero_to_positive_total_falls", "positive_unchanged",
          "positive_baseline_rises_total_not_falling", "zero_to_positive_total_not_falling")
LABELS = {
    "both_zero": "Collected top-up zero at both allocations",
    "positive_baseline_falls": "Positive at baseline; collected top-up falls",
    "positive_baseline_rises_total_falls": "Positive at baseline; collected top-up rises, total tax falls",
    "zero_to_positive_total_falls": "Zero at baseline; positive after optimization, total tax falls",
    "positive_unchanged": "Positive collected top-up unchanged",
    "positive_baseline_rises_total_not_falling": "Positive at baseline; top-up rises, total tax does not fall",
    "zero_to_positive_total_not_falling": "Zero at baseline; positive after optimization, total tax does not fall",
}


def freedom_measures(total, lower, upper):
    """Requested upper-reachability cap, NOT a jointly attainable sum.

    min(U_j, total - sum(other L)) - L_j = min(U_j-L_j, movable).
    The equivalent form avoids subtracting nearly equal upper/lower values.
    It does not apply the additional lower cap induced by other upper bounds.
    """
    if not math.isfinite(total) or total <= 0 or len(lower) != len(upper) or not lower:
        raise ValueError("Positive total and matching nonempty bounds required")
    if not all(math.isfinite(l) and math.isfinite(u) and 0 <= l <= u for l,u in zip(lower,upper,strict=True)):
        raise ValueError("Invalid bounds")
    movable = total - math.fsum(lower)
    if movable < 0 or total > math.fsum(upper):
        raise ValueError("Total outside aggregate bounds")
    return {"movable_income": movable, "slack_share": movable/total,
            "effective_width": math.fsum(min(u-l,movable) for l,u in zip(lower,upper,strict=True))/total}


def topup_group(before, after, tax_before, tax_after, *, tolerance=0):
    if tolerance < 0 or not all(math.isfinite(v) for v in (before,after,tax_before,tax_after,tolerance)):
        raise ValueError("Finite taxes and nonnegative tolerance required")
    if before < 0 or after < 0:
        raise ValueError("Collected top-up cannot be negative")
    before_zero, after_zero = before <= tolerance, after <= tolerance
    total_falls = tax_after < tax_before
    if before_zero and after_zero:
        return "both_zero"
    if before_zero:
        return "zero_to_positive_total_falls" if total_falls else "zero_to_positive_total_not_falling"
    if after < before - tolerance:
        return "positive_baseline_falls"
    if after > before + tolerance:
        return "positive_baseline_rises_total_falls" if total_falls else "positive_baseline_rises_total_not_falling"
    return "positive_unchanged"


def group_distributions(rows, *, tolerance=0):
    groups = {name: [] for name in GROUPS}
    assignments = {}
    for row in rows:
        label = topup_group(row['topup_baseline'],row['topup_optimized'],row['T_baseline'],row['T_optimized'],tolerance=tolerance)
        groups[label].append(row['saving'])
        assignments[str(row['instance'])] = label
    return {name: {"label":LABELS[name],"sample_share":len(values)/len(rows),**saving_summary(values)}
            for name,values in groups.items()}, assignments


def analyze(input_path, jurisdiction_path):
    metadata, rows, excluded, summaries, grouped = load_data(input_path,jurisdiction_path)
    lookup = {int(r['instance']):r for r in summaries}
    for row in rows:
        summary = lookup[row['instance']]
        children = grouped[str(row['instance'])]
        row.update(freedom_measures(float(summary['I_total']),[float(c['I_min']) for c in children],[float(c['I_max']) for c in children]))
        row.update({"topup_baseline":float(summary['collected_top_up_baseline']),
                    "topup_optimized":float(summary['collected_top_up_opt']),
                    "T_baseline":float(summary['T_baseline']),"T_optimized":float(summary['T_opt'])})
        if not math.isclose(math.fsum(float(c['collected_top_up']) for c in children),row['topup_optimized'],rel_tol=1e-9,abs_tol=1e-12):
            raise ValueError("Optimized collected top-up disagrees with jurisdiction CSV")
        row['covered_tax_baseline'] = row['T_baseline']-row['topup_baseline']
        row['covered_tax_optimized'] = row['T_optimized']-row['topup_optimized']
        row['pillartwo_binds'] = row['topup_baseline']>0 or row['topup_optimized']>0
    groups, assignments = group_distributions(rows)
    sensitive_groups, sensitive_assignments = group_distributions(rows,tolerance=1e-12)
    for row in rows:
        row['topup_group'] = assignments[str(row['instance'])]
    binding = [r for r in rows if r['pillartwo_binds']]
    sensitive_binding = [r for r in rows if r['topup_baseline']>1e-12 or r['topup_optimized']>1e-12]
    tables = {"slack_share_all":decile_table(rows,'slack_share'),
              "effective_width_all":decile_table(rows,'effective_width'),
              "slack_share_pillartwo_binds":decile_table(binding,'slack_share') if binding else None,
              "slack_share_pillartwo_binds_tolerance_1e_12":decile_table(sensitive_binding,'slack_share') if sensitive_binding else None}
    widths = [r['width_to_income'] for r in rows]
    correlations = {key:{"pearson_with_width_to_income":float(np.corrcoef(widths,[r[key] for r in rows])[0,1]),
                         "spearman_with_width_to_income":float(spearmanr(widths,[r[key] for r in rows]).statistic)}
                    for key in ('slack_share','effective_width')}
    return {"run_metadata":metadata,"included":len(rows),"excluded_zero_baseline":excluded,
            "analysis_versions":{"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__},
            "input_hashes":{str(p):sha(p) for p in (input_path,jurisdiction_path)},
            "source_hashes":{str(p):sha(p) for p in (Path(__file__),Path(__file__).with_name('e1_distribution.py'))},
            "conventions":{
                "freedom":"movable_income=I_total-sum(I_min); slack_share=movable_income/I_total; effective_width=sum(min(I_max-I_min,movable_income))/I_total, algebraically equal to the requested budget cap",
                "bins":"Same empirical quantiles, tie handling and untrimmed saving fractions as the earlier distribution script; within-sample deciles",
                "monotonicity":"Empirical nondecreasing bin medians, judged without numerical tolerance. Nested-feasible-set optimal-tax monotonicity does not imply monotonic cross-instance saving quantiles; budgets, taxes and baselines differ",
                "binding":"User-selected operational definition: collected top-up strictly positive at either allocation",
                "zero":"Primary results use exact zero and strict comparisons; separate absolute 1e-12 sensitivity in original tax units, not silently applied",
                "interpretation":"Observed collections and covered-tax decomposition, not causal identification of Pillar Two effects. Zero at both endpoints does not exclude changes in incentives at alternative allocations",
                "upper_bounds":"Slack only measures income above lower bounds. Near sum(I_max), upper bounds can pin income despite large slack; the requested effective_width does not incorporate budget-induced increases in attainable lower bounds",
                "effective_width":"Sum of coordinate upper reachability ranges, not simultaneous movable income or feasible-set volume; may exceed one",
            },
            "correlations":correlations,"deciles":tables,"topup_groups":groups,
            "binding_count":len(binding),"nonbinding_count":len(rows)-len(binding),
            "sensitivity":{"absolute_tolerance":1e-12,"groups":sensitive_groups,"binding_count":len(sensitive_binding),
                           "reclassified_instances":[{"instance":int(key),"exact":assignments[key],"sensitivity":value}
                                                     for key,value in sensitive_assignments.items() if assignments[key]!=value]},
            "case_1542":next((r for r in rows if r['instance']==1542),None)}, rows


def render(report):
    lines = ["# E1: reachable widths and top-up groups", "", f"Seed {report['run_metadata']['seed']}; N={report['included']}; zero-baseline exclusions={report['excluded_zero_baseline']}.",
             "", "No new solves or fits. All saving summaries are percentages of baseline total tax.", "",
             "```sh", "python -m experiments.e1_freedom --input artifacts/experiments/e1/jurisdictions_instances.csv --jurisdictions artifacts/experiments/e1/jurisdictions.csv", "```", ""]
    def table(headers, rows):
        lines.append('| '+' | '.join(headers)+' |')
        lines.append('| '+' | '.join('---' for _ in headers)+' |')
        lines.extend('| '+' | '.join(map(str,row))+' |' for row in rows)
        lines.append('')
    def pct(value):
        return 'NA' if value is None else f'{100*value:.3f}'
    lines += ['## Freedom measures and correlations','']
    table(['Measure','Pearson with width/income','Spearman with width/income'],
          [[k,*[f'{v:.6f}' for v in values.values()]] for k,values in report['correlations'].items()])
    for name,t in report['deciles'].items():
        lines += ['## '+name,'']
        if t is None:
            lines += ['No instances.','']
            continue
        table(['Decile','Lower','Upper','N','Min %','Q25 %','Median %','Q75 %','Max %'],
              [[b['decile'],f"{b['lower']:.6f}",f"{b['upper']:.6f}",b['n'],*[pct(b[k]) for k in ('min','q25','median','q75','max')]] for b in t['bins']])
        shift=t['median_shift']
        lines += [f"Nondecreasing medians: {shift['strict_decreases']==0}; adjacent decreases: {shift['strict_decreases']}; peak decile: {shift['peak_decile']}; top-minus-bottom median: {pct(shift['last_minus_first_nonempty'])} pp.",'']
    for heading,groups in [('Exact top-up groups',report['topup_groups']),('Sensitivity: absolute tolerance 1e-12',report['sensitivity']['groups'])]:
        lines += ['## '+heading,'']
        table(['Group','N','Sample %','Min %','Q25 %','Median %','Q75 %','Max %'],
              [[g['label'],g['n'],pct(g['sample_share']),*[pct(g[k]) for k in ('min','q25','median','q75','max')]] for g in groups.values()])
    case=report['case_1542']
    if case:
        lines += ['## Instance 1542 reachability','', f"Width/income={case['width_to_income']:.6f}; movable_income={case['movable_income']:.9f}; slack_share={case['slack_share']:.9f}; effective_width={case['effective_width']:.9f}.",'']
    lines += [f"Binding count: {report['binding_count']} exact; {report['sensitivity']['binding_count']} with sensitivity tolerance.",'',
              'Reclassified IDs: '+str([r['instance'] for r in report['sensitivity']['reclassified_instances']]),'',
              '## Definitions and limits','',*[f'- {k}: {v}' for k,v in report['conventions'].items()],'']
    return '\n'.join(lines)


def write_outputs(report,rows,output_dir):
    output_dir.mkdir(parents=True,exist_ok=True)
    (output_dir/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (output_dir/'report.md').write_text(render(report),encoding='utf-8')
    write_csv(output_dir/'instances.csv',rows)
    write_csv(output_dir/'deciles.csv',[{'sample':name,**b} for name,t in report['deciles'].items() if t for b in t['bins']])
    write_csv(output_dir/'topup_groups.csv',[{'group':name,**g} for name,g in report['topup_groups'].items()])
    print(f"Written {output_dir}; N={report['included']}; binds={report['binding_count']}")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--jurisdictions',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,default=Path('artifacts/experiments/e1/freedom'))
    args=parser.parse_args(argv)
    report,rows=analyze(args.input,args.jurisdictions)
    write_outputs(report,rows,args.output_dir)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
