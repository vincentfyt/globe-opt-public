"""Write the Section 4 LaTeX tables for E3 (CbCR) from data/taxplorer/e3/report.json.

Tables only (no prose): numerical quality, falsification verdicts, H1a descriptive
counts and the location comparison. Every number is read from report.json; the
file's SHA-256 is written into the generated .tex header.

Run:  python scripts/e3_latex_tables.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from e3_analyze import NULL_DRAWS

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "data" / "taxplorer" / "e3" / "report.json"
EXPLORATORY = ROOT / "data" / "taxplorer" / "e3" / "exploratory_other_source.json"
OUT = ROOT / "pillar_2_version_2" / "e3_cbcr_tables.tex"


def n(x: int) -> str:
    return f"{x:,}".replace(",", "{,}")


def pct(num: int, den: int) -> str:
    return f"{n(num)}/{n(den)} ({100 * num / den:.1f}\\%)" if den else "--"


def flag_totals(flags: dict) -> dict:
    tot = {"band": 0, "exact": 0, "excess": 0.0}
    for f in flags.values():
        tot["band"] += f.get("rmin_band_fail", 0) + f.get("rmax_band_fail", 0)
        tot["exact"] += f.get("rmin_exact_T_fail", 0) + f.get("rmax_exact_T_fail", 0)
        tot["excess"] = max(tot["excess"], f.get("max_exact_T_excess", 0.0))
    return tot


def sci(x: float) -> str:
    if x == 0:
        return "0"
    m, e = f"{x:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def table_quality(r: dict) -> str:
    cols = [(v, K) for v in ("main", "c2") for K in ("K20", "K80")]
    a = {v: r[v] for v in ("main", "c2")}
    ft = {(v, K): flag_totals(a[v]["flags"][K]) for v, K in cols}
    rows = [
        ("Instances", [n(a[v]["n_instances"][K]) for v, K in cols]),
        ("Stage-1 solver errors", [n(a[v]["invariant"][K]["stage1_errors"]) for v, K in cols]),
        ("Invariant violations (certificate criterion)", [n(a[v]["invariant"][K]["bug_pairs"]) for v, K in cols]),
        ("Approximation-noise pairs", [n(a[v]["invariant"][K]["noise_pairs"]) for v, K in cols]),
        ("Instances excluded", [n(len(a[v]["excluded_instances"])) for v, K in cols]),
        ("Drop evaluations skipped (missing solution)", [n(a[v]["drops_skipped_missing"][K]) for v, K in cols]),
        ("Stage-2 band-audit flags", [n(ft[c]["band"]) for c in cols]),
        ("Stage-2 exact-$T$ flags", [n(ft[c]["exact"]) for c in cols]),
        ("Largest exact-$T$ excess (EUR m)", [sci(ft[c]["excess"]) for c in cols]),
    ]
    body = "\n".join(f"{label} & " + " & ".join(vals) + r" \\" for label, vals in rows)
    return rf"""\begin{{table}}[htbp]
\centering
\caption{{E3 (CbCR): numerical quality of the minimum-rate sweep. 191 instances, 121 grid points
($t_{{\min}} = 0.05, 0.0525, \dots, 0.35$). Flags count grid points $\times$ stage-2 solutions
($R_{{\min}}$ and $R_{{\max}}$); flagged solves are reported, not excluded.}}
\label{{tab:e3-quality}}
\small
\begin{{tabular}}{{@{{}}lrrrr@{{}}}}
\toprule
 & \multicolumn{{2}}{{c}}{{Main}} & \multicolumn{{2}}{{c}}{{C2}} \\
\cmidrule(lr){{2-3}}\cmidrule(l){{4-5}}
 & $K=20$ & $K=80$ & $K=20$ & $K=80$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def table_falsification(r: dict) -> str:
    m, c = r["main"], r["c2"]
    f = r["falsification"]
    inst = lambda a: len({d["instance"] for d in a["drops"] if d["robust"]})
    cat = lambda a, k: a["robust_by_category"].get(k, 0)
    agree = lambda a: sum(d["K80_agrees"] for d in a["drops"] if d["robust"])
    ident = sum(r["c2_vs_main"]["per_instance"].values())
    tot = len(r["c2_vs_main"]["per_instance"])
    verdict = lambda b: "met" if b else "not met"
    return rf"""\begin{{table}}[htbp]
\centering
\caption{{E3 (CbCR): robust drops, H1b attribution and the preregistered falsification conditions.
A drop is robust when it occurs under both $K=20$ and $K=80$; K-sensitive drops are listed separately
and enter neither the attribution nor the falsification judgement.}}
\label{{tab:e3-falsification}}
\begin{{tabular}}{{@{{}}lrr@{{}}}}
\toprule
 & Main & C2 \\
\midrule
\multicolumn{{3}}{{@{{}}l}}{{\emph{{Drops}}}} \\
Robust drops & {n(m["robust_drop_count"])} & {n(c["robust_drop_count"])} \\
Instances with $\ge 1$ robust drop & {n(inst(m))} & {n(inst(c))} \\
K-sensitive drops & {n(m["k_sensitive_count"])} & {n(c["k_sensitive_count"])} \\
\multicolumn{{3}}{{@{{}}l}}{{\emph{{Attribution of robust drops ($K=20$ pair)}}}} \\
Support H1b & {n(cat(m, "support"))} & {n(cat(c, "support"))} \\
Same cell (indistinguishable) & {n(cat(m, "same_cell"))} & {n(cat(c, "same_cell"))} \\
Non-H1 exit & {n(cat(m, "non_h1_exit"))} & {n(cat(c, "non_h1_exit"))} \\
Other source & {n(cat(m, "other_source"))} & {n(cat(c, "other_source"))} \\
Same category under $K=80$ & {pct(agree(m), m["robust_drop_count"])} & {pct(agree(c), c["robust_drop_count"])} \\
Share supporting H1b & {pct(cat(m, "support"), m["support_share_denominator"])} & {pct(cat(c, "support"), c["support_share_denominator"])} \\
\midrule
\multicolumn{{3}}{{@{{}}l}}{{\emph{{Falsification conditions}}}} \\
1.\ No robust drops in Main and C2 & \multicolumn{{2}}{{r}}{{{verdict(f["1_no_robust_drops_main_and_c2"])}}} \\
2.\ Share supporting H1b $< 50\%$ (Main) & \multicolumn{{2}}{{r}}{{{verdict(f["2_support_share_below_50pct_main"])}}} \\
3.\ C2 identical to Main ({n(ident)} of {n(tot)} instances identical) & \multicolumn{{2}}{{r}}{{{verdict(f["3_c2_identical_to_main"])}}} \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def table_h1a(r: dict) -> str:
    def dpos(a):
        s = a["h1a_dpos_summary"]
        ev, st, cl = s["evaluated"], s["by_status"], s["classified"]
        return [n(s["jurisdictions"]), n(st.get("t*_outside_window", 0)), n(st.get("boundary_I_max<=max(D,S)", 0)),
                n(ev), pct(s["left_cured"], ev), pct(s["right_at_upper"], ev), pct(s["both"], ev),
                n(s["left_cured"] - s["both"]), n(s["right_at_upper"] - s["both"]), n(s["neither"]),
                n(s["both_isolated"]), n(cl.get("identified", 0)), n(cl.get("not_identified", 0)),
                n(cl.get("not_classified(not isolated)", 0))]

    def d0(a):
        s = a["h1a_d0_summary"]
        cl = s["classified"]
        return [n(s["groups"]), n(s["members_total"]), pct(s["members_above_S"], s["members_total"]),
                pct(s["precondition_all_members"], s["evaluated"]), n(cl.get("identified", 0)),
                n(cl.get("not_identified", 0)), n(cl.get("not_classified", 0))]

    lab_pos = ["Jurisdictions with $D_j>0$", "\\quad $t_j^*$ outside $[0.055, 0.345]$",
               "\\quad boundary case $I_j^{\\max} \\le \\max(D_j, S_j)$", "Evaluable",
               "\\quad left cured", "\\quad right at $I_j^{\\max}$", "\\quad both preconditions",
               "\\quad left cured only", "\\quad right at $I_j^{\\max}$ only", "\\quad neither",
               "Both preconditions and isolated", "\\quad pattern identified", "\\quad pattern not identified",
               "Both preconditions, not isolated (unclassified)"]
    lab_0 = ["Activation groups (distinct $\\hat\\tau$ per instance)", "\\quad member jurisdictions",
             "\\quad members with $I_j > S_j$ at $\\hat\\tau \\pm \\Delta$", "Groups meeting the precondition",
             "\\quad pattern identified", "\\quad pattern not identified", "\\quad unclassified (not isolated)"]
    m_pos, c_pos, m0, c0 = dpos(r["main"]), dpos(r["c2"]), d0(r["main"]), d0(r["c2"])
    rows = "\n".join(f"{l} & {a} & {b} \\\\" for l, a, b in zip(lab_pos, m_pos, c_pos))
    rows0 = "\n".join(f"{l} & {a} & {b} \\\\" for l, a, b in zip(lab_0, m0, c0))
    return rf"""\begin{{table}}[htbp]
\centering
\caption{{E3 (CbCR): H1a descriptive counts (no falsification threshold). Preconditions are read from the
stage-1 allocation; the slope pattern requires $s^+ - s^- \ge 0.5\,\phi_j(I_j^{{\max}} - S_j)$ on both $R_{{\min}}$ and
$R_{{\max}}$ ($K=20$). Shares give numerator/denominator.}}
\label{{tab:e3-h1a}}
\begin{{tabular}}{{@{{}}lrr@{{}}}}
\toprule
 & Main & C2 \\
\midrule
\multicolumn{{3}}{{@{{}}l}}{{\emph{{Activation at $t_j^* = \rho_j(I_j^{{\max}})$, $D_j > 0$}}}} \\
{rows}
\midrule
\multicolumn{{3}}{{@{{}}l}}{{\emph{{Activation at $t = \hat\tau_j$, $D_j = 0$}}}} \\
{rows0}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def table_location(r: dict) -> str:
    names = [("tstar", "$t_j^*$ ($D_j>0$, $I_j^{\\max}>S_j$)"), ("tau", "$\\hat\\tau_j$ ($D_j=0$, $I_j^{\\max}>S_j$)"),
             ("union", "Union")]
    rows = []
    for v, vl in (("main", "Main"), ("c2", "C2")):
        for i, (k, kl) in enumerate(names):
            L = r[v]["location"][k]
            first = vl if i == 0 else ""
            expected = f"{L['expected_hits']:,.1f}".replace(",", "{,}")
            rows.append(f"{first} & {kl} & {n(L['events'])} & {n(L['observed_hits'])} & "
                        f"{expected} & {n(L['null_p95'])} & "
                        f"{n(round(L['share_null_ge_observed'] * NULL_DRAWS))} \\\\")
        if v == "main":
            rows.append("\\midrule")
    body = "\n".join(rows)
    return rf"""\begin{{table}}[htbp]
\centering
\caption{{E3 (CbCR): location of kinks in $R$ relative to parameter points (descriptive). A kink is a grid point
at which the second difference of both $R_{{\min}}$ and $R_{{\max}}$ exceeds the numerical tolerance ($K=20$), so
pronounced smooth curvature can also register. A kink is near a point $p$ when $|t_m - p| \le h = 0.005$. The
null draws each kink independently with its instance's coverage $c_i(h)$ (10{{,}}000 draws); correlation between
adjacent kinks is not modelled. The last column counts the null draws, of 10{{,}}000, that reach the observed
number.}}
\label{{tab:e3-location}}
\small
\begin{{tabular}}{{@{{}}llrrrrr@{{}}}}
\toprule
 & Parameter points & Kinks & Near a point & Null mean & Null 95th pct. & Draws $\ge$ obs. \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def quantile(xs: list[float], p: float) -> float:
    """Same order statistic as scripts/e3_exploratory_other_source.py."""
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]


def fmt(x: float) -> str:
    if x == 0:
        return "0"
    if abs(x) >= 1000:
        return f"{x:,.0f}".replace(",", "{,}")
    if abs(x) >= 10:
        return f"{x:.1f}"
    if abs(x) >= 0.01:
        return f"{x:.3f}"
    return sci(x)


def table_exploratory(r: dict, x: dict) -> str:
    cols = [(v, K) for v in ("main", "c2") for K in ("K20", "K80")]
    recs = {v: x[v]["records"] for v in ("main", "c2")}
    is_a = lambda rec: rec["class"] == "a_suspected_rule_artefact"
    sub = {(v, c): [rec for rec in recs[v] if is_a(rec) == (c == "a")] for v in ("main", "c2") for c in ("a", "b")}

    def span(vals):  # one value per variant, spanning its two K columns
        return " & ".join(f"\\multicolumn{{2}}{{c}}{{{val}}}" for val in vals)

    def stat(c, field, p):
        return " & ".join(fmt(quantile([rec[K][field] for rec in sub[(v, c)]], p)) for v, K in cols)

    def q_row(c, field, p):
        return " & ".join(fmt(quantile([rec[K][field] for rec in sub[(v, c)]], p)) for v, K in cols)

    def block(c, field):
        return (f"({c}) median & {q_row(c, field, .5)} \\\\\n"
                f"\\quad P25 & {q_row(c, field, .25)} \\\\\n"
                f"\\quad P75 & {q_row(c, field, .75)} \\\\")

    n_os = {v: x[v]["summary"]["n_other_source_robust_drops"] for v in ("main", "c2")}
    na = {v: len(sub[(v, "a")]) for v in ("main", "c2")}
    nb = {v: len(sub[(v, "b")]) for v in ("main", "c2")}
    elig = {v: sum(rec["K20"]["stage1_retreat_eligible"] for rec in sub[(v, "a")]) for v in ("main", "c2")}
    same = {v: sum(rec["K20"]["closest_name"] in rec["K20"]["stage1_retreat_names"] for rec in sub[(v, "a")])
            for v in ("main", "c2")}
    support = {v: r[v]["robust_by_category"].get("support", 0) for v in ("main", "c2")}
    denom = {v: r[v]["support_share_denominator"] for v in ("main", "c2")}
    relax = {(v, K): x[v]["summary"][K]["Q3_relaxed_categories"] for v, K in cols}
    rel_row = lambda cat: " & ".join(n(relax[c].get(cat, 0)) for c in cols)
    return rf"""\begin{{table}}[htbp]
\centering
\caption{{E3 (CbCR), \textbf{{post hoc exploratory analysis}} (not a preregistered test): robust drops attributed to
``other source''. Class (a): the $R_{{\max}}$ solution at $t_{{k+1}}$ is off the lower bound, but in the stage-1
allocations some jurisdiction moves from above $I_j^{{\min}}$ to $I_j^{{\min}}$ (within $\mathrm{{tol}}_I$), i.e.\ a suspected
artefact of the attribution rule; class (b): neither moves to the lower bound. The preregistered attribution,
falsification judgement and support share in Table~\ref{{tab:e3-falsification}} are unchanged.}}
\label{{tab:e3-exploratory}}
\small
\begin{{tabular}}{{@{{}}lrrrr@{{}}}}
\toprule
 & \multicolumn{{2}}{{c}}{{Main}} & \multicolumn{{2}}{{c}}{{C2}} \\
\cmidrule(lr){{2-3}}\cmidrule(l){{4-5}}
 & $K=20$ & $K=80$ & $K=20$ & $K=80$ \\
\midrule
\multicolumn{{5}}{{@{{}}l}}{{\emph{{Classification (stage-1 allocations; same under both $K$)}}}} \\
Robust drops attributed to ``other source'' & {span([n(n_os["main"]), n(n_os["c2"])])} \\
(a) suspected rule artefact & {span([pct(na["main"], n_os["main"]), pct(na["c2"], n_os["c2"])])} \\
\quad retreating jurisdiction H1b-eligible & {span([pct(elig["main"], na["main"]), pct(elig["c2"], na["c2"])])} \\
\quad off-bound $R_{{\max}}$ mover is that jurisdiction & {span([pct(same["main"], na["main"]), pct(same["c2"], na["c2"])])} \\
(b) other source in substance & {span([pct(nb["main"], n_os["main"]), pct(nb["c2"], n_os["c2"])])} \\
\midrule
\multicolumn{{5}}{{@{{}}l}}{{\emph{{Distance to $I_j^{{\min}}$, closest downward mover in the $R_{{\max}}$ solution (EUR m)}}}} \\
{block("a", "closest_distance")}
{block("b", "closest_distance")}
\multicolumn{{5}}{{@{{}}l}}{{\emph{{Distance\,/\,$\varepsilon_{{k+1}}$}}}} \\
{block("a", "ratio")}
{block("b", "ratio")}
\midrule
\multicolumn{{5}}{{@{{}}l}}{{\emph{{Re-attribution with $\mathrm{{tol}}_I' = 10\,\varepsilon_{{k+1}}$}}}} \\
Support H1b & {rel_row("support")} \\
Non-H1 exit & {rel_row("non_h1_exit")} \\
Other source & {rel_row("other_source")} \\
\midrule
\multicolumn{{5}}{{@{{}}l}}{{\emph{{Share supporting H1b}}}} \\
Hypothetical: (a) counted as support &{span([pct(support["main"] + na["main"], denom["main"]), pct(support["c2"] + na["c2"], denom["c2"])])} \\
Preregistered share (unchanged) & {span([pct(support["main"], denom["main"]), pct(support["c2"], denom["c2"])])} \\
\bottomrule
\end{{tabular}}

\smallskip
\begin{{minipage}}{{\linewidth}}\footnotesize
\emph{{Notes.}} Post hoc: the classification and every quantity in this table were defined after the
confirmatory results were seen (preregistration \S10) and do not enter the falsification judgement. The
hypothetical share crosses the preregistered 50\% threshold for Main; it is reported only to show that the
attribution rule is sensitive to the stage-2 band and is \emph{{not}} used to revise the preregistered result
({pct(support["main"], denom["main"])}, falsification condition~2 met). Distances are income (model units) and
$\varepsilon_{{k+1}}$ is a tax-amount band, so the ratio is heuristic and the $10\,\varepsilon$ relaxation is not a
diagnostic: it does not recover the canonical two-jurisdiction H1b example of the preregistration (\S4.3), and
re-attributions of class (b) drops under $K=20$ do not persist under $K=80$.
\end{{minipage}}
\end{{table}}
"""


def main() -> None:
    raw = REPORT.read_bytes()
    r = json.loads(raw)
    sha = hashlib.sha256(raw).hexdigest()
    raw_x = EXPLORATORY.read_bytes()
    x = json.loads(raw_x)
    sha_x = hashlib.sha256(raw_x).hexdigest()
    header = (f"% E3 (CbCR) Section 4 tables, generated by scripts/e3_latex_tables.py\n"
              f"% Source: data/taxplorer/e3/report.json  SHA-256 {sha}\n"
              f"% Post hoc exploratory table source: data/taxplorer/e3/exploratory_other_source.json  SHA-256 {sha_x}\n"
              f"% Preregistration commit: {r['preregistration_commit']}\n\n")
    OUT.write_text(header + "\n".join([table_quality(r), table_falsification(r), table_h1a(r), table_location(r),
                                       "% ---- POST HOC EXPLORATORY ANALYSIS (not a preregistered test) ----\n"
                                       + table_exploratory(r, x)]),
                   encoding="utf-8")
    print(f"wrote {OUT} (report SHA-256 {sha}; exploratory SHA-256 {sha_x})")


if __name__ == "__main__":
    main()
