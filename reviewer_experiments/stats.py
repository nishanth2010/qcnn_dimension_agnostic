"""
Aggregate the reviewer experiments: mean +/- SD, 95% CI, Welch's t, Cohen's d,
and LaTeX rows ready to paste into Tables II / III and the text.

Run (any subset):
    python reviewer_experiments/stats.py --exp1 results/exp1_headline \
        --exp2 results/exp2_ablation --exp3 results/exp3_budget \
        --exp4 results/exp4_cnn --exp5 results/exp5_classical_scaling
"""
from __future__ import annotations
import argparse, os
import numpy as np
from scipy import stats
import common as C

METRICS = ["auc", "accuracy", "f1_macro"]


def summarise(vals):
    v = np.asarray(vals, float)
    n = len(v)
    m, sd = v.mean(), (v.std(ddof=1) if n > 1 else 0.0)
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else 0.0
    return dict(n=n, mean=m, sd=sd, ci_lo=m - h, ci_hi=m + h)


def welch(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t, p = stats.ttest_ind(a, b, equal_var=False)
    sp = np.sqrt(((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1)) /
                 (len(a)+len(b)-2))
    return dict(t=float(t), p=float(p), cohen_d=float((a.mean()-b.mean())/sp) if sp > 0 else float("nan"))


def group(recs, key="tag", thr="at_0.5"):
    out = {}
    for r in recs:
        g = out.setdefault(r[key], {m: [] for m in METRICS} | {"params": r.get("params")})
        for m in METRICS:
            g[m].append(r[thr][m])
    return out


def print_table(title, groups, thr_label):
    print(f"\n== {title} ({thr_label}) ==")
    print(f"{'config':18s} {'params':>7s}  {'AUC':>18s}  {'Acc':>18s}  {'F1':>18s}")
    for tag, g in groups.items():
        cells = []
        for m in METRICS:
            s = summarise(g[m]); cells.append(f"{s['mean']:.4f} ± {s['sd']:.4f}")
        print(f"{tag:18s} {str(g['params']):>7s}  " + "  ".join(f"{c:>18s}" for c in cells))


def latex_rows(groups):
    print("\n% LaTeX rows: mean (SD) over seeds")
    for tag, g in groups.items():
        s = [summarise(g[m]) for m in METRICS]
        print(f"{tag} & {g['params']:,} & " + " & ".join(
            f"{x['mean']:.4f} ({x['sd']:.4f})" for x in s) + r" \\")


def main():
    ap = argparse.ArgumentParser()
    for k in ("exp1", "exp2", "exp3", "exp4", "exp5"):
        ap.add_argument(f"--{k}", default=None)
    a = ap.parse_args()
    load = lambda d: C.load_json(os.path.join(d, "runs.json")) if d else []

    e1, e2, e3, e4, e5 = (load(getattr(a, k)) for k in ("exp1", "exp2", "exp3", "exp4", "exp5"))

    # ---------- headline + CNN + classical scaling: one comparison table
    pool = e1 + e4 + e5
    if pool:
        for thr, lab in (("at_0.5", "threshold 0.5"), ("tuned", "validation-tuned threshold")):
            g = group(pool, thr=thr)
            print_table("Headline configurations vs baselines", g, lab)
        latex_rows(group(pool))

        g = group(pool)
        if "cnn" in g:
            for tag in ("disc_mode", "calib_mode", "six_qubit", "diag_scale+lr", "logreg_l1"):
                if tag in g:
                    print(f"\n{tag} vs cnn:")
                    for m in METRICS:
                        w = welch(g[tag][m], g["cnn"][m])
                        d = np.mean(g[tag][m]) - np.mean(g["cnn"][m])
                        print(f"   {m:9s} diff={d:+.4f}  Welch t={w['t']:+.2f} p={w['p']:.3f} d={w['cohen_d']:+.2f}")
        if "calib_mode" in g and "diag_scale+lr" in g:
            print("\ncalib_mode vs diag_scale+lr (is the scaling vector classical work?):")
            for m in METRICS:
                w = welch(g["calib_mode"][m], g["diag_scale+lr"][m])
                print(f"   {m:9s} diff={np.mean(g['calib_mode'][m])-np.mean(g['diag_scale+lr'][m]):+.4f} "
                      f"t={w['t']:+.2f} p={w['p']:.3f} d={w['cohen_d']:+.2f}")
        if "disc_mode" in g:
            s = summarise(g["disc_mode"]["auc"])
            print(f"\nDisc-mode AUC 95% CI: [{s['ci_lo']:.4f}, {s['ci_hi']:.4f}]  "
                  f"(paper single-seed value 0.9202; CNN single value 0.9132)")

    # ---------- ablation
    if e2:
        order = ["frozen", "blocks_only", "scaling_only", "both"]
        g = group(e2); g = {k: g[k] for k in order if k in g}
        print_table("Encoding ablation (Table III)", g, "threshold 0.5")
        gt = group(e2, thr="tuned"); gt = {k: gt[k] for k in order if k in gt}
        print_table("Encoding ablation (Table III)", gt, "tuned threshold")
        latex_rows(g)
        if "blocks_only" in g and "both" in g:
            w = welch(g["blocks_only"]["auc"], g["both"]["auc"])
            print(f"\nblocks_only vs both, AUC: t={w['t']:+.2f} p={w['p']:.3f} d={w['cohen_d']:+.2f}")

    # ---------- budget sweep
    if e3:
        print("\n== Qubit-budget sweep (Fig. 2), mean ± SD over seeds ==")
        bs = sorted({r["budget"] for r in e3})
        print(f"{'q':>3s} {'params':>7s} {'AUC':>18s} {'Acc':>18s} {'F1':>18s}")
        best = None
        for b in bs:
            rs = [r for r in e3 if r["budget"] == b]
            cells = [summarise([r["at_0.5"][m] for r in rs]) for m in METRICS]
            print(f"{b:3d} {rs[0]['params']:7d} " + " ".join(
                f"{c['mean']:.4f} ± {c['sd']:.4f}".rjust(18) for c in cells))
            if best is None or cells[0]["mean"] > best[1]:
                best = (b, cells[0]["mean"])
        print(f"best mean AUC at {best[0]} qubits ({best[1]:.4f})")
        print("% knee test: first b whose mean AUC is within one SD of the best")
        for b in bs:
            rs = [r["at_0.5"]["auc"] for r in e3 if r["budget"] == b]
            s = summarise(rs)
            if s["mean"] + s["sd"] >= best[1]:
                print(f"  knee = {b} qubits"); break


if __name__ == "__main__":
    main()
