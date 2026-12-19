"""
Round 2 analysis: new curricula, more seeds and multi-lap lap times
===================================================================
  python analyze_round2.py            reads project_results/, writes project_results/figures_round2
  python analyze_round2.py --quick

Each seed is one sample. For every metric, each seed's value is its mean over
the test tracks, and conditions are compared with a two-sided permutation test
on the difference in means (seeds shuffled between the two conditions). The
p-values are Holm-corrected within each metric, over all comparisons listed in
COMPARISONS. The table also gives a 95% bootstrap interval for the difference.

Metrics
  clean_finish     share of the 1000 single-lap test tracks finished without a wall contact
  flying_lap_s     mean time of laps 2 and 3 on the 500 looping test tracks (no standing start)
  clean_flying     share of looping tracks where laps 2 and 3 had no wall contact
  training_clean   mean clean finish rate on the validation tracks over all of training
                   (higher = learned sooner)
"""
import argparse
import csv
import glob
import os

import numpy as np

import analyze as A

MAIN = ["full", "curriculum", "curriculum_hardfirst", "tight6", "hardest6",
        "curriculum_length", "length4", "length8", "length16"]
COMPARISONS = [("curriculum_hardfirst", "full"), ("curriculum_hardfirst", "curriculum"),
               ("curriculum_hardfirst", "tight6"), ("curriculum", "full"),
               ("tight6", "full"), ("hardest6", "full"),
               ("curriculum_length", "full"), ("curriculum_length", "length4"),
               ("length4", "full")]
METRICS = [("clean_finish", "Clean finish rate (single lap)", 1),
           ("flying_lap_s", "Flying lap time (s)", -1),
           ("clean_flying", "Clean flying laps", 1),
           ("training_clean", "Mean clean rate during training", 1)]


def per_seed(folder):
    """{condition: {metric: array over seeds}} plus curriculum stage steps."""
    runs = A.load(folder)
    out = {}
    for n, R in runs.items():
        m = {k: [] for k, _, _ in METRICS}
        m["stage_steps"], m["seed"] = [], []
        for d in R:
            seed = int(d["seed"])
            lp = os.path.join(folder, "loops", f"{n}_seed{seed}.npz")
            m["seed"].append(seed)
            m["clean_finish"].append(A.clean(d).mean())
            m["training_clean"].append(d["curve_clean"].mean())
            m["stage_steps"].append(d["stage_steps"])
            if os.path.exists(lp):
                L = np.load(lp)
                ok = L["loop_laps_done"] >= L["loop_lap_times"].shape[1]
                fly = L["loop_lap_times"][:, 1:]
                m["flying_lap_s"].append(fly[ok].mean() if ok.any() else np.nan)
                m["clean_flying"].append((ok & (L["loop_lap_contacts"][:, 1:].sum(1) == 0)).mean())
            else:
                m["flying_lap_s"].append(np.nan)
                m["clean_flying"].append(np.nan)
        out[n] = {k: (np.array(v) if k != "stage_steps" else v) for k, v in m.items()}
        out[n]["curves"] = runs[n]
    return out


def perm_test(a, b, rng, n=20000):
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan, np.nan, np.nan
    diff = a.mean() - b.mean()
    pooled = np.r_[a, b]
    idx = np.argsort(rng.random((n, len(pooled))), 1)
    P = pooled[idx]
    d = P[:, :len(a)].mean(1) - P[:, len(a):].mean(1)
    p = (np.sum(np.abs(d) >= abs(diff) - 1e-12) + 1) / (n + 1)
    boot = (rng.choice(a, (4000, len(a))).mean(1) - rng.choice(b, (4000, len(b))).mean(1))
    return diff, np.percentile(boot, 2.5), np.percentile(boot, 97.5), p


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(np.nan_to_num(ps, nan=2))
    adj = np.full(len(ps), np.nan)
    run = 0.0
    m = np.sum(~np.isnan(ps))
    for rank, i in enumerate(order):
        if np.isnan(ps[i]):
            continue
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    folder = "project_results" + ("_quick" if args.quick else "")
    figs = os.path.join(folder, "figures_round2")
    os.makedirs(figs, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    S = per_seed(folder)
    names = [n for n in MAIN if n in S] + sorted(n for n in S if n not in MAIN)
    cols = dict(zip(names, plt.cm.tab20(np.linspace(0, 1, max(len(names), 2)))))

    # ---- summary ----
    rows = []
    for n in names:
        row = {"condition": n, "seeds": len(S[n]["seed"]),
               "seeds_with_lap_test": int(np.sum(~np.isnan(S[n]["flying_lap_s"])))}
        for k, _, _ in METRICS:
            m, lo, hi = A.iqm_ci(S[n][k], rng)
            dig = 2 if k == "flying_lap_s" else 3
            row[k], row[k + "_lo"], row[k + "_hi"] = (round(v, dig) for v in (m, lo, hi))
        st = [A.steps_to(d, "curve_clean", 0.5) for d in S[n]["curves"]]
        ok = np.isfinite(st)
        row["median_steps_to_0.5"] = (int(np.median(np.where(ok, st, np.inf)))
                                      if ok.sum() * 2 > len(st) else "not reached")
        if n.startswith("curriculum"):
            last = [s[-1] if len(s) == (4 if n == "curriculum_length" else 5) else np.nan
                    for s in S[n]["stage_steps"]]
            row["median_steps_to_last_stage"] = (int(np.nanmedian(last)) if
                                                 np.isfinite(last).any() else "never")
            row["seeds_that_reached_last_stage"] = int(np.isfinite(last).sum())
        rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(figs, "summary_round2.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{'condition':22s} seeds  clean  flying lap  clean flying  training")
    for r in rows:
        print(f"{r['condition']:22s} {r['seeds']:5d}  {r['clean_finish']:.3f}  {r['flying_lap_s']:9.2f}"
              f"  {r['clean_flying']:12.3f}  {r['training_clean']:.3f}")

    # ---- significance tests ----
    tests = []
    for k, label, better in METRICS:
        res = []
        for a, b in COMPARISONS:
            if a in S and b in S:
                res.append((a, b, *perm_test(S[a][k], S[b][k], rng)))
        adj = holm([r[5] for r in res])
        for r, pa in zip(res, adj):
            d = r[2]
            winner = "" if not (pa < 0.05) else (r[0] if d * better > 0 else r[1])
            tests.append({"metric": k, "a": r[0], "b": r[1], "mean_a_minus_b": round(d, 4),
                          "ci95_lo": round(r[3], 4), "ci95_hi": round(r[4], 4),
                          "p": round(r[5], 5), "p_holm": round(pa, 5),
                          "significant_0.05": bool(pa < 0.05), "better": winner})
    if tests:
        with open(os.path.join(figs, "significance_tests.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=tests[0])
            w.writeheader()
            w.writerows(tests)
        print("\nSignificant differences (Holm-corrected p < 0.05):")
        for t in tests:
            if t["significant_0.05"]:
                print(f"  {t['metric']:15s} {t['a']} vs {t['b']}: {t['mean_a_minus_b']:+.3f} "
                      f"[{t['ci95_lo']:+.3f}, {t['ci95_hi']:+.3f}], p = {t['p_holm']:.4f}")

    # ---- figure: every seed of every metric ----
    fig, axes = plt.subplots(1, len(METRICS), figsize=(4.6 * len(METRICS), 0.45 * len(names) + 1.8),
                             sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, (k, label, _) in zip(axes, METRICS):
        for yi, n in zip(y, names):
            v = S[n][k][~np.isnan(S[n][k])]
            if len(v):
                ax.plot(v, yi + rng.uniform(-0.18, 0.18, len(v)), "o", ms=3.5, alpha=0.55,
                        color=cols[n])
                m, lo, hi = A.iqm_ci(v, rng)
                ax.errorbar(m, yi, xerr=[[m - lo], [hi - m]] if np.isfinite(lo) else None,
                            fmt="D", color="k", ms=5, capsize=3)
        ax.set_xlabel(label)
        ax.grid(alpha=0.3, axis="x")
    axes[0].set_yticks(y, [f"{n} ({len(S[n]['seed'])})" for n in names])
    fig.suptitle("Every seed (dots) with the IQM and its 95% bootstrap CI (black)")
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "seeds_all_metrics.png"), dpi=140)
    plt.close(fig)

    # ---- figure: learning curves of the curricula ----
    groups = {"tile_curricula": ["full", "curriculum", "curriculum_hardfirst", "tight6"],
              "length_curriculum": ["full", "curriculum_length", "length4", "length8", "length16"]}
    for g, members in groups.items():
        members = [n for n in members if n in S]
        if not members:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        for n in members:
            R = S[n]["curves"]
            x = R[0]["curve_steps"] / 1e6
            for ax, key in zip(axes, ("curve_clean", "curve_lap_time")):
                Y = np.array([d[key] for d in R if len(d[key]) == len(x)])
                ax.plot(x, [A.iqm(v) for v in Y.T], color=cols[n], lw=2, label=f"{n} ({len(Y)})")
                if len(Y) > 1:
                    ax.fill_between(x, np.nanpercentile(Y, 25, 0), np.nanpercentile(Y, 75, 0),
                                    color=cols[n], alpha=0.12, lw=0)
            if n.startswith("curriculum"):
                last = [s[-1] for s in S[n]["stage_steps"] if len(s) > 1]
                if last:
                    axes[0].axvline(np.median(last) / 1e6, color=cols[n], ls=":", lw=1.5)
        axes[0].set_ylabel("Clean finish rate (validation tracks)")
        axes[0].set_ylim(0, 1)
        axes[1].set_ylabel("Lap time on finished tracks (s)")
        for ax in axes:
            ax.set_xlabel("Environment steps (millions)")
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8, title="condition (seeds)")
        fig.suptitle(f"Learning curves: {g.replace('_', ' ')} (IQM over seeds, band = middle 50%, "
                     "dotted = median step at which a curriculum reached its last stage)")
        fig.tight_layout()
        fig.savefig(os.path.join(figs, f"curves_{g}.png"), dpi=140)
        plt.close(fig)

    # ---- figure: when the curricula changed stage ----
    cur = [n for n in names if n.startswith("curriculum") and n != "curriculum_fixed"]
    if cur:
        fig, ax = plt.subplots(figsize=(8, 1.2 + 0.9 * len(cur)))
        for yi, n in enumerate(cur):
            for s in S[n]["stage_steps"]:
                ax.plot(np.array(s[1:]) / 1e6, yi + np.arange(1, len(s)) * 0.12 - 0.25, "|",
                        color=cols[n], ms=10, alpha=0.6)
        ax.set_yticks(range(len(cur)), cur)
        ax.set_xlabel("Environment steps (millions) at each stage change (one row of marks per stage)")
        ax.grid(alpha=0.3, axis="x")
        fig.tight_layout()
        fig.savefig(os.path.join(figs, "stage_changes.png"), dpi=140)
        plt.close(fig)
    print(f"\nSaved to {figs}")


if __name__ == "__main__":
    main()
