"""
Figures and tables for the project
==================================
  python analyze.py            reads project_results/, writes project_results/figures
  python analyze.py --quick    for the --quick check

Statistics follow Agarwal et al. (2021): the interquartile mean (IQM) over seeds,
with a 95% bootstrap confidence interval. With fewer than 4 seeds the IQM is the
plain mean.

Main measure: clean finish rate = share of the 1000 test tracks finished without
touching a wall.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

import trackenv as te

GROUPS = {
    "subsets": ["full", "easiest6", "middle6", "hardest6", "spread6", "gradual6", "tight6",
                "random6a", "random6b", "random6c", "straights"],
    "length": ["full", "length16", "length8", "length4"],
    "curriculum": ["full", "curriculum", "curriculum_fixed"],
}


def iqm(x):
    x = np.sort(np.asarray(x, float))
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan
    k = len(x) // 4
    return x[k:len(x) - k].mean()


def iqm_ci(x, rng, n=2000):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return iqm(x), np.nan, np.nan
    boot = [iqm(rng.choice(x, len(x))) for _ in range(n)]
    return iqm(x), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def load(folder):
    runs = {}
    for f in sorted(glob.glob(os.path.join(folder, "runs", "*.npz"))):
        d = dict(np.load(f, allow_pickle=True))
        runs.setdefault(str(d["name"]), []).append(d)
    return runs


def clean(d):
    return (d["test_finished"] > 0) & (d["test_contacts"] == 0)


def steps_to(d, key, target):
    """First evaluation at or above target (NaN if never)."""
    hit = np.flatnonzero(d[key] >= target)
    return d["curve_steps"][hit[0]] if len(hit) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--target", type=float, default=0.5,
                    help="clean finish rate used for 'steps to target' (validation tracks)")
    args = ap.parse_args()
    folder = "project_results" + ("_quick" if args.quick else "")
    figs = os.path.join(folder, "figures")
    os.makedirs(figs, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    runs = load(folder)
    if not runs:
        raise SystemExit(f"No finished runs in {folder}/runs yet.")
    names = [n for g in GROUPS.values() for n in g if n in runs]
    names = list(dict.fromkeys(names + sorted(runs)))
    seqs = np.load(os.path.join(folder, "test_sequences.npy"))
    cols = dict(zip(names, plt.cm.tab20(np.linspace(0, 1, max(len(names), 2)))))

    # ---- summary table ----
    rows = []
    for n in names:
        R = runs[n]
        c = [clean(d).mean() for d in R]
        lap = [d["test_time"][d["test_finished"] > 0].mean() for d in R]
        con = [d["test_contacts"].mean() for d in R]
        fin = [(d["test_finished"] > 0).mean() for d in R]
        st = [steps_to(d, "curve_clean", args.target) for d in R]
        auc = [d["curve_clean"].mean() for d in R]
        row = {"condition": n, "seeds": len(R)}
        for key, vals, dig in (("clean_finish", c, 3), ("finished", fin, 3), ("lap_time_s", lap, 2),
                               ("contacts_per_track", con, 2), ("mean_clean_during_training", auc, 3)):
            m, lo, hi = iqm_ci(vals, rng)
            row[key], row[key + "_lo"], row[key + "_hi"] = (round(v, dig) for v in (m, lo, hi))
        reached = np.isfinite(st)
        row[f"median_steps_to_{args.target:g}_clean"] = (
            int(np.median(np.where(reached, st, np.inf))) if reached.sum() * 2 > len(st) else "not reached")
        row["seeds_that_reached"] = int(reached.sum())
        rows.append(row)
    with open(os.path.join(figs, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(f"{r['condition']:17s} seeds {r['seeds']:2d}  clean {r['clean_finish']:.3f} "
              f"[{r['clean_finish_lo']}, {r['clean_finish_hi']}]  lap {r['lap_time_s']:.1f} s  "
              f"contacts {r['contacts_per_track']:.2f}")

    # ---- learning curves per group ----
    for g, members in GROUPS.items():
        members = [n for n in members if n in runs]
        if not members:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        for n in members:
            x = runs[n][0]["curve_steps"] / 1e6
            for ax, key in zip(axes, ("curve_clean", "curve_lap_time")):
                Y = np.array([d[key] for d in runs[n] if len(d[key]) == len(x)])
                ax.plot(x, [iqm(y) for y in Y.T], color=cols[n], lw=2, label=f"{n} ({len(Y)})")
                if len(Y) > 1:
                    lo, hi = np.nanpercentile(Y, 25, 0), np.nanpercentile(Y, 75, 0)
                    ax.fill_between(x, lo, hi, color=cols[n], alpha=0.12, lw=0)
            if n.startswith("curriculum"):
                for d in runs[n]:
                    for s in d["stage_steps"][1:]:
                        axes[0].axvline(s / 1e6, color=cols[n], lw=0.6, alpha=0.4, ls=":")
        axes[0].set_ylabel("Clean finish rate (validation tracks)")
        axes[0].set_ylim(0, 1)
        axes[1].set_ylabel("Lap time on finished tracks (s)")
        for ax in axes:
            ax.set_xlabel("Environment steps (millions)")
            ax.grid(alpha=0.3)
        axes[0].legend(fontsize=8, title="condition (seeds)")
        fig.suptitle(f"Learning curves: {g} (line = IQM over seeds, band = middle 50%"
                     + (", dotted = curriculum stage changes)" if g == "curriculum" else ")"))
        fig.tight_layout()
        fig.savefig(os.path.join(figs, f"curves_{g}.png"), dpi=140)
        plt.close(fig)

    # ---- final performance bars ----
    fig, axes = plt.subplots(1, 3, figsize=(16, 0.35 * len(rows) + 1.5))
    y = np.arange(len(rows))[::-1]
    for ax, key, lab in zip(axes, ("clean_finish", "lap_time_s", "contacts_per_track"),
                            ("Clean finish rate", "Lap time (s)", "Wall contacts per track")):
        m = np.array([r[key] for r in rows], float)
        err = np.array([[r[key] - r[key + "_lo"], r[key + "_hi"] - r[key]] for r in rows], float).T
        ax.barh(y, m, xerr=np.nan_to_num(err), color=[cols[r["condition"]] for r in rows], capsize=3)
        ax.set_yticks(y, [r["condition"] for r in rows] if ax is axes[0] else [])
        ax.set_xlabel(lab)
        ax.grid(alpha=0.3, axis="x")
    fig.suptitle("Final policies on the 1000 test tracks (IQM over seeds, 95% bootstrap CI)")
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "final_performance.png"), dpi=140)
    plt.close(fig)

    # ---- contact rate per tile type ----
    def tile_rate(n):
        c = sum(d["test_tile_contacts"] for d in runs[n])
        e = sum(d["test_tile_entries"] for d in runs[n])
        return c / np.maximum(e, 1)

    def turn_grid(rate):
        G = np.zeros((len(te.ANGLES), len(te.RADII)))
        for i, a in enumerate(te.ANGLES):
            for j, r in enumerate(te.RADII):
                G[i, j] = np.mean([rate[te.turn_id(a, r, d)] for d in "LR"])
        return G

    show = [n for n in names if n != "straights"]
    ncol = 4
    nrow = -(-len(show) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.9 * nrow), squeeze=False)
    top = max(turn_grid(tile_rate(n)).max() for n in show) or 1
    for ax, n in zip(axes.flat, show):
        G = turn_grid(tile_rate(n))
        im = ax.imshow(G, cmap="Reds", vmin=0, vmax=top)
        seen = set(runs[n][0]["train_tiles"].tolist())
        for i, a in enumerate(te.ANGLES):
            for j, r in enumerate(te.RADII):
                ax.text(j, i, f"{G[i, j]:.2f}", ha="center", va="center", fontsize=7)
                if te.turn_id(a, r, "L") in seen:
                    ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec="b", lw=2))
        ax.set_xticks(range(len(te.RADII)), [f"{int(r)}" for r in te.RADII])
        ax.set_yticks(range(len(te.ANGLES)), [f"{a}°" for a in te.ANGLES])
        ax.set_title(n, fontsize=10)
        ax.set_xlabel("radius (m)", fontsize=8)
    for ax in list(axes.flat)[len(show):]:
        ax.axis("off")
    fig.colorbar(im, ax=axes, shrink=0.6, label="wall contacts per tile driven")
    fig.suptitle("Wall contacts per turn type on the test tracks (blue box = trained on)")
    fig.savefig(os.path.join(figs, "tile_contacts.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ---- does Equation 1 match the difficulty the agents find? ----
    if "full" in runs:
        rate = tile_rate("full")
        turns = [t for t in te.ALL_TILES if te.TILE["kind"][t] == 1]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for a, mk in zip(te.ANGLES, "o^s"):
            ts = [t for t in turns if abs(np.degrees(te.TILE["theta"][t]) - a) < 1]
            ax.scatter([te.difficulty(t) for t in ts], rate[ts], marker=mk, label=f"{a}°")
        for t in te.STRAIGHTS:
            ax.scatter(0, rate[t], marker="x", color="k")
        ax.set_xlabel("Difficulty score θ/r (Equation 1)")
        ax.set_ylabel("Wall contacts per tile driven")
        ax.set_title("Agent trained on the full library (x = straights)")
        ax.legend(title="angle")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(figs, "difficulty_check.png"), dpi=140)
        plt.close(fig)

    # ---- seen vs unseen tiles for the subset conditions ----
    rows2 = []
    for n in names:
        tiles = set(runs[n][0]["train_tiles"].tolist())
        if len(tiles) == te.N_TYPES:
            continue
        c = sum(d["test_tile_contacts"] for d in runs[n])
        e = sum(d["test_tile_entries"] for d in runs[n])
        seen = np.array([t in tiles for t in te.ALL_TILES])
        frac_unseen = np.array([np.mean([t not in tiles for t in s[:32]]) for s in seqs])
        mostly = frac_unseen[:len(runs[n][0]["test_finished"])] > 0.75
        rows2.append({"condition": n,
                      "contacts_per_seen_tile": round(c[seen].sum() / max(e[seen].sum(), 1), 4),
                      "contacts_per_unseen_tile": round(c[~seen].sum() / max(e[~seen].sum(), 1), 4),
                      "clean_finish_mixed_tracks": round(np.mean([clean(d)[~mostly].mean() for d in runs[n]]), 3),
                      "clean_finish_mostly_unseen_tracks": round(np.mean([clean(d)[mostly].mean() for d in runs[n]]), 3)})
    if rows2:
        with open(os.path.join(figs, "seen_vs_unseen.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows2[0])
            w.writeheader()
            w.writerows(rows2)

    # ---- hardest consecutive pairs for the full-library agent ----
    if "full" in runs:
        c = sum(d["test_pair_contacts"] for d in runs["full"])
        e = sum(d["test_pair_entries"] for d in runs["full"])
        rate = np.where(e >= 20, c / np.maximum(e, 1), np.nan)
        order = np.argsort(np.nan_to_num(rate, nan=-1), axis=None)[::-1][:20]
        with open(os.path.join(figs, "hardest_tile_pairs.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["previous_tile", "tile", "contacts_per_drive", "times_driven"])
            for k in order:
                i, j = np.unravel_index(k, rate.shape)
                w.writerow([te.TILE_NAMES[i], te.TILE_NAMES[j], round(rate[i, j], 3), int(e[i, j])])
    print(f"\nSaved figures and tables to {figs}")


if __name__ == "__main__":
    main()
