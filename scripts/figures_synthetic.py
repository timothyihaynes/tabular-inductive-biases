"""Figures and tables for Experiment 3 (synthetic 2 x 2: smooth/jumpy x axis/oblique).

    python scripts/figures_synthetic.py results/synthetic.csv [out_dir]

Writes to out_dir (default: results/figures_synthetic/):
  fig1_accuracy_vs_n.png    test accuracy vs n, one panel per cell, per model
                            (mean and 95% CI across ground-truth functions)
  fig2_gap_vs_n.png         G = tree - TabPFN accuracy vs n, one line per cell,
                            for RF and XGBoost
  fig3_contrasts_by_fn.png  the two primary contrasts, one dot per function
  tables.md                 the 2 primary tests (Holm), and effect sizes with
                            intervals for everything else

Replication unit: the ground-truth function (fn_seed). All four cells share each
seed, so contrasts are paired. Repeats are averaged within a seed first.

G(cell) = RF accuracy - TabPFN accuracy, averaged over repeats and all n.
Primary tests, fixed in docs/analysis_plan.md before the run (two-sided Wilcoxon
across functions, Holm over these 2 only):
  orientation = [G(axis, smooth) + G(axis, jumpy)] / 2
                - [G(oblique, smooth) + G(oblique, jumpy)] / 2
  smoothness  = [G(jumpy, axis) + G(jumpy, oblique)] / 2
                - [G(smooth, axis) + G(smooth, oblique)] / 2
Both are expected to be positive (trees gain from axis alignment and from jumps).
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from tib.analysis import holm, mean_ci  # noqa: E402

COLORS = {"rf": "#2a7f62", "xgb": "#c9792b", "mlp": "#7a5ea8", "tabpfn": "#2b6cb0"}
ORDER = ["rf", "xgb", "mlp", "tabpfn"]
CELLS = [("smooth", "axis"), ("smooth", "oblique"), ("jumpy", "axis"), ("jumpy", "oblique")]
CELL_STYLE = {("smooth", "axis"): ("#2b6cb0", "-"), ("smooth", "oblique"): ("#2b6cb0", "--"),
              ("jumpy", "axis"): ("#c0392b", "-"), ("jumpy", "oblique"): ("#c0392b", "--")}


def _bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1"])


def contrasts(G: pd.DataFrame) -> pd.DataFrame:
    """G has one column per (shape, orient) cell; returns orientation, smoothness, interaction."""
    sa, so = G[("smooth", "axis")], G[("smooth", "oblique")]
    ja, jo = G[("jumpy", "axis")], G[("jumpy", "oblique")]
    return pd.DataFrame({
        "orientation": (sa + ja) / 2 - (so + jo) / 2,
        "smoothness": (ja + jo) / 2 - (sa + so) / 2,
        "interaction": (ja - sa) - (jo - so),  # does axis alignment matter more for jumps?
    })


def gap_table(per: pd.DataFrame, tree: str, by_n: bool) -> pd.DataFrame:
    """tree - TabPFN accuracy per (fn_seed[, n]) with one column per cell."""
    keys = ["fn_seed", "n"] if by_n else ["fn_seed"]
    w = per.pivot_table(index=keys + ["shape", "orient"], columns="model", values="acc")
    g = (w[tree] - w["tabpfn"]).rename("G").reset_index()
    return g.pivot_table(index=keys, columns=["shape", "orient"], values="G")


def ci_str(x, scale=100, wins=True):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    m, lo, hi = mean_ci(x)
    s = f"{scale*m:+.2f} [{scale*lo:+.2f}, {scale*hi:+.2f}]"
    return s + (f", {int((x > 0).sum())}/{len(x)}" if wins else "")


csv = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else csv.parent / "figures_synthetic"
out.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(csv)
n_rows = len(df)
if "degenerate" in df:
    df = df[df.degenerate != True]  # noqa: E712  (NaN = not degenerate)
df["shape"] = np.where(_bool(df.smooth), "smooth", "jumpy")
df["orient"] = np.where(_bool(df.oblique), "oblique", "axis")
models = [m for m in ORDER if m in set(df.model)]
ns = sorted(df.n.unique())
seeds = sorted(df.fn_seed.unique())
reps = sorted(df.repeat.unique())

# Average repeats within (seed, cell, n, model). Keep only complete (seed, cell, n)
# blocks for each model, so every average over n uses the same n values.
per = df.groupby(["fn_seed", "shape", "orient", "n", "model"], as_index=False)[
    ["acc"] + [c for c in ["auc", "logloss", "brier"] if c in df]].mean()

md = [f"# Experiment 3 tables\n\nSource: `{csv.name}`, {len(seeds)} ground-truth functions "
      f"(fn_seed), {len(reps)} repeats, n in {[int(n) for n in ns]}, models {models}. {len(df)} "
      f"non-degenerate rows of {n_rows}; a full run has "
      f"{len(seeds) * 4 * len(reps) * len(ns) * len(models)}. Means are across functions "
      "(repeats averaged within a function first), 95% t-interval in brackets, then the "
      "number of functions with a positive value. Differences are in accuracy points.\n"]

# Completeness for the primary family: every seed needs RF and TabPFN in all 4 cells x all n.
need = df[df.model.isin(["rf", "tabpfn"])].groupby("fn_seed").apply(
    lambda s: s.groupby(["shape", "orient", "n", "model"]).repeat.nunique().reindex(
        pd.MultiIndex.from_product([["smooth", "jumpy"], ["axis", "oblique"], ns,
                                    ["rf", "tabpfn"]]), fill_value=0).min(),
    include_groups=False)
complete = sorted(need[need == len(reps)].index)
dropped = sorted(set(seeds) - set(complete))
md.append(f"Functions with every RF and TabPFN cell for every n and repeat: {len(complete)} "
          f"of {len(seeds)}." + (f" Dropped from the primary tests: {dropped}." if dropped
                                  else "") + "\n")

# --- Primary tests
if {"rf", "tabpfn"} <= set(models) and len(complete):
    G = gap_table(per[per.fn_seed.isin(complete)].groupby(
        ["fn_seed", "shape", "orient", "model"], as_index=False).acc.mean(), "rf", False)
    C = contrasts(G)
    rows = []
    for name in ["orientation", "smoothness"]:
        d = C[name].to_numpy()
        p = stats.wilcoxon(d).pvalue if len(d) >= 5 and np.any(d != 0) else np.nan
        m, lo, hi = mean_ci(d)
        rows.append(dict(contrast=name, mean=f"{100*m:+.2f}", ci=f"[{100*lo:+.2f}, {100*hi:+.2f}]",
                         positive=f"{int((d > 0).sum())}/{len(d)}", p=p))
    prim = pd.DataFrame(rows)
    prim["p_holm"] = holm(prim.p.to_numpy())
    md.append("\n## Primary tests: contrasts of G = RF - TabPFN accuracy\n\n"
              "G is averaged over repeats and all n. Two-sided Wilcoxon signed-rank across "
              f"functions, Holm over these {len(prim)} tests only (fixed in "
              "docs/analysis_plan.md before the run). Positive = the tree advantage is "
              "larger on axis-aligned (orientation) or jumpy (smoothness) targets.\n\n"
              + prim.rename(columns={"mean": "mean (points)", "ci": "95% CI",
                                     "positive": "functions > 0"})
              .round(4).to_markdown(index=False))
    a, b = abs(C.orientation.mean()), abs(C.smoothness.mean())
    md.append(f"\nLarger effect: **{'orientation' if a > b else 'smoothness'}** "
              f"(|{100*C.orientation.mean():.2f}| vs |{100*C.smoothness.mean():.2f}| points). "
              "Interaction (ja - sa) - (jo - so): "
              + ci_str(C.interaction) + " (effect size, no test).\n")

    gcell = G.apply(lambda c: ci_str(c.to_numpy()))
    md.append("\nG = RF - TabPFN by cell, averaged over n:\n\n"
              + pd.DataFrame({"G (points)": gcell}).rename_axis(["shape", "orient"])
              .to_markdown())

# --- Secondary: same contrasts for XGBoost and the MLP, and by n for every tree/MLP
sec = []
for tree in [m for m in ["rf", "xgb", "mlp"] if m in models and "tabpfn" in models]:
    Gall = gap_table(per.groupby(["fn_seed", "shape", "orient", "model"], as_index=False)
                     .acc.mean(), tree, False)
    Call = contrasts(Gall.dropna())
    r = {"comparison": f"{tree} - tabpfn", "n": "all"}
    r.update({k: ci_str(Call[k]) for k in Call})
    sec.append(r)
    Gn = gap_table(per, tree, True).dropna()
    Cn = contrasts(Gn).reset_index()
    for n, sub in Cn.groupby("n"):
        r = {"comparison": f"{tree} - tabpfn", "n": int(n)}
        r.update({k: ci_str(sub[k]) for k in ["orientation", "smoothness", "interaction"]})
        sec.append(r)
if sec:
    md.append("\n\n## Contrasts for every model vs TabPFN, overall and by n "
              "(effect sizes, no tests)\n\nG = model - TabPFN accuracy. Points [95% "
              "t-interval across functions], then functions > 0. The rf / all row repeats "
              "the primary tests (on all functions with data).\n\n"
              + pd.DataFrame(sec).to_markdown(index=False))

# --- Accuracy table and Figure 1
acc = []
for (shape, orient, n, m), sub in per.groupby(["shape", "orient", "n", "model"]):
    mu, lo, hi = mean_ci(sub.acc.to_numpy())
    acc.append(dict(shape=shape, orient=orient, n=n, model=m, mean=mu, lo=lo, hi=hi))
acc = pd.DataFrame(acc)
fig, axes = plt.subplots(1, 4, figsize=(11, 2.8), sharey=True)
for ax, cell in zip(axes, CELLS):
    sub = acc[(acc["shape"] == cell[0]) & (acc.orient == cell[1])]
    for m in models:
        c = sub[sub.model == m].sort_values("n")
        ax.plot(c.n, 100 * c["mean"], marker="o", ms=3, color=COLORS[m], label=m)
        ax.fill_between(c.n, 100 * c.lo, 100 * c.hi, color=COLORS[m], alpha=0.12)
    ax.axhline(85, color="grey", lw=0.6, ls=":")  # Bayes accuracy (configs/synthetic.yaml)
    ax.set_xscale("log")
    ax.set_title(f"{cell[0]}, {cell[1]}", fontsize=9)
    ax.set_xlabel("training size n")
axes[0].set_ylabel("test accuracy (%)")
axes[0].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(out / "fig1_accuracy_vs_n.png", dpi=200)
plt.close(fig)
acc["cell"] = acc.apply(lambda r: f"{r['mean']:.3f} [{r.lo:.3f}, {r.hi:.3f}]", axis=1)
md.append("\n\n## Test accuracy by cell, n and model (Bayes accuracy 0.85 by construction "
          "if the config sets bayes_acc: 0.85)\n\n"
          + acc.pivot_table(index=["shape", "orient", "model"], columns="n", values="cell",
                            aggfunc="first").to_markdown())

# --- Figure 2: G vs n per cell, for RF and XGB
trees = [m for m in ["rf", "xgb"] if m in models and "tabpfn" in models]
if trees:
    fig, axes = plt.subplots(1, len(trees), figsize=(4.2 * len(trees), 3.0), sharey=True,
                             squeeze=False)
    for ax, tree in zip(axes[0], trees):
        Gn = gap_table(per, tree, True)
        for cell in CELLS:
            if cell not in Gn:
                continue
            s = Gn[cell].groupby(level="n").apply(lambda x: pd.Series(mean_ci(x.to_numpy()),
                                                                      index=["m", "lo", "hi"]))
            s = s.unstack()
            col, ls = CELL_STYLE[cell]
            ax.plot(s.index, 100 * s.m, color=col, ls=ls, marker="o", ms=3,
                    label=f"{cell[0]}, {cell[1]}")
            ax.fill_between(s.index, 100 * s.lo, 100 * s.hi, color=col, alpha=0.08)
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("training size n")
        ax.set_title(f"{tree} - tabpfn", fontsize=9)
    axes[0, 0].set_ylabel("accuracy gap (points)")
    axes[0, -1].legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(out / "fig2_gap_vs_n.png", dpi=200)
    plt.close(fig)

# --- Figure 3: primary contrasts per function
if {"rf", "tabpfn"} <= set(models) and len(complete):
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    for i, name in enumerate(["orientation", "smoothness"]):
        d = 100 * C[name].to_numpy()
        jit = np.random.default_rng(i).uniform(-0.12, 0.12, len(d))
        ax.scatter(d, i + jit, s=14, color="#555555", zorder=3)
        m, lo, hi = mean_ci(d)
        ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="D", color="#c0392b", ms=5,
                    capsize=3, zorder=4)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["orientation\n(axis - oblique)", "smoothness\n(jumpy - smooth)"],
                       fontsize=8)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel("contrast of RF - TabPFN accuracy (points)")
    fig.tight_layout()
    fig.savefig(out / "fig3_contrasts_by_fn.png", dpi=200)
    plt.close(fig)

# --- Appendix: AUC, log loss, Brier by cell and model (averaged over n)
for metric in [c for c in ["auc", "logloss", "brier"] if c in per]:
    rows = []
    for (shape, orient, m), sub in per.groupby(["shape", "orient", "model"]):
        x = sub.groupby("fn_seed")[metric].mean().to_numpy()
        mu, lo, hi = mean_ci(x)
        rows.append(dict(shape=shape, orient=orient, model=m,
                         cell=f"{mu:.3f} [{lo:.3f}, {hi:.3f}]"))
    md.append(f"\n\n## Appendix: {metric} by cell, averaged over n\n\n"
              + pd.DataFrame(rows).pivot_table(index="model", columns=["shape", "orient"],
                                               values="cell", aggfunc="first")
              .reindex(models).to_markdown())

if "seconds" in df:
    secs = df.groupby("model").seconds.sum() / 3600
    md.append("\n\nFit time (hours): " + ", ".join(f"{m} {secs[m]:.2f}" for m in models))

(out / "tables.md").write_text("\n".join(md) + "\n")
print(f"figures and tables -> {out}")
