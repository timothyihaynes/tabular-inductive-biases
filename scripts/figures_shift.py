"""Figures and tables for Experiment 2 (covariate shift and k-shot adaptation).

    python scripts/figures_shift.py results/shift.csv [out_dir]

Writes to out_dir (default: results/figures_shift/):
  fig1_gain_vs_k.png      accuracy gain over k = 0 vs k, per model, one panel per
                          shift x n_source cell (mean and 95% CI across datasets)
  fig2_k0_accuracy.png    target accuracy with no target rows (k = 0): robustness
                          to the shift itself
  fig3_primary_by_dataset.png  TabPFN gain - RF gain at k = 100, per dataset, in
                          each cell (the quantity the primary tests are about)
  tables.md               the 4 primary tests (Holm), and effect sizes with
                          intervals for everything else

Adaptation gain = accuracy at k minus accuracy at k = 0 in the same
(dataset, repeat, shift, n_source, model) cell. Primary tests, fixed in
docs/analysis_plan.md before the run: TabPFN gain - RF gain at k = 100, in each
of the 4 shift x n_source cells, two-sided Wilcoxon across datasets, Holm over
those 4 only.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tib.analysis import holm, mean_ci, paired_model_test, summarize  # noqa: E402

COLORS = {"rf": "#2a7f62", "xgb": "#c9792b", "mlp": "#7a5ea8", "tabpfn": "#2b6cb0"}
ORDER = ["rf", "xgb", "mlp", "tabpfn"]
K_PRIMARY = 100
CELL = ["shift", "n_source"]


def gains(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    """metric(k) - metric(k = 0), paired on (dataset, repeat, shift, n_source, model)."""
    keys = ["dataset", "repeat", *CELL, "model"]
    base = df[df.k == 0][keys + [metric]].rename(columns={metric: "base"})
    g = df[df.k > 0].merge(base, on=keys)
    g["gain"] = g[metric] - g["base"]
    return g


def fmt(r, scale=100):
    return f"{scale*r['mean']:+.1f} [{scale*r.lo:+.1f}, {scale*r.hi:+.1f}]"


def diff_cell(r):
    return (f"{100*r.mean_diff:+.1f} [{100*r.lo:+.1f}, {100*r.hi:+.1f}], "
            f"{int(r.wins)}/{int(r.n_datasets)}")


csv = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else csv.parent / "figures_shift"
out.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(csv)
if "degenerate" in df:
    df = df[df.degenerate != True]  # noqa: E712  (NaN in older rows = not degenerate)
models = [m for m in ORDER if m in set(df.model)]
cells = df[CELL].drop_duplicates().sort_values(CELL).to_numpy()
g = gains(df, "acc")

# Completeness: which (dataset, repeat, cell, k) combinations are missing.
expected = (df.dataset.nunique() * df.repeat.nunique() * len(cells)
            * df.k.nunique() * len(models))
have = df.groupby(["dataset", "repeat", *CELL, "k"]).model.nunique()
short = df[["dataset", "repeat", *CELL]].drop_duplicates().merge(
    pd.DataFrame({"k": sorted(df.k.unique())}), how="cross")
short = short.merge(have.rename("n_models").reset_index(), how="left")
short = short[short.n_models.fillna(0) < len(models)]
md = [f"# Experiment 2 tables\n\nSource: `{csv.name}`, {df.dataset.nunique()} datasets, "
      f"{df.repeat.nunique()} repeats, {len(df)} non-degenerate rows of {expected} expected. "
      "Mean across datasets (repeats averaged within dataset first), 95% t-interval in "
      "brackets. Gains are in accuracy points over k = 0.\n"]
if len(short):
    md.append("Missing (dataset, repeat, shift, n_source, k) cells, usually a target pool "
              "smaller than k:\n\n" + short.drop(columns="n_models").to_markdown(index=False)
              + "\n")

# --- Primary tests
gp = g[g.k == K_PRIMARY]
primary = paired_model_test(gp, "tabpfn", "rf", "gain", by=CELL)
primary["p_holm"] = holm(primary.p.to_numpy())
primary["ci"] = primary.apply(
    lambda r: f"{100*r.mean_diff:+.2f} [{100*r.lo:+.2f}, {100*r.hi:+.2f}]", axis=1)
primary["wins"] = primary.wins.astype(str) + "/" + primary.n_datasets.astype(str)
md.append(f"\n## Primary tests: TabPFN gain - RF gain at k = {K_PRIMARY}, accuracy\n\n"
          "Mean difference in points with 95% t-interval across datasets; wins = datasets "
          "where TabPFN gains more. Two-sided Wilcoxon signed-rank across datasets, Holm "
          f"over these {len(primary)} tests only (fixed in docs/analysis_plan.md before "
          "the run).\n\n"
          + primary[[*CELL, "ci", "wins", "p", "p_holm"]]
          .rename(columns={"ci": "TabPFN - RF gain (points)"})
          .round(4).to_markdown(index=False))

# --- Secondary: TabPFN gain vs XGB and MLP gain at k = 100
eff = []
for b in [m for m in ["xgb", "mlp"] if m in models]:
    t = paired_model_test(gp, "tabpfn", b, "gain", by=CELL)
    t["cell"] = t.apply(diff_cell, axis=1)
    t["comparison"] = f"tabpfn - {b}"
    eff.append(t)
if eff:
    eff = pd.concat(eff, ignore_index=True)
    md.append(f"\n\n## Secondary: TabPFN gain - other gains at k = {K_PRIMARY} "
              "(effect sizes, no tests)\n\nMean difference in points [95% t-interval "
              "across datasets], then wins.\n\n"
              + eff.pivot_table(index="comparison", columns=CELL, values="cell",
                                aggfunc="first").to_markdown())

# --- Figure 1: gain vs k
s = summarize(g, "gain", [*CELL, "model", "k"])
fig, axes = plt.subplots(1, len(cells), figsize=(3.0 * len(cells), 2.8), sharey=True,
                         squeeze=False)
for ax, (kind, n_src) in zip(axes[0], cells):
    sub = s[(s["shift"] == kind) & (s.n_source == n_src)]
    for m in models:
        c = sub[sub.model == m].sort_values("k")
        ks = np.r_[0, c.k]
        ax.plot(ks, 100 * np.r_[0, c["mean"]], marker="o", ms=3, color=COLORS[m], label=m)
        ax.fill_between(ks, 100 * np.r_[0, c.lo], 100 * np.r_[0, c.hi], color=COLORS[m],
                        alpha=0.10)
    ax.axvline(K_PRIMARY, color="grey", lw=0.6, ls=":")
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlim(0, 1.15 * df.k.max())
    ax.set_title(f"{kind} shift, n_source = {n_src}", fontsize=9)
    ax.set_xlabel("labelled target rows k")
axes[0, 0].set_ylabel("gain over k = 0 (points)")
axes[0, 0].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(out / "fig1_gain_vs_k.png", dpi=200)
plt.close(fig)
s["cell"] = s.apply(fmt, axis=1)
md.append("\n\n## Gain over k = 0 by k, accuracy (points)\n\n"
          + s.pivot_table(index=[*CELL, "model"], columns="k", values="cell",
                          aggfunc="first").to_markdown())

# --- Figure 2: k = 0 accuracy (robustness to the shift)
k0 = df[df.k == 0]
s0 = summarize(k0, "acc", [*CELL, "model"])
fig, ax = plt.subplots(figsize=(5.2, 3.0))
xs = np.arange(len(cells))
w = 0.8 / len(models)
for i, m in enumerate(models):
    sub = s0[s0.model == m].set_index(CELL).loc[[tuple(c) for c in cells]]
    ax.bar(xs + (i - (len(models) - 1) / 2) * w, 100 * sub["mean"], w, color=COLORS[m],
           label=m, yerr=[100 * (sub["mean"] - sub.lo), 100 * (sub.hi - sub["mean"])],
           error_kw=dict(lw=0.6))
ax.set_xticks(xs)
ax.set_xticklabels([f"{k}\nn_src = {n}" for k, n in cells], fontsize=8)
lo = 100 * s0.lo.min()
ax.set_ylim(max(0, 5 * np.floor(lo / 5) - 5), None)
ax.set_ylabel("target accuracy at k = 0 (%)")
ax.legend(fontsize=7, frameon=False, ncol=len(models))
fig.tight_layout()
fig.savefig(out / "fig2_k0_accuracy.png", dpi=200)
plt.close(fig)
s0["cell"] = s0.apply(lambda r: f"{r['mean']:.3f} [{r.lo:.3f}, {r.hi:.3f}]", axis=1)
md.append("\n\n## Target accuracy at k = 0 (robustness to shift)\n\n"
          + s0.pivot_table(index="model", columns=CELL, values="cell",
                           aggfunc="first").loc[models].to_markdown())
eff0 = []
for b in [m for m in ["rf", "xgb", "mlp"] if m in models]:
    t = paired_model_test(k0, "tabpfn", b, "acc", by=CELL)
    t["cell"] = t.apply(diff_cell, axis=1)
    t["comparison"] = f"tabpfn - {b}"
    eff0.append(t)
if eff0:
    eff0 = pd.concat(eff0, ignore_index=True)
    md.append("\n\nTabPFN minus each model at k = 0, points [95% t-interval], then wins "
              "(effect sizes, no tests):\n\n"
              + eff0.pivot_table(index="comparison", columns=CELL, values="cell",
                                 aggfunc="first").to_markdown())

# --- pc1 - feature contrast (oblique vs axis-aligned shift), per model and n_source
if {"pc1", "feature"} <= set(df["shift"]):
    rows = []
    for label, frame, value in [("k = 0 accuracy", k0, "acc"),
                                (f"gain at k = {K_PRIMARY}", gp, "gain")]:
        per = frame.groupby(["dataset", "n_source", "model", "shift"])[value].mean()
        per = per.unstack("shift")
        d = (per["pc1"] - per["feature"]).rename("d").reset_index()
        for (n_src, m), sub in d.groupby(["n_source", "model"]):
            mu, lo, hi = mean_ci(sub.d.to_numpy())
            rows.append(dict(quantity=label, n_source=n_src, model=m,
                             cell=f"{100*mu:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}], "
                                  f"{int((sub.d > 0).sum())}/{len(sub)}"))
    con = pd.DataFrame(rows)
    md.append("\n\n## Oblique (pc1) minus axis-aligned (feature) shift\n\n"
              "Points [95% t-interval across datasets], then datasets where pc1 is higher. "
              "Positive k = 0 values mean the pc1 shift hurts less. Effect sizes, no tests.\n\n"
              + con.pivot_table(index=["quantity", "model"], columns="n_source",
                                values="cell", aggfunc="first").to_markdown())

# --- Figure 3: primary quantity by dataset
per = gp.groupby(["dataset", *CELL, "model"]).gain.mean().unstack("model")
per = (100 * (per["tabpfn"] - per["rf"])).rename("d").reset_index()
dsets = sorted(per.dataset.unique())
fig, ax = plt.subplots(figsize=(6, 3.2))
marks = ["o", "s", "^", "D"]
for i, (kind, n_src) in enumerate(cells):
    sub = per[(per["shift"] == kind) & (per.n_source == n_src)].set_index("dataset")
    ys = np.arange(len(dsets)) + (i - (len(cells) - 1) / 2) * 0.15
    ax.scatter(sub.reindex(dsets).d, ys, marker=marks[i % 4], s=18,
               label=f"{kind}, n_src = {n_src}")
ax.axvline(0, color="grey", lw=0.8)
ax.set_yticks(np.arange(len(dsets)))
ax.set_yticklabels(dsets, fontsize=8)
ax.set_xlabel(f"TabPFN gain - RF gain at k = {K_PRIMARY} (points)")
ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(out / "fig3_primary_by_dataset.png", dpi=200)
plt.close(fig)
md.append(f"\n\n## TabPFN gain - RF gain at k = {K_PRIMARY}, by dataset (points)\n\n"
          + per.pivot_table(index="dataset", columns=CELL, values="d").round(2).to_markdown())

# --- Appendix: AUC and log loss, k = 0 level and gain at k = 100
for metric in [m for m in ["auc", "logloss"] if m in df]:
    s0m = summarize(k0, metric, [*CELL, "model"])
    s0m["cell"] = s0m.apply(lambda r: f"{r['mean']:.3f} [{r.lo:.3f}, {r.hi:.3f}]", axis=1)
    gm = gains(df, metric)
    sg = summarize(gm[gm.k == K_PRIMARY], "gain", [*CELL, "model"])
    sg["cell"] = sg.apply(lambda r: f"{r['mean']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]", axis=1)
    md.append(f"\n\n## Appendix: {metric} at k = 0\n\n"
              + s0m.pivot_table(index="model", columns=CELL, values="cell",
                                aggfunc="first").loc[models].to_markdown()
              + f"\n\n## Appendix: {metric} change from k = 0 to k = {K_PRIMARY}\n\n"
              + sg.pivot_table(index="model", columns=CELL, values="cell",
                               aggfunc="first").loc[models].to_markdown())

if "seconds" in df:
    secs = df.groupby("model").seconds.sum() / 3600
    md.append("\n\nFit time (hours): "
              + ", ".join(f"{m} {secs[m]:.2f}" for m in models))

(out / "tables.md").write_text("\n".join(md) + "\n")
print(f"figures and tables -> {out}")
