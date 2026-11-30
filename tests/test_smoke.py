import numpy as np
import pandas as pd
import yaml

from tib import analysis, perturb, run, synthetic
from tib.data import Dataset


def test_rotation_is_orthogonal():
    Q = perturb.random_rotation_matrix(6, np.random.default_rng(0))
    assert np.allclose(Q @ Q.T, np.eye(6))


def test_smoothing_zero_is_identity_and_large_is_smoother():
    ds = synthetic.make_synthetic(400, d=4, smooth=False, seed=1)
    y0 = perturb.smooth_labels(ds.X, ds.y, 0.0)
    assert np.array_equal(y0, ds.y)
    y1 = perturb.smooth_labels(ds.X, ds.y, 1.0)
    assert set(np.unique(y1)) <= {0, 1}


def test_oblique_is_rotated_axis():
    a = synthetic.make_synthetic(200, d=5, smooth=True, oblique=False, seed=3)
    b = synthetic.make_synthetic(200, d=5, smooth=True, oblique=True, seed=3)
    assert np.array_equal(a.X, b.X)  # same inputs, different ground truth
    assert not np.array_equal(a.y, b.y)


def test_holm():
    adj = analysis.holm(np.array([0.01, 0.04, 0.03]))
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def _small_cfg(tmp_path, experiment, **extra):
    cfg = dict(name="t", experiment=experiment, seed=0, repeats=1, n_test=200,
               models=["rf", "xgb"], **extra)
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_nsweep_runs_and_resumes(tmp_path):
    cfg = _small_cfg(
        tmp_path, "nsweep", train_sizes=[80],
        datasets=[{"synthetic": {"n": 800, "d": 5, "seed": 0}}],
        perturbations={"smooth_lengthscales": [0.5], "add_noise_fracs": [1.0],
                       "drop_fracs": [0.4], "rotate": True},
    )
    out = tmp_path / "r.csv"
    run.main(["--config", str(cfg), "--out", str(out)])
    df = pd.read_csv(out)
    assert len(df) == 5 * 2  # 5 conditions x 2 models
    run.main(["--config", str(cfg), "--out", str(out)])  # resume: no new rows
    assert len(pd.read_csv(out)) == len(df)
    drop = analysis.perturbation_drop(df)
    assert set(drop.perturbation) == {"smooth", "add_noise", "drop_uninformative", "rotate"}


def test_shift_runs(tmp_path):
    cfg = _small_cfg(
        tmp_path, "shift", shift_kinds=["pc1", "feature"], source_sizes=[100],
        k_shots=[0, 20], datasets=[{"synthetic": {"n": 1500, "d": 5, "seed": 0}}],
    )
    out = tmp_path / "s.csv"
    run.main(["--config", str(cfg), "--out", str(out)])
    assert len(pd.read_csv(out)) == 2 * 2 * 2


def test_synthetic_runs(tmp_path):
    cfg = _small_cfg(tmp_path, "synthetic", n_functions=1, pool_size=600,
                     train_sizes=[100], synthetic={"d": 5})
    out = tmp_path / "y.csv"
    run.main(["--config", str(cfg), "--out", str(out)])
    assert len(pd.read_csv(out)) == 4 * 2


def test_drop_features_removes_and_renames():
    import numpy as np

    from tib.data import Dataset, drop_features

    d = Dataset("toy", np.arange(12.0).reshape(4, 3), np.array([0, 1, 0, 1]), ("a", "id", "b"))
    out = drop_features(d, ["id"])
    assert out.name == "toy-id"
    assert out.features == ("a", "b")
    assert np.array_equal(out.X, d.X[:, [0, 2]])


def test_single_class_training_set_is_handled():
    import numpy as np

    from tib.run import fit_score

    rng = np.random.default_rng(0)
    X, Xte = rng.normal(size=(50, 3)), rng.normal(size=(20, 3))
    yte = np.array([0, 1] * 10)
    out = fit_score("rf", X, np.ones(50, dtype=int), Xte, yte, seed=0, device="cpu")
    assert out["degenerate"] and out["acc"] == 0.5
    # MLP with a single minority example: early stopping must switch off.
    y = np.zeros(100, dtype=int)
    y[0] = 1
    X = rng.normal(size=(100, 3))
    out = fit_score("mlp", X, y, Xte, yte, seed=0, device="cpu")
    assert not out["degenerate"]


def test_result_writer_widens_header(tmp_path):
    import pandas as pd

    from tib.run import ResultWriter

    p = tmp_path / "r.csv"
    pd.DataFrame([{"k": 1, "acc": 0.5}]).to_csv(p, index=False)
    w = ResultWriter(p, ["k"])
    w.write({"k": 2, "acc": 0.6, "degenerate": False})
    w.write({"k": 3, "acc": 0.7, "degenerate": True})
    df = pd.read_csv(p)
    assert list(df.columns) == ["k", "acc", "degenerate"] and len(df) == 3
    assert w.seen({"k": 1})


def test_paired_model_test_reports_interval_and_wins():
    import pandas as pd
    rows = [dict(dataset=f"d{i}", n=100, model=m, acc=0.7 + 0.01 * i + (0.02 if m == "a" else 0))
            for i in range(6) for m in ("a", "b")]
    t = analysis.paired_model_test(pd.DataFrame(rows), "a", "b", "acc", by=["n"])
    r = t.iloc[0]
    assert r.wins == 6 and r.n_datasets == 6
    assert abs(r.mean_diff - 0.02) < 1e-12 and r.lo <= r.mean_diff <= r.hi


def test_figures_shift_script(tmp_path):
    """The Experiment 2 figure script runs end to end on a small fake results file."""
    import runpy
    import sys
    from pathlib import Path

    rng = np.random.default_rng(0)
    rows = []
    for ds in [f"d{i}" for i in range(6)]:
        for r in range(2):
            for shift in ["pc1", "feature"]:
                for n_src in [300, 1000]:
                    for k in [0, 10, 100]:
                        for m in ["rf", "xgb", "mlp", "tabpfn"]:
                            acc = 0.7 + 0.0005 * k + rng.normal(0, 0.02)
                            rows.append(dict(dataset=ds, repeat=r, shift=shift,
                                             n_source=n_src, k=k, model=m, acc=acc,
                                             auc=acc + 0.05, logloss=1 - acc,
                                             seconds=0.1, degenerate=False))
    csv = tmp_path / "shift.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    out = tmp_path / "figs"
    script = Path(__file__).resolve().parents[1] / "scripts" / "figures_shift.py"
    old = sys.argv
    sys.argv = [str(script), str(csv), str(out)]
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv = old
    for f in ["fig1_gain_vs_k.png", "fig2_k0_accuracy.png", "fig3_primary_by_dataset.png"]:
        assert (out / f).exists()
    md = (out / "tables.md").read_text()
    assert "Primary tests" in md and "p_holm" in md


def test_synthetic_cells_are_calibrated():
    # Every function: balanced-ish classes and the same Bayes accuracy in all 4 cells,
    # and the smooth functions differ across seeds (not one fixed sine).
    import numpy as np
    accs, ys = [], []
    for seed in range(2):
        for cell in synthetic.CELLS:
            c, T = synthetic.calibrate(seed, cell["smooth"], 6, 2, 3, (1.0, 2.0), 0.85)
            ds = synthetic.make_synthetic(20000, d=6, k_informative=2, seed=seed, **cell)
            Q, cs, cj = synthetic._ground_truth(seed, 6, 2, 3, (1.0, 2.0))
            Z = ds.X @ Q if cell["oblique"] else ds.X
            p = 1 / (1 + np.exp(-(synthetic._g(Z, cell["smooth"], cs, cj) - c) / T))
            accs.append(np.maximum(p, 1 - p).mean())
            ys.append(ds.y.mean())
    assert np.allclose(accs, 0.85, atol=0.01)
    assert all(0.25 < y < 0.75 for y in ys)
    a = synthetic._ground_truth(0, 6, 2, 3, (1.0, 2.0))[1]
    b = synthetic._ground_truth(1, 6, 2, 3, (1.0, 2.0))[1]
    assert a != b
