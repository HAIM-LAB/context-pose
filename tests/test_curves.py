import json

import numpy as np

from asd_contextpose import curves


def history(epochs: int, with_train: bool) -> list[dict]:
    def aggregate(loss: float) -> dict:
        metrics = {"accuracy": 0.7, "balanced_accuracy": 0.5, "auc": 0.6}
        return {
            "n": 10,
            "valence": {"ce": loss, **metrics},
            "arousal": {"bce": loss / 2, **metrics},
            "mean_loss": 0.75 * loss,
        }

    rows = []
    for epoch in range(1, epochs + 1):
        row = {
            "epoch": epoch,
            "train_loss": 2.0,
            "validation": {"aggregate": aggregate(1.0 / epoch)},
        }
        if with_train:
            row["train_objective"] = [1.0, 0.5]
            row["train"] = {"aggregate": aggregate(0.5 / epoch)}
        rows.append(row)
    return rows


def write_run(root, epochs_by_fold, with_train=True):
    for seed in (1, 2):
        for fold, epochs in enumerate(epochs_by_fold):
            directory = root / f"seed{seed}" / f"fold_{fold}"
            directory.mkdir(parents=True)
            report = {"best_epoch": epochs, "history": history(epochs, with_train)}
            (directory / "best.metrics.json").write_text(json.dumps(report))


def test_plot_writes_the_curves_of_every_fold_model(tmp_path):
    write_run(tmp_path / "row", [3, 5, 4])
    path = curves.plot(tmp_path / "row")
    assert path == tmp_path / "row" / curves.NAME and path.stat().st_size > 0
    assert curves.runs(tmp_path) == [tmp_path / "row"]
    assert curves.plot(tmp_path / "empty_dir_without_reports") is None


def test_old_reports_without_training_scores_still_plot(tmp_path):
    write_run(tmp_path / "old", [2, 3], with_train=False)
    reports = curves.load(tmp_path / "old")
    assert np.isnan(curves.series(reports[0], "train", "valence", "ce")).all()
    assert curves.plot(tmp_path / "old") is not None


def test_mean_curve_needs_half_of_the_models_running():
    mean = curves.mean_curve([np.array([1.0, 2, 3, 4]), np.array([3.0, 4]), np.ones(1)])
    np.testing.assert_allclose(mean[:2], [5 / 3, 3])
    assert np.isnan(mean[2:]).all()  # only 1 of 3 still running from epoch 3
