"""Training curves of cross-validated runs, from each fold's `best.metrics.json`.

`train` records, per epoch, the objective as trained on (on augmented clips,
with dropout and the class weights), the training clips scored again in
evaluation mode, and the validation fold. This plots them for every fold
model under a directory (one seed, or all seeds and folds of a table row):

- thin lines: each fold model;
- thick lines: the mean over the models still training at that epoch, drawn
  while at least half of them are;
- dots: each model's selected (best validation) epoch, on the validation curves;
- dotted gray lines: chance.

There is one row per target. For `classes` the columns are the loss
(balanced cross-entropy; the class-weighted objective has the same
expectation), accuracy, balanced accuracy and AUC. For `regression` they are
the MSE (the objective of the default `--loss mse`), MAE and CCC; for `votes`
and `final`, the cross-entropy and AUC. The objective is drawn in the first
column only.

Writes `curves.png` in each directory. Runs from before the training clips
were scored each epoch show the objective and the validation curves only.

    uv run python -m asd_contextpose.curves checkpoints/new/cls/final/eavf/A
    uv run python -m asd_contextpose.curves --all checkpoints/new
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NAME = "curves.png"
TARGETS = ("valence", "arousal")
# Categorical slots 1-3 of the reference palette, in fixed order.
COLORS = {"objective": "#1baf7a", "train": "#2a78d6", "validation": "#eb6834"}
LABELS = {
    "objective": "Training objective",
    "train": "Training clips",
    "validation": "Validation fold",
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# objective -> columns: (title, metric key per target, chance per target)
COLUMNS = {
    "classes": [
        ("Loss", {"valence": "ce", "arousal": "bce"}, None),
        ("Accuracy", "accuracy", None),
        ("Balanced accuracy", "balanced_accuracy", {"valence": 1 / 3, "arousal": 0.5}),
        ("AUC", "auc", 0.5),
    ],
    "regression": [("MSE", "mse", None), ("MAE", "mae", None), ("CCC", "ccc", 0.0)],
    "binary": [("Cross-entropy", "bce", None), ("AUC", "auc", 0.5)],
}


def objective_of(aggregate: dict) -> str:
    if "mean_loss" in aggregate:
        return "classes"
    return "regression" if "mean_mae" in aggregate else "binary"


def load(directory: Path) -> list[dict]:
    """The reports of the fold models under the directory."""
    return [
        json.loads(path.read_text())
        for path in sorted(directory.rglob("best.metrics.json"))
    ]


def series(report: dict, source: str, target: str, key: str) -> np.ndarray:
    """[epochs] values of one curve, NaN where absent."""
    values = []
    for row in report["history"]:
        if source == "objective":
            loss = row.get("train_objective")
            values.append(loss[TARGETS.index(target)] if loss else None)
        else:
            entry = row.get(source, {}).get("aggregate", {}).get(target, {})
            if key == "mse":  # the objective of `--loss mse`
                rmse = entry.get("rmse")
                values.append(None if rmse is None else rmse**2)
            else:
                values.append(entry.get(key))
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def mean_curve(curves: list[np.ndarray]) -> np.ndarray:
    """Mean over the curves still running, while at least half of them are."""
    length = max(len(c) for c in curves)
    padded = np.full((len(curves), length), np.nan)
    for row, curve in zip(padded, curves):
        row[: len(curve)] = curve
    running = (~np.isnan(padded)).sum(0)
    mean = np.full(length, np.nan)
    keep = running >= max(1, len(curves) / 2)
    mean[keep] = np.nanmean(padded[:, keep], axis=0)
    return mean


def plot(directory: Path, title: str | None = None) -> Path | None:
    """Write the curves of the fold models under the directory; None if none."""
    reports = load(directory)
    if not reports:
        return None
    objective = objective_of(reports[0]["history"][0]["validation"]["aggregate"])
    columns = COLUMNS[objective]
    figure, axes = plt.subplots(
        len(TARGETS),
        len(columns),
        figsize=(3.3 * len(columns), 5.6),
        squeeze=False,
        layout="constrained",
    )
    shown = set()
    for row, target in enumerate(TARGETS):
        for column, (name, keys, chance) in enumerate(columns):
            ax = axes[row, column]
            key = keys[target] if isinstance(keys, dict) else keys
            sources = ["train", "validation"]
            if column == 0:
                sources.insert(0, "objective")
            for source in sources:
                curves = [series(r, source, target, key) for r in reports]
                curves = [c for c in curves if not np.isnan(c).all()]
                if not curves:
                    continue
                color = COLORS[source]
                for curve in curves:
                    epochs = np.arange(1, len(curve) + 1)
                    ax.plot(epochs, curve, color=color, lw=0.6, alpha=0.18)
                mean = mean_curve(curves)
                ax.plot(np.arange(1, len(mean) + 1), mean, color=color, lw=2)
                shown.add(source)
                if source == "validation":
                    best = [
                        (r["best_epoch"], c[r["best_epoch"] - 1])
                        for r, c in zip(reports, curves)
                        if r["best_epoch"] <= len(c)
                    ]
                    ax.scatter(
                        *zip(*best),
                        s=16,
                        color=color,
                        edgecolor="white",
                        linewidth=0.8,
                        zorder=3,
                    )
            level = chance[target] if isinstance(chance, dict) else chance
            if level is not None:
                ax.axhline(level, color=MUTED, lw=1, ls=":", zorder=0)
            ax.set_title(f"{target.capitalize()}: {name}", fontsize=10, color=INK)
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(colors=MUTED, labelsize=8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(GRID)
            if row == len(TARGETS) - 1:
                ax.set_xlabel("Epoch", fontsize=9, color=MUTED)
    handles = [
        plt.Line2D([], [], color=COLORS[s], lw=2, label=LABELS[s])
        for s in COLORS
        if s in shown
    ]
    handles.append(
        plt.Line2D(
            [],
            [],
            color=COLORS["validation"],
            marker="o",
            ls="",
            label="Selected epoch",
        )
    )
    handles.append(plt.Line2D([], [], color=MUTED, ls=":", label="Chance"))
    best = [r["best_epoch"] for r in reports]
    figure.suptitle(
        f"{title or directory.name}: {len(reports)} fold models, selected epoch "
        f"median {int(np.median(best))} (range {min(best)}-{max(best)})",
        fontsize=11,
        color=INK,
    )
    figure.legend(
        handles=handles,
        loc="outside lower center",
        ncol=len(handles),
        frameon=False,
        fontsize=9,
    )
    path = directory / NAME
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)
    return path


def runs(root: Path) -> list[Path]:
    """Directories holding the seeds of a run (`seed*/fold_*`)."""
    return sorted({p.parent.parent for p in root.rglob("seed*/fold_*") if p.is_dir()})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument(
        "--all", action="store_true", help="plot every run under the directories"
    )
    args = parser.parse_args(argv)
    found = (
        [run for root in args.directories for run in runs(root)]
        if args.all
        else args.directories
    )
    for directory in found:
        path = plot(directory)
        print(path or f"{directory}: no fold reports")


if __name__ == "__main__":
    main()
