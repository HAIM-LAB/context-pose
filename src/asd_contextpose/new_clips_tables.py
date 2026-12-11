"""Tables of the new_clips runs (`new_clips_runs`): cross-validation and test set.

Labels are `final_valence` / `final_arousal` of Final_videos_ratings_v1.xlsx:
valence negative / neutral (exactly 0) / positive, arousal high (>= 0) / low.
For every row (the rows of tab:eavf, tab:video, tab:motion, tab:variants and
the multi-level experiment) three tables:

* classes, 5-fold cross-validation over the train folder: each clip is scored
  by the fold model that did not see it, and the 5 seeds' class probabilities
  are averaged (the call is the most probable class; AUC uses the averages);
* classes, held-out test folder: the probabilities of all 25 models (5 folds
  x 5 seeds) are averaged;
* regression, cross-validation and test (ensembled the same way): Spearman
  rho, CCC and MAE against the scores.

Valence: balanced accuracy (mean recall of the classes present, 95%
participant-bootstrap interval), macro-F1, the recall of each class and the
mean one-vs-rest AUC. Arousal: accuracy, balanced accuracy, F1 of high, MCC
and AUC. The majority-class row always predicts the training majority
(positive valence, low arousal); the training-median row predicts the
training median score.

    uv run python -m asd_contextpose.new_clips_tables \
        --output reports/new_clips_results.tex --markdown reports/new_clips_results.md

`--only video_cls_cv` (a table label without tab:new_) writes just that table.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from asd_contextpose import eclip_stream_tables as eavf
from asd_contextpose import motion_stream_tables as motion
from asd_contextpose import motion_variant_tables as variants
from asd_contextpose import video_stream_tables as video
from asd_contextpose import votes
from asd_contextpose.new_clips import arousal_class, valence_class
from asd_contextpose.new_clips_runs import HOGHOF_PAIRS, MULTILEVEL_ROWS
from asd_contextpose.regression_table import ccc

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "checkpoints" / "new"
TRAIN = ROOT / "data" / "new_vitpose_face_det_variants" / "train.csv"
SPLITS = (("cv", "predictions"), ("test", "holdout"))
MULTILEVEL_LABELS = {
    "ML": "Swin stage maps (multi-level) only",
    "ML_HOGHOF": "+ HOG-HOF maps",
    "ML_DIFF": "+ frame-difference maps",
    "ML_FILTERS": "+ fixed-filter maps",
    "ML_SIFT": "+ dense SIFT maps",
    "ML_ALL": "+ all hand-crafted maps",
    "ML_HOGHOF_S1": "+ HOG-HOF maps at stage 1 only",
    "ML_HOGHOF_S2": "+ HOG-HOF maps at stage 2 only",
    "ML_HOGHOF_S3": "+ HOG-HOF maps at stage 3 only",
    "ML_HOGHOF_S4": "+ HOG-HOF maps at stage 4 only",
    "ML_HOGHOF_MAX": "+ HOG-HOF maps, max-pooled to the grid",
    "ML_HOGHOF_PCA": "+ HOG-HOF as PCA vectors",
    "ML_ALL_PCA": "+ all hand-crafted as PCA vectors",
    "AV_ML": "Annotation + VLM + Swin stage maps",
    "AV_ML_ALL": "Annotation + VLM + Swin stage maps + all hand-crafted",
    "AF_ML": "Annotation + face + Swin stage maps",
    "AF_ML_ALL": "Annotation + face + Swin stage maps + all hand-crafted",
}


def multilevel_group(name: str) -> str:
    if name.startswith(("AV", "AF")):
        return "Added to the context rows"
    if "_S" in name[3:] or name.endswith(("_MAX", "_PCA")):
        return "HOG-HOF by stage, pooling and form"
    return "Stage maps alone and with each hand-crafted group (all four stages)"


def video_rows() -> list[tuple[str, str, str]]:
    """tab:video rows, each VST row followed by its HOG-HOF twin if one was run."""
    twins = {f"final/video/{vst}": f"final/video/{h}" for h, vst in HOGHOF_PAIRS.items()}  # fmt: skip
    out = []
    for group, streams, suffix, runs in video.ROWS:
        out.append((group, video.label(streams, suffix), runs[0]))
        if runs[0] in twins:
            hoghof = streams.replace("S", "H")
            out.append((group, video.label(hoghof, suffix), twins[runs[0]]))
    return out


def sections() -> list[tuple[str, str, list[tuple[str, str, str]]]]:
    """(key, title, [(group, label, binary run folder)]) per section."""

    def size(streams: str) -> str:
        return ("One stream", "Two streams", "Three streams", "All four")[len(streams) - 1]  # fmt: skip

    return [
        ("eavf", "Pose-free streams: EmotionCLIP, annotation, VLM, face",
         [(size(k), eavf.label(k), runs[0]) for k, runs in eavf.RUNS.items()]),
        ("video", "Video streams: Video Swin and HOG-HOF", video_rows()),
        ("motion", "Motion streams",
         [(g, video.label(s, x, motion.COLUMNS, motion.NAMES), runs[0])
          for g, s, x, runs in motion.ROWS]),
        ("variants", "Motion variants",
         [(g.split(":")[0], label, runs[0]) for g, label, runs in variants.ROWS]),
        ("multilevel", "Multi-level fusion of Swin stage maps with hand-crafted maps",
         [(multilevel_group(n), MULTILEVEL_LABELS[n], f"multilevel/{n}")
          for n in MULTILEVEL_ROWS]),
    ]  # fmt: skip


# ---------------------------------------------------------------------------
# Ensembles


def reports(run: Path) -> list[dict]:
    files = sorted(run.glob("seed*/cv_report.json"))
    if files and len(files) != 5:
        print(f"note: {run} has {len(files)} seeds, not 5", file=sys.stderr)
    return [json.loads(f.read_text()) for f in files]


def probabilities(pred: np.ndarray) -> np.ndarray:
    """[3 valence class probabilities, P(high arousal)] from the 4 logits."""
    z = np.exp(pred[:3] - pred[:3].max())
    return np.r_[z / z.sum(), 1 / (1 + np.exp(-pred[3]))]


def ensemble(seeds: list[dict], key: str, transform=lambda p: p) -> dict:
    """Clip-wise mean of transformed predictions over seeds (and folds)."""
    preds, first = defaultdict(list), {}
    for report in seeds:
        for entry in report[key]:
            clip = Path(entry["path"]).name
            preds[clip].append(transform(np.array(entry["pred"])))
            first.setdefault(clip, entry)
    clips = sorted(preds)
    counts = {len(preds[c]) for c in clips}
    assert len(counts) == 1, f"uneven ensemble: {counts}"
    nan = [np.nan, np.nan]
    return {
        "clips": clips,
        "members": counts.pop(),
        "pred": np.array([np.mean(preds[c], 0) for c in clips]),
        "target": np.array([first[c]["target"] for c in clips], dtype=np.float64),
        "groups": np.array([first[c]["participant_id"] for c in clips]),
        "median": np.array(
            [first[c].get("baselines", {}).get("train_median", nan) for c in clips]
        ),
    }


# ---------------------------------------------------------------------------
# Metrics


def balanced(labels: np.ndarray, calls: np.ndarray) -> float:
    return float(np.mean([(calls[labels == k] == k).mean() for k in np.unique(labels)]))


def valence_metrics(labels, probs, groups, constant: bool) -> dict:
    calls = probs.argmax(1)
    present = [k for k in range(3) if (labels == k).any()]
    f1s = [
        2
        * np.sum((calls == k) & (labels == k))
        / ((calls == k).sum() + (labels == k).sum())  # fmt: skip
        for k in present
    ]
    aucs = [votes.auc(probs[:, k], labels == k) for k in present]
    aucs = [a for a in aucs if a is not None]
    return {
        "balanced_accuracy": balanced(labels, calls),
        "balanced_accuracy_95ci": None
        if constant
        else votes.bootstrap_interval(groups, lambda i: balanced(labels[i], calls[i])),
        "macro_f1": float(np.mean(f1s)),
        "recall": [
            float((calls[labels == k] == k).mean()) if (labels == k).any() else None
            for k in range(3)
        ],
        "auc": 0.5 if constant else (float(np.mean(aucs)) if aucs else None),
    }


def class_scores(probs: np.ndarray, target: np.ndarray, groups, constant=False) -> dict:
    """Metrics of [N, 4] probabilities (3 valence classes, P(high arousal))."""
    v_labels, a_labels = valence_class(target[:, 0]), arousal_class(target[:, 1])
    arousal = eavf.calls_metrics(
        a_labels,
        probs[:, 3] > 0.5,
        None if constant else probs[:, 3],
        None if constant else groups,
    )
    if constant:
        arousal["auc"] = 0.5
    return {
        "valence": valence_metrics(v_labels, probs[:, :3], groups, constant),
        "arousal": arousal,
        "n": len(target),
    }


def regression_scores(pred: np.ndarray, target: np.ndarray) -> dict:
    out = {}
    for index, name in enumerate(("valence", "arousal")):
        p, y = pred[:, index], target[:, index]
        constant = np.allclose(p, p[0])
        out[name] = {
            "spearman": None if constant else eavf.spearman(p, y),
            "ccc": ccc(p, y),
            "mae": float(np.abs(p - y).mean()),
        }
    return out


def evaluate(run: str, root: Path = RUNS) -> dict:
    """Classes and regression metrics, CV and test, of one row's runs."""
    out = {}
    cls, reg = reports(root / "cls" / run), reports(root / "reg" / run)
    for split, key in SPLITS:
        if cls:
            ens = ensemble(cls, key, probabilities)
            out[f"cls_{split}"] = class_scores(
                ens["pred"], ens["target"], ens["groups"]
            )
            out[f"cls_{split}"]["members"] = ens["members"]
        if reg:
            ens = ensemble(reg, key)
            out[f"reg_{split}"] = regression_scores(ens["pred"], ens["target"])
    return out


def references(run: str, train: Path = TRAIN, root: Path = RUNS) -> dict:
    """Majority-class and training-median rows, on the clips of a finished row."""
    with train.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows = [r for r in rows if r.get("version", "original") == "original"]
    labels = np.array([[float(r["final_valence"]), float(r["final_arousal"])] for r in rows])  # fmt: skip
    majority_v = int(np.bincount(valence_class(labels[:, 0]), minlength=3).argmax())
    majority_a = float(arousal_class(labels[:, 1]).mean() > 0.5)
    cls, reg = reports(root / "cls" / run), reports(root / "reg" / run)
    out, counts = {}, {}
    for split, key in SPLITS:
        ens = ensemble(cls, key)
        probs = np.zeros((len(ens["clips"]), 4))
        probs[:, majority_v], probs[:, 3] = 1, majority_a
        out[f"cls_{split}"] = class_scores(probs, ens["target"], ens["groups"], True)
        counts[split] = {
            "n": len(ens["clips"]),
            "valence": np.bincount(
                valence_class(ens["target"][:, 0]), minlength=3
            ).tolist(),  # fmt: skip
            "high_arousal": int(arousal_class(ens["target"][:, 1]).sum()),
        }
        ens = ensemble(reg, key)
        median = (
            ens["median"]
            if split == "cv"
            else np.tile(np.median(labels, 0), (len(ens["clips"]), 1))
        )
        out[f"reg_{split}"] = regression_scores(median, ens["target"])
    out["counts"] = counts
    return out


# ---------------------------------------------------------------------------
# Tables

CLASS_COLUMNS = (  # (metrics path, header, kind)
    (("valence", "balanced_accuracy"), "Bal. acc.", "ci"),
    (("valence", "macro_f1"), "Macro-F1", "number"),
    (("valence", "recall", 0), "Rec. neg.", "percent"),
    (("valence", "recall", 1), "Rec. neu.", "percent"),
    (("valence", "recall", 2), "Rec. pos.", "percent"),
    (("valence", "auc"), "AUC", "number"),
    (("arousal", "accuracy"), "Acc.", "percent"),
    (("arousal", "balanced_accuracy"), "Bal. acc.", "ci"),
    (("arousal", "f1"), "F1", "number"),
    (("arousal", "mcc"), "MCC", "number"),
    (("arousal", "auc"), "AUC", "number"),
)
REGRESSION_COLUMNS = tuple(
    ((split, target, metric), header, "mae" if metric == "mae" else "number")
    for split in ("reg_cv", "reg_test")
    for target in ("valence", "arousal")
    for metric, header in (("spearman", r"$\rho$"), ("ccc", "CCC"), ("mae", "MAE"))
)


def get(metrics: dict, path: tuple):
    value = metrics
    for key in path:
        if value is None:
            return None
        value = value.get(key) if isinstance(value, dict) else value[key]
    return value


def best_values(entries: list[dict], columns) -> dict:
    best = {}
    for path, _, kind in columns:
        if path[-1] == "accuracy":  # never bold: balanced accuracy ranks
            continue
        values = [v for e in entries if (v := get(e, path)) is not None]
        if values and (kind == "mae" or max(values) > 0):  # no bold zero recall
            best[path] = min(values) if kind == "mae" else max(values)
    return best


def cell(value, kind: str, best=None, ci=None, markdown=False) -> str:
    if value is None:
        return "--"
    if kind in ("percent", "ci"):
        text, same = f"{round(100 * value):.0f}%", best is not None and round(100 * value) == round(100 * best)  # fmt: skip
    else:
        digits = 3 if kind == "mae" else 2
        text = f"{round(value, digits) + 0.0:.{digits}f}"
        same = best is not None and round(value, digits) == round(best, digits)
    if not markdown:
        text = text.replace("%", r"\%").replace("-", "$-$")
    if kind == "ci" and ci:
        low, high = round(100 * ci[0]), round(100 * ci[1])
        interval = f" [{low}, {high}]" if markdown else rf"\ci{{{low}}}{{{high}}}"
    else:
        interval = ""
    if same:
        text = f"**{text}**" if markdown else rf"\best{{{text}}}"
    return text + interval


def table_rows(rows, results, refs, split, columns, markdown) -> list[list[str]]:
    """[group or None, label, cells...] rows: references first, then the models."""
    entries = [results[run].get(split) for _, _, run in rows]
    best = best_values([e for e in entries if e], columns)
    out = []

    def cells(metrics, is_model):
        return [
            cell(
                get(metrics, path),
                kind,
                best.get(path) if is_model else None,
                get(metrics, (*path[:-1], f"{path[-1]}_95ci"))
                if kind == "ci"
                else None,
                markdown,
            )
            for path, _, kind in columns
        ]

    reference = "Majority class" if split.startswith("cls") else "Training median"
    if refs.get(split):
        out.append(["References", reference, *cells(refs[split], False)])
    for (group, label, _), entry in zip(rows, entries):
        out.append([group, label, *(cells(entry, True) if entry else ["--"] * len(columns))])  # fmt: skip
    return out


def merged_regression(rows, results, refs) -> tuple[dict, dict]:
    """CV and test regression metrics under one "reg" entry per row."""
    pick = lambda m: {"reg_cv": m.get("reg_cv"), "reg_test": m.get("reg_test")}  # noqa: E731
    return {r: {"reg": pick(results[r])} for *_, r in rows}, {"reg": pick(refs)}


def latex_table(rows, results, refs, split, columns, label, caption) -> str:
    if split == "regression":  # CV and test side by side
        (results, refs), split = merged_regression(rows, results, refs), "reg"
        head = [
            r" & \multicolumn{6}{c}{Cross-validation} & \multicolumn{6}{c}{Test set} \\",
            r"\cmidrule(lr){2-7}\cmidrule(lr){8-13}",
            r" & \multicolumn{3}{c}{Valence} & \multicolumn{3}{c}{Arousal} & \multicolumn{3}{c}{Valence} & \multicolumn{3}{c}{Arousal} \\",  # fmt: skip
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}",
        ]
    else:
        head = [
            r" & \multicolumn{6}{c}{Valence (negative / neutral / positive)} & \multicolumn{5}{c}{Arousal (high / low)} \\",  # fmt: skip
            r"\cmidrule(lr){2-7}\cmidrule(lr){8-12}",
        ]
    data = table_rows(rows, results, refs, split, columns, False)
    width = 1 + len(columns)
    lines = [
        r"\begin{table}[p]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\resizebox{\linewidth}{!}{%",
        rf"\begin{{tabular}}{{l{'r' * len(columns)}}}",
        r"\toprule",
        *head,
        "Streams & " + " & ".join(h for _, h, _ in columns) + r" \\",
    ]
    previous = None
    for group, name, *cells in data:
        if group != previous:
            lines += [
                r"\midrule",
                rf"\multicolumn{{{width}}}{{l}}{{\emph{{{group}}}}} \\",
            ]
            previous = group
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}%", "}", r"\end{table}", ""]
    return "\n".join(lines)


def markdown_table(rows, results, refs, split, columns) -> str:
    if split == "regression":
        (results, refs), split = merged_regression(rows, results, refs), "reg"
        headers = [
            f"{'CV' if s == 'reg_cv' else 'Test'} {t[0].upper()} {m.replace('spearman', 'rho').upper()}"  # fmt: skip
            for (s, t, m), _, _ in columns
        ]
    else:
        headers = [f"{p[0][0].upper()} {h}" for p, h, _ in columns]
    data = table_rows(rows, results, refs, split, columns, True)
    lines = ["| Group | Streams | " + " | ".join(headers) + " |", "|" + "---|" * (2 + len(columns))]  # fmt: skip
    previous = None
    for group, name, *cells in data:
        shown = group if group != previous else ""
        previous = group
        lines.append(f"| {shown} | {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def document(body: str, counts: dict) -> str:
    cv, test = counts["cv"], counts["test"]
    return "\n".join([
        r"\documentclass[11pt]{article}",
        r"\usepackage[a4paper,margin=1.6cm]{geometry}",
        r"\usepackage{booktabs,graphicx,caption}",
        r"\captionsetup{font=small,labelfont=bf,justification=justified,singlelinecheck=false}",
        r"\newcommand{\best}[1]{\textbf{#1}}",
        r"\newcommand{\ci}[2]{\,{\scriptsize[#1,\,#2]}}",
        r"\title{ASD-ContextPose on the new\_clips dataset}",
        r"\author{ASD-ContextPose project}",
        r"\date{\today}",
        r"\begin{document}",
        r"\maketitle",
        r"% Generated by `uv run python -m asd_contextpose.new_clips_tables`.",
        r"\section*{Data and protocol}",
        r"Labels are \texttt{final\_valence} and \texttt{final\_arousal} of "
        r"\texttt{Final\_videos\_ratings\_v1.xlsx}; no other column is used. Valence has three classes "
        r"(negative $<0$, neutral $=0$, positive $>0$) and arousal two (high $\geq 0$, low $<0$). "
        rf"Cross-validation: {cv['n']} clips of the train folder (valence negative / neutral / positive "
        rf"{cv['valence'][0]} / {cv['valence'][1]} / {cv['valence'][2]}; {cv['high_arousal']} high arousal), "
        r"video-grouped 5-fold, 5 seeds, seed probabilities averaged. "
        rf"Test set: {test['n']} clips of the test folder ({test['valence'][0]} / {test['valence'][1]} / "
        rf"{test['valence'][2]}; {test['high_arousal']} high arousal), never used for training or model "
        r"selection, scored by the average of all 25 fold models. Six clips have no prepared features and are "
        r"left out: one is 10\,s long, so the 5\,s pre/post flanks leave no event frames, and in five the "
        r"child is never detected in one of the three regions. The classes objective weights each class by "
        r"its inverse training frequency, so the most probable class is the call. Bold: best model value in "
        r"the column; brackets: 95\% participant-bootstrap interval.",
        "",
        body,
        r"\end{document}",
        "",
    ])  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, default=ROOT / "reports/new_clips_results.tex")  # fmt: skip
    parser.add_argument("--markdown", type=Path, help="also write the tables as Markdown")  # fmt: skip
    parser.add_argument("--json", type=Path, help="also write the metrics as JSON")
    parser.add_argument(
        "--only",
        nargs="+",
        default=(),
        metavar="TABLE",
        help="write only these tables, by label without tab:new_ (e.g. video_cls_cv)",
    )
    args = parser.parse_args(argv)

    wanted = lambda key: any(t.startswith(f"{key}_") for t in args.only)  # noqa: E731
    all_sections = [s for s in sections() if not args.only or wanted(s[0])]
    runs = {run for _, _, rows in all_sections for *_, run in rows}
    results = {run: evaluate(run) for run in sorted(runs)}
    finished = [r for r in sorted(runs) if {"cls_cv", "reg_cv"} <= results[r].keys()]
    refs = references(finished[0])
    latex = []
    markdown = [
        "# ASD-ContextPose on the new_clips dataset\n",
        "Generated by `uv run python -m asd_contextpose.new_clips_tables`. "
        "V = valence (negative / neutral / positive), A = arousal (high >= 0 / low). "
        "Bold: best model value in the column; brackets: 95% participant-bootstrap "
        "interval. See `reports/new_clips_results.tex` for the full captions.\n",
    ]
    counts = refs["counts"]
    tables = (
        ("cls_cv", CLASS_COLUMNS, "classes, 5-fold cross-validation"),
        ("cls_test", CLASS_COLUMNS, "classes, held-out test set"),
        ("regression", REGRESSION_COLUMNS, "regression, cross-validation and test set"),
    )
    for key, title, rows in all_sections:
        latex.append(rf"\clearpage\section*{{{title}}}")
        markdown.append(f"\n## {title}\n")
        for split, columns, name in tables:
            if args.only and f"{key}_{split}" not in args.only:
                continue
            n = counts["cv" if split == "cls_cv" else "test"]["n"]
            clips = f" ({n} clips)" if split != "regression" else ""
            caption = f"{title}: {name}{clips}."
            label = f"tab:new_{key}_{split}"
            latex.append(
                latex_table(rows, results, refs, split, columns, label, caption)
            )
            markdown += [
                f"\n### {name.capitalize()}\n",
                markdown_table(rows, results, refs, split, columns),
            ]
    args.output.write_text(document("\n".join(latex), counts), encoding="utf-8")
    print(f"wrote {args.output}")
    if args.markdown:
        args.markdown.write_text("\n".join(markdown), encoding="utf-8")
        print(f"wrote {args.markdown}")
    if args.json:
        args.json.write_text(json.dumps({"results": results, "references": refs}, indent=1, default=float) + "\n")  # fmt: skip
    missing = [r for r in sorted(runs) if not results[r]]
    if missing:
        print(f"{len(missing)} rows without runs yet", file=sys.stderr)


if __name__ == "__main__":
    main()
