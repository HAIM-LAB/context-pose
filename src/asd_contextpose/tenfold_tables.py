"""Tables and confusion matrices of the ASBD_Plus_AAD_10Fold runs (`tenfold_runs`).

For every row three tables, in the layout of `new_clips_tables`:

* classes, 10-fold cross-validation: each of the 152 fold clips is scored by
  the model of the run that tested its fold, and the 5 seeds' class
  probabilities are averaged;
* classes, held-out test set: the 38 `test` clips, scored by the average of
  all 50 models (10 runs x 5 seeds);
* regression, cross-validation and test (ensembled the same way).

Only balanced accuracy (and the other non-accuracy columns) is bold. The
confusion matrices of the classes calls (3 x 3 valence, 2 x 2 arousal; each
cell shaded by its share of the true class) go to one figure per split and to
the Markdown file.

    uv run python -m asd_contextpose.tenfold_tables \
        --output reports/tenfold_results.tex --markdown reports/tenfold_results.md \
        --figures reports/figures
"""

import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from asd_contextpose import new_clips_tables as nct  # noqa: E402
from asd_contextpose.new_clips import arousal_class, valence_class  # noqa: E402
from asd_contextpose.tenfold_runs import OUTPUT, ROWS, STREAM_ROWS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
POOL = ROOT / "data" / "tenfold" / "pool.csv"
NAMES = {"A": "annotation", "V": "VLM", "F": "face"}
SIZES = ("One stream", "Two streams", "All three")
VALENCE = ("negative", "neutral", "positive")
AROUSAL = ("high", "low")
# Sequential blue ramp (steps 100-700), light = small share of the true class.
RAMP = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b")
INK, MUTED = "#1f1f1e", "#6b6a66"
NEW_NAMES = {
    "E": "EmotionCLIP",
    "S": "VST",
    "H": "HOG-HOF",
    "M": "Motion descriptor",
    "ML": "Multi-level (Swin stage maps + hand-crafted maps)",
}
STREAM_GROUPS = {
    "": "Alone",
    "AV": "Added to annotation + VLM",
    "AF": "Added to annotation + face",
}
# How each new input is computed; printed with the section's first table.
INPUTS = (
    "Inputs, all on a square crop of 4.5 shoulder widths around the child, placed "
    "from the EQFormer face track (full frame where the track follows another "
    "person throughout): EmotionCLIP = frozen EmotionCLIP ViT-B/32 frame "
    "embeddings with a subject mask over the child (subject input); VST = frozen "
    "Kinetics-400 Video Swin Transformer (Swin3D-B), last stage averaged over a "
    "1 s window of 16 frames at 15 fps; HOG-HOF = histograms of oriented "
    "gradients of the window's middle frame and of Farneback optical flow over "
    "the window with the crop's median flow (camera motion) removed, on a 4 x 4 "
    "grid; Motion descriptor = Farneback dense optical flow over a 2 s window "
    "(32 frames at 15 fps) of the grey 96 px crop, with each frame pair's median "
    "flow (camera motion and whole-body drift) removed, summarised as per-cell "
    "motion energy, a time-exposure image, the energy time course and its "
    "spectral band shares and dominant frequency, flow direction, curl and "
    "divergence, and the removed camera motion; Multi-level = the four Swin3D-B "
    "stage maps with spatially aligned hand-crafted maps (HOG, HOF, frame "
    "difference, fixed Sobel / Laplacian / Gabor filters, dense SIFT), fused by "
    "per-stage adapters."
)
STREAM_NOTE = (
    f"{INPUTS} Rows with multi-level maps train slowly on the shared GPU, so "
    "they have fewer seeds (multi-level alone 2, the others 1; all other rows "
    "5) and no regression models."
)
MULTILEVEL_NOTE = (
    "Each row is one seed (10 fold models; 10 on the test set), as the "
    "multi-level maps train slowly (+ all hand-crafted maps: 2 seeds for "
    "classes); all other sections average 5 seeds."
)


# The EQFormer face track follows another person in these clips (checked
# visually); their face features are used as provided.
LIMITATION = (
    "The EQFormer face features are used as provided. In some clips the face "
    "track follows another person: an adult throughout in "
    "31_v_HeadBanging_06_seg1 and v_Spinning_03 (test), whose child crops are "
    "therefore the full frame; switching between people in v_Head_banging_41, "
    "175_v_Spinning_62 (test), 21_v_ArmFlapping_21_seg1 and "
    "126_v_HeadBanging_39_seg2; the back of the child's head in the "
    "100_v_ArmFlapping_50 segments; and 116_v_HeadBanging_31_0_seg1 cuts "
    "between two scenes."
)


def label(streams: str) -> str:
    text = " + ".join(NAMES[s] for s in streams)
    return text[0].upper() + text[1:] + (" only" if len(streams) == 1 else "")


def stream_label(name: str) -> tuple[str, str]:
    """(group, label) of a STREAM_ROWS name."""
    if name.startswith("ALL"):
        return "All streams", "All: EmotionCLIP + VST + HOG-HOF + motion + multi-level + annotation + VLM + face"  # fmt: skip
    new, _, context = name.partition("_")
    added = {"AV": " + annotation + VLM", "AF": " + annotation + face"}.get(context, "")
    return STREAM_GROUPS[context], NEW_NAMES[new] + added


def sections() -> list[tuple[str, str, list[tuple[str, str, str]], str]]:
    """(key, title, [(group, label, run folder)], caption note) per section."""
    eavf = [(SIZES[len(k) - 1], label(k), k) for k in ROWS]
    streams = [("First-stage references", label(k), k) for k in ("AV", "AF", "AVF")]
    streams += [(*stream_label(k), f"streams/{k}") for k in STREAM_ROWS]
    return [
        ("avf", "Annotation, VLM and face streams", eavf, ""),
        (
            "streams",
            "EmotionCLIP, video, motion and multi-level streams",
            streams,
            STREAM_NOTE,
        ),  # fmt: skip
    ]


MOTION_ONE = "Added to one stream"
SWIN, SWIN_ALL = "Swin stage maps", "Swin stage maps + all hand-crafted"
# tenfold_runs.DERIVED rows: section -> [(row run it follows, group, label, run)].
EXTRA_ROWS = {
    "video": [
        (
            "final/video/VST_AVF",
            "Added to the best rows",
            "Annotation + VLM + face + HOG-HOF",
            "final/video/H_AVF",
        ),  # fmt: skip
    ],
    "motion": [
        ("motion/fin/E_M", None, "EmotionCLIP + motion-guided VST", "motion/fin/E_SM"),
        ("motion/fin/E_SM", MOTION_ONE, "Annotation + motion", "motion/fin/M_A"),
        (
            "motion/fin/M_A",
            MOTION_ONE,
            "Annotation + motion-guided VST",
            "motion/fin/SM_A",
        ),  # fmt: skip
        ("motion/fin/SM_A", MOTION_ONE, "Face + motion", "motion/fin/M_F"),
        ("motion/fin/M_F", MOTION_ONE, "Face + motion-guided VST", "motion/fin/SM_F"),
        ("motion/fin/SM_F", MOTION_ONE, "VLM + motion", "motion/fin/M_V"),
        ("motion/fin/M_V", MOTION_ONE, "VLM + motion-guided VST", "motion/fin/SM_V"),
        (
            "motion/fin/E_M_AF",
            None,
            "EmotionCLIP + annotation + face + motion-guided VST",
            "motion/fin/E_SM_AF",
        ),  # fmt: skip
        (
            "motion/fin/M_AVF",
            None,
            "Annotation + VLM + face + motion-guided VST",
            "motion/fin/SM_AVF",
        ),  # fmt: skip
    ],
    "multilevel": [
        (after, MOTION_ONE, f"{name} + {maps}", f"multilevel/{c}_{suffix}")
        for after, (c, name), (suffix, maps) in zip(
            ["multilevel/ML_ALL_PCA"]
            + [f"multilevel/{c}_{s}" for c in "EAFV" for s in ("ML", "ML_ALL")][
                :-1
            ],  # fmt: skip
            [
                (c, n)
                for c, n in zip("EAFV", ("EmotionCLIP", "Annotation", "Face", "VLM"))
                for _ in (0, 1)
            ],  # fmt: skip
            [("ML", SWIN), ("ML_ALL", SWIN_ALL)] * 4,
        )
    ],
}


def with_extra(
    key: str, rows: list[tuple[str, str, str]]
) -> list[tuple[str, str, str]]:
    """Insert a section's EXTRA_ROWS after the rows they follow (group None = theirs)."""
    rows = list(rows)
    for after, group, name, run in EXTRA_ROWS.get(key, []):
        at = next(i for i, row in enumerate(rows) if row[2] == after)
        rows.insert(at + 1, (group or rows[at][0], name, run))
    return rows


def full_sections() -> list[tuple[str, str, list[tuple[str, str, str]], str]]:
    """The new_clips report's sections and rows on the 10-fold runs (`--set full`)."""
    from asd_contextpose.tenfold_runs import full_folders

    folders, out = full_folders(), []
    for key, title, rows in nct.sections():
        if key == "variants":  # their features are not extracted for this dataset
            continue
        rows = with_extra(key, rows)
        note = {"video": INPUTS, "motion": INPUTS, "multilevel": MULTILEVEL_NOTE}.get(
            key, ""
        )
        out.append((key, title, [(g, name, folders[run]) for g, name, run in rows], note))  # fmt: skip
    return out


def calls(run: str, split: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Ensembled classes probabilities and targets of a row on one split."""
    seeds = nct.reports(OUTPUT / "cls" / run)
    if not seeds:
        return None
    ens = nct.ensemble(seeds, dict(nct.SPLITS)[split], nct.probabilities)
    return ens["pred"], ens["target"]


def confusion(probs: np.ndarray, target: np.ndarray) -> dict[str, np.ndarray]:
    """Counts [true, predicted]: valence (neg, neu, pos), arousal (high, low)."""
    v_true, v_pred = valence_class(target[:, 0]), probs[:, :3].argmax(1)
    a_true = 1 - arousal_class(target[:, 1])  # 0 = high, 1 = low
    a_pred = (probs[:, 3] <= 0.5).astype(int)
    out = {"valence": np.zeros((3, 3), int), "arousal": np.zeros((2, 2), int)}
    np.add.at(out["valence"], (v_true, v_pred), 1)
    np.add.at(out["arousal"], (a_true, a_pred), 1)
    return out


def draw(ax, counts: np.ndarray, classes: tuple[str, ...], title: str) -> None:
    totals = counts.sum(1, keepdims=True)
    share = np.divide(counts, totals, out=np.zeros(counts.shape), where=totals > 0)
    cmap = LinearSegmentedColormap.from_list("ramp", RAMP)
    ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
    for (i, j), n in np.ndenumerate(counts):
        colour = "white" if share[i, j] > 0.55 else INK
        ax.text(j, i, f"{n}\n{share[i, j]:.0%}", ha="center", va="center",
                fontsize=8, color=colour)  # fmt: skip
    ax.set_xticks(range(len(classes)), classes, fontsize=7, color=MUTED)
    ax.set_yticks(range(len(classes)), classes, fontsize=7, color=MUTED)
    ax.set_xlabel("predicted", fontsize=7, color=MUTED)
    ax.set_ylabel("true", fontsize=7, color=MUTED)
    ax.set_title(title, fontsize=8, color=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)


def confusion_figure(rows, matrices: dict, split: str, path: Path) -> None:
    shown = [(name, run) for _, name, run in rows if run in matrices]
    fig, axes = plt.subplots(
        len(shown), 2, figsize=(5.2, 2.6 * len(shown)), squeeze=False,
        gridspec_kw={"width_ratios": [3, 2]},
    )  # fmt: skip
    for (name, run), (left, right) in zip(shown, axes):
        # Long row names wrap so neighbouring panel titles do not collide.
        draw(left, matrices[run]["valence"], VALENCE, textwrap.fill(f"{name}: valence", 40))  # fmt: skip
        draw(right, matrices[run]["arousal"], AROUSAL, textwrap.fill(f"{name}: arousal", 26))  # fmt: skip
    where = "10-fold cross-validation (152 clips)" if split == "cv" else "held-out test set (38 clips)"  # fmt: skip
    # The title and its room are fixed in inches, as the figure grows with rows.
    inches = fig.get_figheight()
    fig.suptitle(f"Confusion matrices, {where}", fontsize=9, color=INK, y=1 - 0.1 / inches, va="top")  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.4 / inches))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def confusion_markdown(rows, matrices: dict) -> str:
    lines = [
        "| Streams | V neg → neg / neu / pos | V neu → | V pos → | A high → high / low | A low → |",
        "|---|---|---|---|---|---|",
    ]  # fmt: skip
    for _, name, run in rows:
        if run not in matrices:
            continue
        m = matrices[run]
        cells = [" / ".join(map(str, r)) for r in m["valence"]]
        cells += [" / ".join(map(str, r)) for r in m["arousal"]]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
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
        r"\title{ASD-ContextPose on ASBD\_Plus\_AAD\_10Fold}",
        r"\author{ASD-ContextPose project}",
        r"\date{\today}",
        r"\begin{document}",
        r"\maketitle",
        r"% Generated by `uv run python -m asd_contextpose.tenfold_tables`.",
        r"\section*{Data and protocol}",
        r"Labels are \texttt{final\_valence} and \texttt{final\_arousal} of the 10-fold sheet. Valence has "
        r"three classes (negative $<0$, neutral $=0$, positive $>0$) and arousal two (high $\geq 0$, low $<0$). "
        rf"Cross-validation: the {cv['n']} clips of the ten folds (valence negative / neutral / positive "
        rf"{cv['valence'][0]} / {cv['valence'][1]} / {cv['valence'][2]}; {cv['high_arousal']} high arousal), "
        r"fixed folds: run $k$ tests the original clips of fold $F_{11-k}$, validates on $F_{10-k}$ "
        r"($F_{10}$ for run 10) and trains on the other eight; training and validation use each clip and "
        r"its four augmented copies (colour jitter, Gaussian illumination, Gaussian noise, rotation). "
        r"5 seeds, seed probabilities averaged. "
        rf"Test set: the {test['n']} clips of the \texttt{{test}} folder ({test['valence'][0]} / "
        rf"{test['valence'][1]} / {test['valence'][2]}; {test['high_arousal']} high arousal), never used "
        r"for training or model selection, scored by the average of all 50 models. Inputs: the four "
        r"context indicators of the sheet (annotation), the VLM scene-description embedding, and the "
        r"EQFormer ViT face embedding averaged over the frames of each step that have a face (masked "
        r"where none has). The regions are the 5\,s before the event, the event, and the 5\,s after; the "
        r"three clips too short to leave 1\,s of event are split into thirds. The classes objective "
        r"weights each class by its inverse training frequency. Bold: best model value in the column "
        r"(never plain accuracy); brackets: 95\% participant-bootstrap interval.",
        "",
        r"\paragraph{Known limitation.} " + LIMITATION.replace("_", r"\_"),
        "",
        body,
        r"\end{document}",
        "",
    ])  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--set", choices=("core", "full"), default="core",
                        help="full: the new_clips report's rows (tenfold_runs --set full)")  # fmt: skip
    parser.add_argument("--output", type=Path, help="default reports/tenfold[_full]_results.tex")  # fmt: skip
    parser.add_argument(
        "--markdown", type=Path, help="default: the .md beside --output"
    )
    parser.add_argument("--figures", type=Path, default=ROOT / "reports/figures")
    parser.add_argument("--json", type=Path, help="also write the metrics as JSON")
    args = parser.parse_args(argv)
    stem = "tenfold" if args.set == "core" else "tenfold_full"
    args.output = args.output or ROOT / f"reports/{stem}_results.tex"
    args.markdown = args.markdown or args.output.with_suffix(".md")

    all_sections = sections() if args.set == "core" else full_sections()
    runs = sorted({run for _, _, rows, _ in all_sections for *_, run in rows})
    results = {run: nct.evaluate(run, OUTPUT) for run in runs}
    finished = [r for r in runs if {"cls_cv", "reg_cv"} <= results[r].keys()]
    if not finished:
        sys.exit("no row has finished classes and regression runs yet")
    refs = nct.references(finished[0], POOL, OUTPUT)
    counts = refs["counts"]
    matrices = {"cv": {}, "test": {}}
    for run in runs:
        for split in matrices:
            got = calls(run, split)
            if got is not None:
                matrices[split][run] = confusion(*got)
    latex = []
    markdown = [
        "# ASD-ContextPose on ASBD_Plus_AAD_10Fold\n",
        "Generated by `uv run python -m asd_contextpose.tenfold_tables`. "
        "V = valence (negative / neutral / positive), A = arousal (high >= 0 / low). "
        "Bold: best model value in the column (never plain accuracy); brackets: 95% "
        f"participant-bootstrap interval. See `reports/{stem}_results.tex` for the protocol.\n",
        f"**Known limitation.** {LIMITATION}\n",
    ]
    tables = (
        ("cls_cv", nct.CLASS_COLUMNS, "classes, 10-fold cross-validation"),
        ("cls_test", nct.CLASS_COLUMNS, "classes, held-out test set"),
        ("regression", nct.REGRESSION_COLUMNS, "regression, CV and test set"),
    )
    args.figures.mkdir(parents=True, exist_ok=True)
    for key, title, rows, note in all_sections:
        latex.append(rf"\clearpage\section*{{{title}}}")
        markdown.append(f"\n## {title}\n" + (f"\n{note}\n" if note else ""))
        for split, columns, name in tables:
            n = counts["cv" if split == "cls_cv" else "test"]["n"]
            clips = f" ({n} clips)" if split != "regression" else ""
            caption = f"{title}: {name}{clips}."
            if note and split == "cls_cv":  # the section's first table
                caption += " " + note
            latex.append(
                nct.latex_table(
                    rows, results, refs, split, columns,
                    f"tab:{stem}_{key}_{split}", caption,
                )
            )  # fmt: skip
            markdown += [
                f"\n### {name.capitalize()}\n",
                nct.markdown_table(rows, results, refs, split, columns),
            ]
            if split.startswith("cls"):
                part = split.removeprefix("cls_")
                figure = args.figures / f"{stem}_{key}_confusion_{part}.png"
                confusion_figure(rows, matrices[part], part, figure)
                markdown += [
                    f"\nConfusion matrices (rows true, columns predicted): "
                    f"`{figure.relative_to(ROOT).as_posix()}`\n",
                    confusion_markdown(rows, matrices[part]),
                ]
                latex.append(
                    rf"\begin{{figure}}[p]\centering\includegraphics[width=0.75\linewidth]"
                    rf"{{{figure.relative_to(args.output.parent).as_posix()}}}"
                    rf"\caption{{{title}: confusion matrices, {name.split(', ')[1]} (rows true, "
                    r"columns predicted; shade = share of the true class).}\end{figure}"
                )  # fmt: skip
    args.output.write_text(document("\n".join(latex), counts), encoding="utf-8")
    args.markdown.write_text("\n".join(markdown), encoding="utf-8")
    print(f"wrote {args.output} and {args.markdown}")
    if args.json:
        payload = {"results": results, "references": refs,
                   "confusion": {s: {r: {k: v.tolist() for k, v in m.items()} for r, m in ms.items()} for s, ms in matrices.items()}}  # fmt: skip
        args.json.write_text(json.dumps(payload, indent=1, default=float) + "\n")
    missing = [r for r in runs if not results[r]]
    if missing:
        print(f"{len(missing)} rows without runs yet: {missing}", file=sys.stderr)


if __name__ == "__main__":
    main()
