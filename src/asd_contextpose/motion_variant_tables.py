"""Motion-stream variants: camera compensation, flow-free motion, codec vectors, SIFT.

Writes two tables from the 5-seed cross-validation runs already on disk:
binary calls against the final annotation (`--objective final` runs) and
regression of the final annotation (regression-objective runs). Each variant
of `motion_variants` is run alone and added to annotation + face, annotation
+ VLM and VST + HOG-HOF (`checkpoints/variants/{fin,reg}`); the reference rows
are runs of tab:eavf, tab:video and tab:motion. Metrics, ensembling and
references are those of `eclip_stream_tables`.

    uv run python -m asd_contextpose.motion_variant_tables \
        --output reports/motion_variants.tex
"""

import argparse
import json
from pathlib import Path

from asd_contextpose.eclip_stream_tables import (
    ROOT,
    RUNS,
    TARGETS,
    annotators,
    binary,
    document,
    load,
    number,
    percent,
    regression,
)
from asd_contextpose.motion_stream_tables import motion
from asd_contextpose.video_stream_tables import video

# (key, name, description) of each variant stream
VARIANTS = (
    ("MH", "Motion, SIFT camera", "the motion descriptor with the camera removed by SIFT"),
    ("DF", "Frame-difference motion", "the motion layout without optical flow"),
    ("MV", "Codec-vector motion", "the motion layout from the H.264 motion vectors"),
    ("MHI", "Motion history", "motion history and energy images"),
    ("TR", "SIFT trajectories", "matched SIFT keypoints on the child"),
    ("BOW", "SIFT words", "a bag of visual words of the child's SIFT descriptors"),
    ("VD", "Frame-difference-guided VST", "VST on frames sampled by frame differences"),
)
BASES = (
    ("", "alone"),
    ("_AF", "+ annotation + face"),
    ("_AV", "+ annotation + VLM"),
    ("_SH", "+ VST + HOG-HOF"),
)


def variant(name: str) -> tuple[str, str]:
    return f"variants/fin/{name}", f"variants/reg/{name}"


REFERENCE = "Reference rows"
ADDED = "Existing video streams added to annotation + VLM"
# (group, label, (final run, regression run))
ROWS = [
    (REFERENCE, "Annotation + VLM", RUNS["AV"]),
    (REFERENCE, "Annotation + face", RUNS["AF"]),
    (REFERENCE, "VST + HOG-HOF", video("VST_H")),
    (REFERENCE, "Motion only", motion("M")),
    (REFERENCE, "Motion-guided VST only", motion("SM")),
    (REFERENCE, "Annotation + face + motion", motion("M_AF")),
    (REFERENCE, "VST + HOG-HOF + motion", motion("VST_H_M")),
    (ADDED, "Annotation + VLM + VST", variant("VST_AV")),
    (ADDED, "Annotation + VLM + motion", variant("M_AV")),
    (ADDED, "Annotation + VLM + motion-guided VST", variant("SM_AV")),
] + [
    (f"{name}: {description}", label, variant(key + suffix))
    for key, name, description in VARIANTS
    for suffix, label in BASES
]
STREAMS = (
    r"\emph{Variant streams} (\code{asd\_contextpose.motion\_variants}), on the 2\,s child-cropped "
    r"windows of the motion streams (\code{tab:motion}). The camera motion between consecutive frames is "
    r"a similarity transform (a constrained homography) fitted by RANSAC to SIFT matches on the full frame, "
    r"using the matches outside the child's crop when there are at least 12 of them.",
    r"\begin{itemize}",
    r"  \item Motion, SIFT camera (53-d): the motion descriptor M with this camera motion removed from the Farneback flow, instead of the crop's median flow.",
    r"  \item Frame-difference motion (53-d): M's layout without optical flow. Consecutive grey crops are aligned by the camera transform and differenced; the absolute difference gives the cell energies, time course and spectrum, and phase correlation per cell (4$\times$4) gives the vector field for periodicity, direction, rotation and expansion.",
    r"  \item Codec-vector motion (53-d): M's layout computed from the H.264 motion vectors stored in the MP4 (block-wise, read with PyAV), with the SIFT camera motion removed.",
    r"  \item Motion history (32-d): a motion history image (pixels moving now are 1 and fade over the window) and a motion energy image (pixels that moved at all) of the aligned frame differences (Bobick and Davis, 2001), per cell.",
    r"  \item SIFT trajectories (39-d): SIFT keypoints in the child's crop matched between consecutive frames, minus the camera motion: match counts, speed statistics, an 8-bin direction histogram, mean speed per cell, and the spectral band shares and dominant frequencies of the speed.",
    r"  \item SIFT words (64-d): a bag of visual words of the SIFT descriptors in the child's crop over the window, against a 64-word k-means codebook fitted, without labels, on frames of the development videos.",
    r"  \item Frame-difference-guided VST (1024-d): the frozen Video Swin Transformer on 16 frames sampled at equal steps of the aligned frame-difference energy (MGSampler's own motion measure), instead of the flow energy used by VSTm.",
    r"\end{itemize}",
)  # fmt: skip
PROTOCOL = (
    r"Each variant is run alone (no context stream, constant offset), added to annotation + face (event-text "
    r"offset), added to annotation + VLM (the VLM description queries the stream and is also added to the head "
    r"input, \code{--text-skip}, so the annotation + VLM model is kept; event-text offset), and added to VST + "
    r"HOG-HOF (constant offset). Every stream enters with a child-tracked flag and its own temporal encoder. "
    r"153 development clips, video-grouped 5-fold cross-validation with duplicate videos merged, identical "
    r"training settings for every row."
)


def group_lines(results: list, width: int) -> list[str]:
    lines, previous = [], None
    for (group, label, _), cells in results:
        if group != previous:
            lines += [r"\midrule", rf"\multicolumn{{{width}}}{{l}}{{\emph{{{group}}}}} \\"]  # fmt: skip
            previous = group
        lines.append(f"{label} & {cells} \\\\")
    return lines


def binary_table(calls: list, people: dict) -> str:
    keys = ("balanced_accuracy", "f1", "mcc", "auc")
    models = [r for _, r in calls]
    best = {
        (t, k): max(r[t]["model"][k] for r in models if r[t]["model"][k] is not None)
        for t in TARGETS
        for k in keys
    }
    first = models[0]

    def cells(m: dict, target: str, is_model: bool) -> str:
        b = (lambda k: best[(target, k)]) if is_model else (lambda k: None)
        ci = m.get("balanced_accuracy_95ci")
        interval = rf"\ci{{{round(100 * ci[0])}}}{{{round(100 * ci[1])}}}" if ci else ""
        return " & ".join([
            percent(m["accuracy"]),  # never bold: balanced accuracy ranks
            percent(m["balanced_accuracy"], b("balanced_accuracy")) + interval,
            number(m["f1"], 2, b("f1")),
            number(m["mcc"], 2, b("mcc")),
            number(m["auc"], 2, b("auc")),
        ])  # fmt: skip

    def both(entry: dict, key: str, is_model: bool) -> str:
        return " & ".join(cells(entry[t][key], t, is_model) for t in TARGETS)

    def person(target: str) -> str:
        p = people[target]
        return f"{percent(p['accuracy'])} & {percent(p['balanced_accuracy'])} & -- & -- & --"

    n = {t: first[t]["n"] for t in TARGETS}
    pos = {t: first[t]["positives"] for t in TARGETS}
    rows = [(row, both(r, "model", True)) for row, r in calls]
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{\textbf{Motion-stream variants on the binary valence and arousal calls} (cross-validated, "
        r"5-seed ensembles). Each variant changes how the child's motion is measured: camera removal by SIFT, "
        r"no optical flow (frame differences), codec motion vectors, motion history images, SIFT keypoint "
        r"trajectories, SIFT visual words, or VST frames sampled by frame differences. Each is run alone and "
        r"added to annotation + face, annotation + VLM and VST + HOG-HOF. \emph{Reference rows}: earlier runs "
        r"(the EmotionCLIP, video and motion stream tables). Pose is never an input.}",
        r"\label{tab:variants}",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        rf" & \multicolumn{{5}}{{c}}{{Valence: positive vs not ($n{{=}}{n['valence']}$)}} "
        rf"& \multicolumn{{5}}{{c}}{{Arousal: high vs low ($n{{=}}{n['arousal']}$)}} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
        r"Model & Acc. & Bal. acc. & F1 & MCC & AUC & Acc. & Bal. acc. & F1 & MCC & AUC \\",
        r"\midrule",
        rf"Annotators (each vs the other two) & {person('valence')} & {person('arousal')} \\",
        rf"Always majority & {both(first, 'majority', False)} \\",
        rf"Annotation lookup (no network) & {both(first, 'lookup', False)} \\",
        *group_lines(rows, 11),
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\tabledesc{Each row is a ContextPose model given the named input streams.",
        *STREAMS,
        PROTOCOL + " Cross-entropy against the final annotation's binary classes.",
        rf"\emph{{Targets and metrics:}} as in \code{{tab:eavf}}: classes of the final annotation, positive valence / high arousal when its score is $> 0$ (valence: {n['valence']} clips, {pos['valence']} positive; arousal: {n['arousal']} clips, {pos['arousal']} high); the ensemble's call is the majority of the 5 seeds' calls and AUC uses the mean seed score; balanced accuracy with 95\% participant-bootstrap intervals. Bold marks the best model in each column.}}",
        r"\end{table}",
    ]  # fmt: skip
    return "\n".join(lines) + "\n"


def regression_table(reg: list) -> str:
    keys = (("spearman", max), ("ccc", max), ("mae", min), ("ap", max), ("mcc", max))
    models = [r["model"] for _, r in reg]
    best = {
        (t, k): pick(m[t][k] for m in models if m[t][k] is not None)
        for t in TARGETS
        for k, pick in keys
    }
    best["map"] = max(m["map"] for m in models)
    first = reg[0][1]

    def cells(m: dict, is_model: bool) -> str:
        parts = []
        for t in TARGETS:
            for k, _ in keys:
                digits = 3 if k == "mae" else 2
                parts.append(number(m[t][k], digits, best[(t, k)] if is_model else None))
        parts.append(number(m["map"], 3, best["map"] if is_model else None))
        return " & ".join(parts)

    rows = [(row, cells(r["model"], True)) for row, r in reg]
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{\textbf{Motion-stream variants as regression of the final valence and arousal annotation} "
        r"(cross-validated, 5 seeds). Rows as in Table~\ref{tab:variants}. Higher Spearman, CCC, AP, MCC and "
        r"mAP and lower MAE are better.}",
        r"\label{tab:variants_reg}",
        r"\small",
        r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lccccccccccc}",
        r"\toprule",
        r" & \multicolumn{5}{c}{Valence} & \multicolumn{5}{c}{Arousal} & \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
        r"Model & Spearman & CCC & MAE & AP & MCC & Spearman & CCC & MAE & AP & MCC & mAP \\",
        r"\midrule",
        rf"Overall median & {cells(first['median'], False)} \\",
        rf"Annotation lookup (no network) & {cells(first['lookup'], False)} \\",
        *group_lines(rows, 12),
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\tabledesc{Each row is the model of the same row in Table~\ref{tab:variants}, trained to regress the "
        r"final annotation's score ($[-1, 1]$ scale) instead of classifying its sign; predictions are averaged "
        rf"over 5 seeds. {first['n']} development clips; protocol, offsets and metrics as in \code{{tab:eavf\_reg}} "
        r"(AP ranks the clips with a positive final annotation above the rest; MCC compares the signs of "
        r"prediction and label). Bold marks the best model in each column.}",
        r"\end{table}",
    ]  # fmt: skip
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    parser.add_argument("--output", type=Path, default=ROOT / "reports/motion_variants.tex")
    parser.add_argument("--json", type=Path, help="also write the metrics as JSON")
    args = parser.parse_args(argv)

    calls, reg = [], []
    for row in ROWS:
        final_run, reg_run = row[2]
        calls.append((row, binary(load(final_run))))
        reg.append((row, regression(load(reg_run))))
        v, a = calls[-1][1]["valence"]["model"], calls[-1][1]["arousal"]["model"]
        r = reg[-1][1]["model"]
        name = f"{row[0][:24]} | {row[1]}"
        print(
            f"{name:62s} bal V {v['balanced_accuracy']:.3f} A {a['balanced_accuracy']:.3f}"
            f" AUC V {v['auc']:.2f} A {a['auc']:.2f} MCC A {a['mcc']:.2f} | rho V {r['valence']['spearman']:.2f}"
            f" A {r['arousal']['spearman']:.2f} mAP {r['map']:.3f}"
        )  # fmt: skip
    people = annotators(RUNS["A"][0])
    body = binary_table(calls, people) + "\n" + regression_table(reg)
    text = document(body)
    text = text.replace("Stream Ablation without Pose", "Motion-Stream Variants")
    text = text.replace("eclip_stream_tables`", "motion_variant_tables`")
    args.output.write_text(text)
    print(f"wrote {args.output}")
    if args.json:
        payload = {
            "calls": {f"{r[0]} | {r[1]}": c for r, c in calls},
            "regression": {f"{r[0]} | {r[1]}": g for r, g in reg},
            "annotators": people,
        }
        args.json.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
