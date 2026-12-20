"""Manifests for the new_clips dataset, labelled by Final_videos_ratings_v1.xlsx.

The dataset is `dataset/new_clips/{train,test}/*.mp4` (137 + 33 clips), and
its labels are the sheet's `final_valence` and `final_arousal` columns; no
other column is used. Every video is byte-identical to the clip of the same
name in `dataset/full_video`, in the same split, so the prepared NPZs (pose,
face, VLM, EmotionCLIP and video streams) are reused: this module writes new
manifests that point at them and carry the new labels, which `PoseDataset`
takes in place of the NPZ's `target`.

The `train` folder is the cross-validation pool and `test` the held-out set.
Clips that `prepare` could not convert have no NPZ and are left out: one is
10 s long, so the 5 s pre/post flanks leave no event frames, and five have a
region in which the child is never detected.

The classes:

- valence: negative (< 0), neutral (exactly 0) or positive (> 0)
- arousal: high (>= 0, so a 0 counts as high) or low (< 0)

    uv run python -m asd_contextpose.new_clips \
        --data data/vitpose_face_det_variants data/vitpose_face_vlm_variants
"""

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import openpyxl

ROOT = Path(__file__).resolve().parents[2]
CLIPS = ROOT / "dataset" / "new_clips"
RATINGS = CLIPS / "Final_videos_ratings_v1.xlsx"
LABELS = ("final_valence", "final_arousal")
VALENCE_CLASSES = ("negative", "neutral", "positive")
# Manifest columns that hold the old annotators' votes; they play no part here.
DROPPED = ("valence_votes", "arousal_votes")


def load_ratings(path: Path = RATINGS) -> dict[str, tuple[float, float]]:
    """Clip name -> (final_valence, final_arousal)."""
    rows = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0]
    rows = list(rows.iter_rows(values_only=True))
    header = list(rows[0])
    columns = [header.index(name) for name in LABELS]
    ratings = {}
    for row in rows[1:]:
        if row[0] is None:
            continue
        values = [row[i] for i in columns]
        if any(not isinstance(v, (int, float)) for v in values):
            raise ValueError(f"{row[0]}: missing {LABELS}")
        ratings[str(row[0]).strip()] = (float(values[0]), float(values[1]))
    return ratings


def videos(root: Path = CLIPS) -> dict[str, str]:
    """Clip name -> split folder (train or test)."""
    return {p.stem: p.parent.name for p in sorted(root.glob("*/*.mp4"))}


def valence_class(valence: np.ndarray) -> np.ndarray:
    """0 negative, 1 neutral, 2 positive."""
    return (np.sign(np.asarray(valence)) + 1).astype(int)


def arousal_class(arousal: np.ndarray) -> np.ndarray:
    """1 high (>= 0), 0 low."""
    return (np.asarray(arousal) >= 0).astype(int)


def write_manifests(source: Path, output: Path, ratings: dict, splits: dict) -> dict:
    """train.csv (the train folder) and test.csv beside the source's NPZs."""
    rows, fields = [], []
    for manifest in sorted(source.glob("*.csv")):
        if manifest.stem not in ("train", "val", "test"):
            continue
        with manifest.open(newline="") as handle:
            reader = csv.DictReader(handle)
            fields += [f for f in reader.fieldnames if f not in fields]
            for row in reader:
                row["path"] = str((source / row["path"]).resolve())
                rows.append(row)
    fields = [f for f in fields if f not in DROPPED] + list(LABELS)
    by_clip = {Path(r["path"]).stem: r for r in rows}
    missing = sorted(set(splits) - set(by_clip))
    output.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ("train", "test"):
        kept = []
        for clip in sorted(c for c, s in splits.items() if s == split):
            if clip not in by_clip:
                continue
            row = {k: v for k, v in by_clip[clip].items() if k not in DROPPED}
            row["path"] = os.path.relpath(row["path"], output).replace(os.sep, "/")
            row["split"] = split
            row["needs_review"] = "false"
            row.update(zip(LABELS, (repr(v) for v in ratings[clip])))
            kept.append(row)
        with (output / f"{split}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fields)
            writer.writeheader()
            writer.writerows(kept)
        counts[split] = len(kept)
    return {"counts": counts, "missing": missing}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--prefix", default="new_")
    args = parser.parse_args(argv)
    ratings, splits = load_ratings(), videos()
    if set(splits) - set(ratings):
        parser.error(f"videos without ratings: {sorted(set(splits) - set(ratings))}")
    for source in args.data:
        output = source.parent / f"{args.prefix}{source.name}"
        result = write_manifests(source, output, ratings, splits)
        print(f"{output}: {result['counts']}; no NPZ for {result['missing']}")


if __name__ == "__main__":
    main()
