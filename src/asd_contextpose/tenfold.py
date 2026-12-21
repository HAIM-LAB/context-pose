"""Samples and manifests for the ASBD_Plus_AAD_10Fold dataset.

The dataset (`dataset/ASBD_Plus_AAD_10Fold`) holds 152 clips in ten folds,
`main_10Fold/F1..F10`, four augmented copies of each in `aug_10Fold/Fk`
(colour jitter `_cj`, Gaussian illumination `_grad`, Gaussian noise `_noise`,
rotation `_rot`; removing the suffix gives the original's name) and 38
held-out clips in `test/`. Only data of this dataset is used, except the VLM
embeddings of the ASBD clips, which exist only in `dataset/VLM_embeddings`:

- labels (`final_valence`, `final_arousal`), folds, the four context
  indicators and the subject groups come from the 10-fold sheet;
- the face stream is the EQFormer ViT features of each video
  (`ASBD_Plus_AAD_EQFormer_ViT_Features`, one row per frame, NaN where no face
  was found);
- the VLM embedding is the clip's `clip_embedding` (a copy takes its
  original's, since the scene description does not change).

Each video becomes one sample NPZ, in the layout `PoseDataset` reads:

- `context` [4]: the context indicators (annotation models);
- `text_embedding` [384]: the VLM embedding (text-attention models);
- `pre_face`/`event_face`/`post_face` [steps, 769]: the mean EQFormer
  embedding over the frames of each step that have a face, then a 0/1 column
  that is 0 where none has (those steps are zeros);
- `pre_pose`/`event_pose`/`post_pose`: zeros, as no pose stream is used;
- `target` [2]: the labels;
- with `--streams`, the features of `tenfold_features` as streams
  (`<region>_vst`, `_hoghof`, `_motion`, `_vst_motion` [steps, D + 1]) and as
  the EmotionCLIP subject input (`<region>_eclip` [steps, 513]), each with the
  face-seen flag as the last column; the manifests then carry the absolute
  path of the multi-level maps in a `multilevel` column.

The regions are 5 s before, the event, and 5 s after; in clips too short to
leave 1 s of event between the flanks each region is a third of the clip
(`flank_frames`). `pool.csv` lists the
originals and copies of the ten folds (columns `fold` and `version`), for
`crossval --fold-column fold --test-version original`; `test.csv` lists the
held-out clips.

    uv run python -m asd_contextpose.tenfold --output data/tenfold
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import openpyxl

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "dataset" / "ASBD_Plus_AAD_10Fold"
SHEET = ROOT / "dataset" / "ASBD_plus_AAD_annotated_splited_10Fold_noHAction_v04.xlsx"
WORKSHEET = "ASBD_Plus_AAD_Plus_Youtube"
FACES = DATASET / "ASBD_Plus_AAD_EQFormer_ViT_Features"
VLM = (ROOT / "dataset" / "VLM_embeddings", DATASET / "AAD_Context_Clips_embeddings")
VERSIONS = ("cj", "grad", "noise", "rot")  # augmented copies, by file suffix
FLANK_S = 5.0
MIN_EVENT_S = 1.0
STEPS = 32
FACE_KEY = "eq_embed"
FACE_DIM = 768
TEXT_DIM = 384
POSE_SHAPE = (STEPS, 11, 4)  # unused, but PoseDataset expects pose arrays
LABELS = ("final_valence", "final_arousal")
# Sheet column prefix -> indicator; cells are `value:confidence`.
INDICATORS = {
    "social interaction": "social_interaction",
    "auditory event": "auditory_event",
    "activity/object change": "activity_object_change",
    "visual/media event": "visual_media_event",
}
PHRASES = {
    "social_interaction": "people interact",
    "auditory_event": "a sound is heard",
    "activity_object_change": "an activity or an object in the environment changes",
    "visual_media_event": "a visual or media-related event occurs",
}
NO_EVENT = "No specific environmental event is annotated during the main event clip."
REGIONS = ("pre", "event", "post")
FEATURES = ROOT / "data" / "tenfold" / "features"  # `tenfold_features`
MULTILEVEL = ROOT / "data" / "tenfold" / "multilevel"
STREAMS = ("vst", "hoghof", "motion", "vst_motion")


def source_name(stem: str) -> tuple[str, str]:
    """(original clip name, version) of a video file stem."""
    head, _, suffix = stem.rpartition("_")
    return (head, suffix) if suffix in VERSIONS else (stem, "original")


def event_text(indicators: dict[str, int]) -> str:
    """The deterministic event sentence of the four context indicators."""
    phrases = [PHRASES[k] for k in PHRASES if indicators[k]]
    if not phrases:
        return NO_EVENT
    if len(phrases) == 1:
        joined = phrases[0]
    elif len(phrases) == 2:
        joined = " and ".join(phrases)
    else:
        joined = ", ".join(phrases[:-1]) + ", and " + phrases[-1]
    return f"During the main event, {joined}."


def load_sheet(path: Path = SHEET) -> dict[str, dict]:
    """Clip name -> labels, fold, category, subject group and indicators."""
    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = list(workbook[WORKSHEET].iter_rows(values_only=True))
    header = [str(h) for h in rows[0]]
    index = {name: header.index(name) for name in ("clip_name", "Category", "subject_group", "Fold", *LABELS)}  # fmt: skip
    for prefix in INDICATORS:
        index[prefix] = next(i for i, h in enumerate(header) if h.startswith(prefix))
    clips = {}
    for row in rows[1:]:
        if not row[0]:
            continue
        record = {
            "category": row[index["Category"]],
            "subject_group": row[index["subject_group"]],
            "fold": row[index["Fold"]],
            **{name: float(row[index[name]]) for name in LABELS},
        }
        for prefix, key in INDICATORS.items():
            record[key] = int(str(row[index[prefix]]).split(":", 1)[0])
        clips[str(row[0]).strip()] = record
    return clips


def flank_frames(frames: int, fps: float) -> int:
    """Frames of each flank: 5 s, or a third of a clip too short for that.

    The clips are 5 s + event + 5 s, so the event is what the 5 s flanks leave;
    when that is under MIN_EVENT_S (the clip was cut short) the three regions
    are a third of the clip each.
    """
    flank = round(FLANK_S * fps)
    if frames - 2 * flank >= MIN_EVENT_S * fps:
        return flank
    return frames // 3


def step_bins(start: int, end: int, steps: int = STEPS) -> list[range]:
    """`steps` consecutive, non-empty frame ranges covering [start, end)."""
    edges = np.linspace(start, end, steps + 1)
    out = []
    for low, high in zip(edges[:-1], edges[1:]):
        a = min(int(np.floor(low)), end - 1)
        out.append(range(a, max(int(np.floor(high)), a + 1)))
    return out


def face_regions(features: dict, frames: int, flank: int) -> dict[str, np.ndarray]:
    """[steps, FACE_DIM + 1] per region: mean face embedding per step, then mask."""
    found = features["face_found"].astype(bool)
    embed = features.get(FACE_KEY)
    bounds = ((0, flank), (flank, frames - flank), (frames - flank, frames))
    out = {}
    for region, (start, end) in zip(REGIONS, bounds):
        rows = np.zeros((STEPS, FACE_DIM + 1), np.float32)
        for step, frames_in in enumerate(step_bins(start, end)):
            hits = [f for f in frames_in if found[f]]
            if hits and embed is not None:
                rows[step, :FACE_DIM] = embed[hits].mean(0)
                rows[step, FACE_DIM] = 1.0
        out[f"{region}_face"] = rows
    return out


def vlm_embedding(clip: str) -> np.ndarray:
    for root in VLM:
        for path in (*root.glob(f"*/{clip}.npz"), *root.glob(f"{clip}.npz")):
            with np.load(path) as cache:
                return cache["clip_embedding"].astype(np.float32)
    raise FileNotFoundError(f"no VLM embedding for {clip}")


def stream_arrays(features: Path) -> dict[str, np.ndarray]:
    """Per-region stream inputs [steps, D + 1] from a `tenfold_features` file."""
    out = {}
    with np.load(features) as cache:
        flag = cache["tracked"].astype(np.float32)[..., None]
        sources = {name: cache[name] for name in STREAMS}
        sources["eclip"] = cache["eclip_frame"]
    for name, values in sources.items():
        for index, region in enumerate(REGIONS):
            rows = np.concatenate([values[index].astype(np.float32), flag[index]], 1)
            out[f"{region}_{name}"] = rows
    return out


def videos(root: Path = DATASET) -> list[Path]:
    """Every video of the dataset; an original copied into aug_10Fold is skipped."""
    out = sorted((root / "main_10Fold").glob("F*/*.mp4"))
    out += [
        p
        for p in sorted((root / "aug_10Fold").glob("F*/*.mp4"))
        if source_name(p.stem)[1] != "original"
    ]
    return out + sorted((root / "test").glob("*.mp4"))


def build(
    output: Path, root: Path = DATASET, streams: bool = False
) -> dict[str, list[dict]]:
    sheet = load_sheet()
    manifests: dict[str, list[dict]] = {"pool": [], "test": []}
    vlm: dict[str, np.ndarray] = {}
    for video in videos(root):
        relative = video.relative_to(root).with_suffix("")
        clip, version = source_name(video.stem)
        record = sheet[clip]
        folder = relative.parts[-2] if relative.parts[0] != "test" else "test"
        if record["fold"] != folder:
            raise ValueError(f"{relative}: sheet fold {record['fold']}")
        capture = cv2.VideoCapture(str(video))
        fps = capture.get(cv2.CAP_PROP_FPS)
        capture.release()
        with np.load(FACES / relative.with_suffix(".npz")) as cache:
            features = {k: cache[k] for k in cache.files}
        frames = len(features["face_found"])  # one row per video frame
        flank = flank_frames(frames, fps)
        if clip not in vlm:
            vlm[clip] = vlm_embedding(clip)
        sample = output / "samples" / relative.with_suffix(".npz")
        sample.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            sample,
            context=np.array([record[k] for k in PHRASES], np.float32),
            text_embedding=vlm[clip],
            target=np.array([record[k] for k in LABELS], np.float32),
            **face_regions(features, frames, flank),
            **{f"{r}_pose": np.zeros(POSE_SHAPE, np.float32) for r in REGIONS},
            **(
                stream_arrays(FEATURES / relative.with_suffix(".npz"))
                if streams
                else {}
            ),
        )
        # Rounded first, so the duration agrees with the written endpoints.
        event_start = round(flank / fps, 4)
        event_end = round((frames - flank) / fps, 4)
        part = "test" if folder == "test" else "pool"
        manifests[part].append(
            {
                "path": sample.relative_to(output).as_posix(),
                "participant_id": record["subject_group"],
                "recording_id": clip.removesuffix("_ctx"),
                "split": "test" if part == "test" else "train",
                "needs_review": "false",
                "fold": folder,
                "version": version,
                "source_clip": clip,
                "category": record["category"],
                "event_start": f"{event_start:.4f}",
                "event_end": f"{event_end:.4f}",
                "event_duration": f"{event_end - event_start:.4f}",
                "post_start": f"{event_end:.4f}",
                "post_end": f"{frames / fps:.4f}",
                "event_text": event_text(record),
                **{k: record[k] for k in LABELS},
                **(
                    {
                        "multilevel": (
                            MULTILEVEL / relative.with_suffix(".npz")
                        ).as_posix()
                    }
                    if streams
                    else {}
                ),
            }
        )
    for name, rows in manifests.items():
        if not rows:  # e.g. a partial build without test videos
            continue
        with (output / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return manifests


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "tenfold")
    parser.add_argument(
        "--streams", action="store_true", help="add the `tenfold_features` streams"
    )
    args = parser.parse_args(argv)
    manifests = build(args.output, streams=args.streams)
    for name, rows in manifests.items():
        versions = {}
        for row in rows:
            versions[row["version"]] = versions.get(row["version"], 0) + 1
        print(f"{name}: {len(rows)} samples {versions}")


if __name__ == "__main__":
    main()
