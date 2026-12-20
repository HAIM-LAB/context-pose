"""Video, motion, multi-level and EmotionCLIP features of the 10-fold videos.

The child is located from each video's own EQFormer face track (`crop_box`
per frame; copies have their own, so a rotated copy's track is rotated): the
shoulder midpoint lies FACE_DROP face-box sides below the face centre and the
shoulder width is FACE_WIDTH times the clip's median face-box side, both
measured on the ASBD clips against their earlier pose tracks (median over 134
clips). Each video gets a track file in the layout of a pose file
(`root_px`, `scale_px`, `frame_time_s`, `fps`, `fps_in`, `n_frames_in`, and the
`flank` of `tenfold.flank_frames`), so the extractors crop exactly as before:
a square of 4.5 shoulder widths, centred 0.9 below the shoulder midpoint,
which is interpolated over frames without a face and median-smoothed. Clips
whose face track follows another person throughout (FULL_FRAME) and clips
with no face at all are cropped to the full frame.

Per video, at the 32 steps of each region:

- one frozen Swin3D-B pass (Kinetics-400) over the 1 s window of every step
  gives `vst` (the last stage averaged over space and time, as
  `video_features`) and, at every other step, the multi-level stage maps;
- `hoghof` (`video_features`), `motion` and the motion-sampled `vst_motion`
  (`motion_features`), and the hand-crafted maps (`multilevel_features`);
- EmotionCLIP `frame_emb` / `video_emb` with the subject box: the shoulders
  +-1 shoulder width across, from 1.5 above the shoulder midpoint (the top of
  the head) to 2 below it (the torso), where a face was seen within MAX_GAP_S.

`tracked` [3, steps] marks steps with a face within 2 frames. Features go to
`data/tenfold/features/<video>.npz` and the multi-level maps to
`data/tenfold/multilevel/<video>.npz`.

    uv run python -m asd_contextpose.tenfold_features --device cuda
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import emotionclip_features as eclip
from . import motion_features, multilevel_features, tenfold
from .face import step_frames
from .multilevel import STAGES
from .video_features import (
    CHILD_DROP,
    CHILD_SIDE,
    WINDOW,
    hog_hof,
    read_windows,
    root_track,
)

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data" / "tenfold"
FACE_DROP, FACE_WIDTH = 0.52, 0.85  # in face-box sides (measured, see above)
FULL_FRAME = {"31_v_HeadBanging_06_seg1_ctx", "v_Spinning_03_ctx"}  # adult tracked
BOX_UP, BOX_DOWN, BOX_HALF = 1.5, 2.0, 1.0  # subject box, in shoulder widths
MAX_GAP_S = 1.0
STEPS = 32
SWIN_BATCH = 1  # windows per Swin pass: fits the shared GPU


def make_track(video: Path, faces: Path) -> dict:
    """Pose-file fields of the face-derived child track of one video."""
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    with np.load(faces) as cache:
        found = cache["face_found"].astype(bool)
        box = cache["crop_box"].astype(np.float64)
        times = cache["time_s"].astype(np.float64)
    frames = len(found)
    side = box[:, 2]
    root = np.stack([box[:, 0] + side / 2, box[:, 1] + side / 2 + FACE_DROP * side], 1)  # fmt: skip
    root[~found] = np.nan
    clip, _ = tenfold.source_name(video.stem)
    if clip in FULL_FRAME or not found.any():
        root[:] = np.nan
    scale = FACE_WIDTH * float(np.median(side[found])) if found.any() else 1.0
    return {
        "root_px": root,
        "scale_px": np.float64(scale),
        "frame_time_s": times,
        "fps": np.float64(fps),
        "fps_in": np.float64(fps),
        "n_frames_in": np.int64(frames),
        "flank": np.int64(tenfold.flank_frames(frames, fps)),
    }


def subject_boxes(track: dict, frames: np.ndarray) -> list:
    """EmotionCLIP subject box per step (region-major), or None."""
    root = track["root_px"]
    smooth = root_track(root)
    found = np.flatnonzero(np.isfinite(root).all(1))
    scale, gap = float(track["scale_px"]), MAX_GAP_S * float(track["fps"])
    boxes = []
    for frame in frames.ravel():
        if smooth is None or np.abs(found - frame).min() > gap:
            boxes.append(None)
            continue
        x, y = smooth[frame]
        boxes.append((x - BOX_HALF * scale, y - BOX_UP * scale, x + BOX_HALF * scale, y + BOX_DOWN * scale))  # fmt: skip
    return boxes


def near_face(root: np.ndarray, frames: np.ndarray, reach: int = 2) -> np.ndarray:
    seen = np.isfinite(root).all(1)
    out = np.zeros(frames.shape, bool)
    for offset in range(-reach, reach + 1):
        out |= seen[np.clip(frames + offset, 0, len(seen) - 1)]
    return out


class SwinVector:
    """`VideoEncoder` interface on the stage encoder: the mean last-stage map."""

    def __init__(self, stages: multilevel_features.StageEncoder):
        self.stages = stages

    def __call__(self, windows: np.ndarray, batch: int = SWIN_BATCH) -> np.ndarray:
        return self.stages(windows, batch)[4].mean((2, 3))


def quiet_worker() -> None:
    """One OpenCV thread per CPU worker process."""
    cv2.setNumThreads(1)


def crop_plan(track: dict, frames: np.ndarray, offsets) -> dict[int, list[tuple]]:
    """Video frame -> (window, slot, centre, side) for windows around each step."""
    root, scale = track["root_px"], float(track["scale_px"])
    fps, last = float(track["fps"]), int(track["n_frames_in"]) - 1
    smooth = root_track(root)
    needs: dict[int, list[tuple]] = {}
    for window, (region, step) in enumerate(np.ndindex(frames.shape)):
        frame = frames[region, step]
        centre = None if smooth is None else smooth[frame] + np.array([0, CHILD_DROP * scale])  # fmt: skip
        middle = min(int(round(track["frame_time_s"][frame] * fps)), last)
        for slot, index in enumerate(offsets(middle, fps, last)):
            needs.setdefault(int(index), []).append((window, slot, centre, CHILD_SIDE * scale))  # fmt: skip
    return needs


def extract(video: Path, track: dict, swin, emotion, pool) -> tuple[dict, dict]:
    """Features and multi-level maps; `pool` runs the per-window CPU work."""
    root = track["root_px"]
    frames = step_frames(len(root), float(track["fps"]), STEPS, int(track["flank"]))
    tracked = near_face(root, frames)
    # The 1 s windows are the middle of the 2 s motion windows (same frames and
    # crops), so the video is decoded once for both.
    plan = crop_plan(track, frames, motion_features.wide_frames)
    wide = read_windows(video, plan, frames.size, motion_features.MOTION_WINDOW)
    half = (motion_features.MOTION_WINDOW - WINDOW) // 2
    windows = np.ascontiguousarray(wide[:, half : half + WINDOW])
    stages = swin.stages(windows, SWIN_BATCH)
    # Multi-level: every other step, as `multilevel_features`.
    keep = np.arange(frames.size).reshape(frames.shape)[:, :: multilevel_features.STRIDE].ravel()  # fmt: skip
    hoghof = pool.map(hog_hof, windows, chunksize=4)
    crafted = pool.map(multilevel_features.handcrafted, windows[keep], stages["filtered"][keep], chunksize=2)  # fmt: skip
    out = {
        "vst": stages[4].mean((2, 3)).reshape(3, STEPS, -1).astype(np.float16),
        "hoghof": np.stack(list(hoghof)).reshape(3, STEPS, -1),
        "tracked": tracked,
    }
    crafted, shape = list(crafted), (3, len(keep) // 3)
    multilevel = {"tracked": tracked[:, :: multilevel_features.STRIDE]}
    for stage in STAGES:
        maps = stages[stage][keep]
        multilevel[f"vst_s{stage}"] = maps.reshape(*shape, *maps.shape[1:]).astype(np.float16)  # fmt: skip
        hc = np.stack([c[stage] for c in crafted])
        multilevel[f"hc_s{stage}"] = hc.reshape(*shape, *hc.shape[1:])
    del windows, stages
    # Motion, as `motion_features.extract_clip`.
    described = list(pool.map(motion_features.motion_descriptor, wide, chunksize=4))
    sampled = np.stack([w[motion_features.motion_slots(e)] for w, (_, e) in zip(wide, described)])  # fmt: skip
    del wide
    out["motion"] = np.stack([d for d, _ in described]).reshape(3, STEPS, -1)
    out["vst_motion"] = swin(sampled).reshape(3, STEPS, -1).astype(np.float16)
    emo = eclip.extract(video, frames, subject_boxes(track, frames), emotion)
    out["eclip_frame"], out["eclip_video"] = emo["frame_emb"], emo["video_emb"]
    return out, multilevel


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--only", default="", help="substring of the video paths")
    parser.add_argument("--limit", type=int, help="stop after this many videos")
    parser.add_argument("--workers", type=int, default=12, help="CPU processes")
    parser.add_argument(
        "--gpu-memory-gb",
        type=float,
        default=2.5,
        help="cap on this process's GPU memory (the GPU is shared)",
    )
    args = parser.parse_args(argv)
    if args.device.startswith("cuda"):
        import torch

        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_gb * 2**30 / total)
    todo = [v for v in tenfold.videos() if args.only in v.as_posix()]
    swin = SwinVector(multilevel_features.StageEncoder("swin3d_b", args.device))
    emotion = eclip.EmotionCLIPEncoder(args.device)
    pool, done = ProcessPoolExecutor(args.workers, initializer=quiet_worker), 0
    for index, video in enumerate(todo, 1):
        relative = video.relative_to(tenfold.DATASET).with_suffix(".npz")
        target = args.output / "features" / relative
        if target.exists():
            continue
        start = time.time()
        track = make_track(video, tenfold.FACES / relative)
        track_path = args.output / "tracks" / relative
        track_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(track_path, **track)
        features, multilevel = extract(video, track, swin, emotion, pool)
        for folder, arrays in (("multilevel", multilevel), ("features", features)):
            path = args.output / folder / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **arrays)  # features last: it marks the video done
        done += 1
        print(f"{index}/{len(todo)} {relative.as_posix()}: tracked "
              f"{features['tracked'].mean():.2f}, {time.time() - start:.0f} s", flush=True)  # fmt: skip
        if args.limit and done >= args.limit:
            break


if __name__ == "__main__":
    main()
