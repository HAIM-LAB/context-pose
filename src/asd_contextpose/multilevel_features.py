"""Multi-level features: frozen Video Swin stage maps and aligned hand-crafted maps.

For the `multilevel` model (`asd_contextpose.multilevel`). The windows are the
VST stream's (`video_features`): WINDOW frames at RATE fps around a step,
cropped to the child at CROP pixels, here at every other one of the 32 steps
of each region (16 windows per region).

The frozen Kinetics-400 Swin3D-B sees each window and its four stages give
maps on grids of 56, 28, 14 and 7 cells (4, 8, 16 and 32 pixels of the crop
per cell); each stage map is averaged over time and stored on GRID cells
(average pooling 4x and 2x for stages 1 and 2, none for 3 and 4), so a stored
cell always covers the same square of the crop.

The hand-crafted maps are computed on the crop and summarised per native cell
of each stage, so stage k sees them at its own scale, then pooled to the
same stored grid as the stage map. Their channels (GROUPS):

- hog: 9-bin unsigned gradient-orientation histogram of the middle frame,
  magnitude-weighted, Hellinger-normalised per native cell
- hof: 8-bin flow-direction histogram over the window's frame pairs
  (Farneback flow with each pair's median flow, i.e. camera motion, removed),
  Hellinger-normalised per native cell, plus the cell's log mean flow magnitude
- diff: log mean absolute frame difference over the window's frame pairs
- filters: fixed kernels on an image pyramid, one octave per stage (stage k
  filters the crop downsampled 2^(k-1) times, so a native cell is always 4
  pixels of its level): Sobel magnitude and |Laplacian| (3x3) and Gabor
  energy at 4 orientations and 2 wavelengths (7x7, lambda 4; 11x11, lambda 6)
  on the middle frame; Sobel magnitude and |Laplacian| of the mean frame
  difference; and Sobel magnitude and |Laplacian| (3x3) of the stage-1 Swin
  map (per channel, averaged over channels), resized to the stage's grid
- sift: dense SIFT of the middle frame at every native cell centre (keypoint
  size two cells), its 4x4 spatial cells summed into 2x2 (32-d) and
  RootSIFT-normalised
- hoghof_max: hog and hof (with the flow magnitude) again, max- rather than
  average-pooled to the grid

Writes one NPZ per clip (float16 maps):

    vst_s{k}  [3, 16, C_k, G_k, G_k]   C = 128, 256, 512, 1024; G = 14, 14, 14, 7
    hc_s{k}   [3, 16, HANDCRAFTED, G_k, G_k]
    tracked   [3, 16]

    uv run python -m asd_contextpose.multilevel_features --device cuda --shard 0/4
    uv run python -m asd_contextpose.multilevel_features --link \
        data/new_vitpose_face_det_variants data/new_mlf_det
"""

import argparse
import csv
import os
from pathlib import Path

import cv2
import numpy as np

from .face import step_frames
from .multilevel import GRID, NATIVE, STAGES
from .new_clips import CLIPS, videos
from .video_features import (
    BACKBONES,
    CHILD_DROP,
    CHILD_SIDE,
    CROP,
    KINETICS_MEAN,
    KINETICS_STD,
    read_windows,
    root_track,
    window_frames,
)

STEPS, STRIDE = 32, 2  # every other of the 32 steps: WINDOWS per region
HOG_BINS, HOF_BINS = 9, 8
GABOR = ((7, 4.0), (11, 6.0))  # kernel size, wavelength (sigma = wavelength / 2)
ORIENTATIONS = 4
SIFT_CELLS = 2  # keypoint size in native cells
EPS = 1e-6


def cell_sum(values: np.ndarray, cells: int) -> np.ndarray:
    """[..., S, S] -> [..., cells, cells] sums over equal square blocks."""
    side = values.shape[-1]
    k = side // cells
    shape = values.shape[:-2] + (cells, k, cells, k)
    return values.reshape(shape).sum((-3, -1))


def pool(values: np.ndarray, cells: int, mode: str = "mean") -> np.ndarray:
    """[K, n, n] -> [K, cells, cells] by average or max pooling."""
    n = values.shape[-1]
    if n == cells:
        return values
    k = n // cells
    blocks = values.reshape(values.shape[0], cells, k, cells, k)
    return blocks.max((2, 4)) if mode == "max" else blocks.mean((2, 4))


def histogram(magnitude, angle, bins: int, period: float, cells: int) -> np.ndarray:
    """[bins, cells, cells] magnitude-weighted orientation histograms per cell."""
    side = magnitude.shape[-1]
    index = np.floor(angle / period * bins).astype(int) % bins
    cell = np.arange(side) * cells // side
    where = cell[:, None] * cells + cell[None, :]
    flat = (index * cells * cells + where).ravel()
    counts = np.bincount(flat, magnitude.ravel(), minlength=bins * cells * cells)
    return counts.reshape(bins, cells, cells)


def hellinger(hist: np.ndarray) -> np.ndarray:
    """L1-normalise over the first axis, then square root."""
    return np.sqrt(hist / (hist.sum(0, keepdims=True) + EPS))


def gradients(image: np.ndarray, size: int = 1) -> tuple[np.ndarray, np.ndarray]:
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=size)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=size)
    return gx, gy


def gabor_bank() -> list[np.ndarray]:
    kernels = []
    for size, wavelength in GABOR:
        for i in range(ORIENTATIONS):
            theta = np.pi * i / ORIENTATIONS
            kernel = cv2.getGaborKernel(
                (size, size), wavelength / 2, theta, wavelength, 0.5, 0
            )
            kernels.append((kernel - kernel.mean()).astype(np.float32))
    return kernels


GABORS = gabor_bank()


def filter_maps(grey: np.ndarray, difference: np.ndarray) -> np.ndarray:
    """[12, H, W] fixed-filter energies of a frame and of a frame difference."""
    gx, gy = gradients(grey, 3)
    maps = [np.hypot(gx, gy), np.abs(cv2.Laplacian(grey, cv2.CV_32F, ksize=3))]
    maps += [np.abs(cv2.filter2D(grey, cv2.CV_32F, k)) for k in GABORS]
    dx, dy = gradients(difference, 3)
    maps += [np.hypot(dx, dy), np.abs(cv2.Laplacian(difference, cv2.CV_32F, ksize=3))]
    return np.stack(maps)


SIFT = None


def dense_sift(grey: np.ndarray, cells: int) -> np.ndarray:
    """[32, cells, cells] reduced RootSIFT at the cell centres of a uint8 frame."""
    global SIFT
    if SIFT is None:
        SIFT = cv2.SIFT_create()
    side = grey.shape[0]
    step = side / cells
    pad = int(2 * SIFT_CELLS * step)
    padded = cv2.copyMakeBorder(grey, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    centres = (np.arange(cells) + 0.5) * step + pad
    keypoints = [
        cv2.KeyPoint(float(x), float(y), float(SIFT_CELLS * step))
        for y in centres
        for x in centres
    ]
    kept, descriptors = SIFT.compute(padded, keypoints)
    if len(kept) != len(keypoints):
        raise ValueError(f"SIFT kept {len(kept)} of {len(keypoints)} keypoints")
    # 128 = 4 x 4 spatial cells x 8 orientations; sum the spatial cells into 2 x 2.
    d = descriptors.reshape(-1, 2, 2, 2, 2, 8).sum((2, 4)).reshape(-1, 32)
    d = np.sqrt(d / (d.sum(1, keepdims=True) + EPS))
    return d.T.reshape(32, cells, cells)


def handcrafted(window: np.ndarray, stage1: np.ndarray) -> dict[int, np.ndarray]:
    """Per stage, [HANDCRAFTED, G, G] maps of one [T, CROP, CROP, 3] RGB window.

    `stage1` is [2, 56, 56]: the filtered stage-1 Swin map (Sobel, Laplacian).
    """
    grey8 = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in window])
    grey = grey8.astype(np.float32) / 255
    middle = grey[len(grey) // 2]
    flows = []
    for a, b in zip(grey8[:-1], grey8[1:]):
        flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        flows.append(flow - np.median(flow.reshape(-1, 2), 0))
    flows = np.stack(flows)
    magnitude = np.hypot(flows[..., 0], flows[..., 1])
    angle = np.arctan2(flows[..., 1], flows[..., 0])
    difference = np.abs(np.diff(grey, axis=0)).mean(0)
    gx, gy = gradients(middle)
    hog_magnitude, hog_angle = np.hypot(gx, gy), np.arctan2(gy, gx) % np.pi
    out = {}
    level, level_difference = middle, difference
    for stage in STAGES:
        n, g = NATIVE[stage], GRID[stage]
        hog = hellinger(histogram(hog_magnitude, hog_angle, HOG_BINS, np.pi, n))
        hof = sum(
            histogram(m, a % (2 * np.pi), HOF_BINS, 2 * np.pi, n)
            for m, a in zip(magnitude, angle)
        )
        hof = hellinger(hof)
        energy = np.log1p(cell_sum(magnitude.mean(0), n) / (CROP / n) ** 2)[None]
        diff = np.log1p(255 * cell_sum(difference, n) / (CROP / n) ** 2)[None]
        if stage > 1:  # one octave down per stage
            level = cv2.pyrDown(level)
            level_difference = cv2.pyrDown(level_difference)
        energies = filter_maps(level, level_difference)
        filters = cell_sum(energies, n) / (level.shape[0] / n) ** 2
        swin = pool(stage1, g)
        sift = dense_sift(grey8[len(grey8) // 2], n)
        maps = np.concatenate([hog, hof, energy])
        out[stage] = np.concatenate(
            [
                pool(maps, g),
                pool(diff, g),
                pool(filters, g),
                swin,
                pool(sift, g),
                pool(maps, g, "max"),
            ]
        ).astype(np.float16)
    return out


class StageEncoder:
    """Frozen Swin3D: time-averaged stage maps on the stored grids."""

    def __init__(self, backbone: str, device: str):
        import torch
        from torchvision.models import get_model

        self.torch, self.device = torch, torch.device(device)
        model = get_model(backbone, weights=BACKBONES[backbone])
        self.model = model.eval().to(self.device)
        self.mean = torch.tensor(KINETICS_MEAN, device=self.device)[:, None, None, None]
        self.std = torch.tensor(KINETICS_STD, device=self.device)[:, None, None, None]
        sobel = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]])
        laplacian = torch.tensor([[0.0, 1, 0], [1, -4, 1], [0, 1, 0]])
        self.kernels = torch.stack([sobel, sobel.T, laplacian])[:, None].to(self.device)

    def __call__(self, windows: np.ndarray, batch: int = 8) -> dict:
        """Stage maps [N, C, G, G] and the filtered stage-1 map [N, 2, 56, 56]."""
        torch, m = self.torch, self.model
        functional = torch.nn.functional
        out = {stage: [] for stage in STAGES}
        out["filtered"] = []
        with torch.no_grad():
            for start in range(0, len(windows), batch):
                x = torch.from_numpy(windows[start : start + batch]).to(self.device)
                x = x.permute(0, 4, 1, 2, 3).float() / 255  # B C T H W
                h = m.pos_drop(m.patch_embed((x - self.mean) / self.std))
                for index, block in enumerate(m.features):
                    h = block(h)
                    if index % 2:
                        continue  # a patch merging layer
                    stage = index // 2 + 1
                    tokens = m.norm(h) if stage == 4 else h
                    maps = tokens.mean(1).permute(0, 3, 1, 2)  # B C H W
                    if stage == 1:
                        b, c = maps.shape[:2]
                        flat = maps.reshape(b * c, 1, *maps.shape[2:])
                        r = functional.conv2d(flat, self.kernels, padding=1)
                        r = r.reshape(b, c, 3, *maps.shape[2:])
                        sobel = torch.hypot(r[:, :, 0], r[:, :, 1]).mean(1)
                        lap = r[:, :, 2].abs().mean(1)
                        out["filtered"].append(torch.stack([sobel, lap], 1).cpu())
                    pooled = functional.avg_pool2d(maps, NATIVE[stage] // GRID[stage])
                    out[stage].append(pooled.half().cpu())
        return {k: torch.cat(v).float().numpy() for k, v in out.items()}


def extract_clip(pose_npz: Path, video: Path, encoder: StageEncoder) -> dict:
    with np.load(pose_npz, allow_pickle=False) as data:
        root, times = data["root_px"], data["frame_time_s"]
        scale = float(data["scale_px"])
        fps, fps_in = float(data["fps"]), float(data["fps_in"])
        last = int(data["n_frames_in"]) - 1
        # A track may fix the flank length (`tenfold_features`: short clips).
        flank = int(data["flank"]) if "flank" in data.files else None
    frames = step_frames(len(root), fps, STEPS, flank)[:, ::STRIDE]
    track = root_track(root)
    needs: dict[int, list[tuple]] = {}
    for window, (region, step) in enumerate(np.ndindex(frames.shape)):
        frame = frames[region, step]
        centre = (
            None if track is None else track[frame] + np.array([0, CHILD_DROP * scale])
        )
        middle = min(int(round(times[frame] * fps_in)), last)
        for slot, index in enumerate(window_frames(middle, fps_in, last)):
            needs.setdefault(int(index), []).append(
                (window, slot, centre, CHILD_SIDE * scale)
            )
    windows = read_windows(video, needs, frames.size)  # RGB
    stages = encoder(windows)
    crafted = [handcrafted(w, s) for w, s in zip(windows, stages["filtered"])]
    shape = frames.shape
    out = {"tracked": np.isfinite(root[frames]).all(-1)}
    for stage in STAGES:
        out[f"vst_s{stage}"] = stages[stage].reshape(*shape, *stages[stage].shape[1:])
        out[f"vst_s{stage}"] = out[f"vst_s{stage}"].astype(np.float16)
        maps = np.stack([c[stage] for c in crafted])
        out[f"hc_s{stage}"] = maps.reshape(*shape, *maps.shape[1:])
    return out


def manifest_clips(manifests: list[Path]) -> list[str]:
    clips = []
    for manifest in manifests:
        with manifest.open(newline="") as handle:
            clips += [Path(row["path"]).stem for row in csv.DictReader(handle)]
    return sorted(clips)


def link(source: Path, output: Path, cache: Path) -> None:
    """Copy `source` manifests to `output` with a `multilevel` cache column."""
    output.mkdir(parents=True, exist_ok=True)
    splits = videos()
    for manifest in ("train.csv", "test.csv"):
        with (source / manifest).open(newline="") as handle:
            reader = csv.DictReader(handle)
            fields = [*reader.fieldnames, "multilevel"]
            rows = list(reader)
        for row in rows:
            row["path"] = os.path.relpath(source / row["path"], output)
            clip = Path(row["path"]).stem
            path = cache / splits[clip] / f"{clip}.npz"
            if not path.exists():
                raise FileNotFoundError(path)
            # Absolute, so the fold manifests `crossval` writes elsewhere still work.
            row["multilevel"] = path.as_posix()
            row["path"] = row["path"].replace(os.sep, "/")
        with (output / manifest).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"{output / manifest}: {len(rows)} clips")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", type=Path, default=Path("dataset/ViTPoseFilled"))
    parser.add_argument(
        "--output", type=Path, default=Path("dataset/MultiLevelFeatures")
    )
    parser.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        default=[
            Path("data/new_vitpose_face_det_variants/train.csv"),
            Path("data/new_vitpose_face_det_variants/test.csv"),
        ],
        help="the clips to extract",
    )
    parser.add_argument("--backbone", choices=BACKBONES, default="swin3d_b")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--shard", default="0/1", help="K/N: every Nth clip from K")
    parser.add_argument(
        "--link", type=Path, nargs=2, metavar=("SOURCE", "OUTPUT"), help="see link()"
    )
    args = parser.parse_args(argv)
    if args.link:
        link(*args.link, args.output.resolve())
        return
    shard, shards = map(int, args.shard.split("/"))
    splits = videos()
    clips = manifest_clips(args.manifests)[shard::shards]
    encoder = StageEncoder(args.backbone, args.device)
    for index, clip in enumerate(clips, 1):
        split = splits[clip]
        target = args.output / split / f"{clip}.npz"
        if target.exists():
            continue
        features = extract_clip(
            args.poses / split / f"{clip}.npz", CLIPS / split / f"{clip}.mp4", encoder
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(target, **features)
        print(f"{index}/{len(clips)} {clip}", flush=True)


if __name__ == "__main__":
    main()
