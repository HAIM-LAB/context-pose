"""Motion-stream variants: camera compensation, flow-free motion, codec vectors, SIFT.

Each variant describes the wide child-cropped windows of `motion_features`
(MOTION_WINDOW frames at about RATE fps around each pose step). The camera
motion between consecutive frames is a similarity transform (a constrained
homography) fitted by RANSAC to SIFT matches on the full frame, using the
matches outside the child's crop when there are at least MIN_BACKGROUND of
them and all matches otherwise.

- `motion_h`: the `motion` descriptor with that camera motion removed from the
  Farneback flow, instead of the crop's median flow.
- `motion_diff`: the `motion` layout without optical flow. Consecutive grey
  crops are aligned by the camera transform and differenced: the absolute
  difference gives the cell energies, time course and spectrum, and phase
  correlation per cell gives a GRID x GRID vector field for periodicity,
  direction, rotation and expansion.
- `motion_mv`: the `motion` layout from the H.264 motion vectors stored in the
  MP4 (read with PyAV; frames without vectors take their nearest neighbour's),
  with the camera motion removed as for `motion_h`.
- `mhi`: motion history and motion energy images (Bobick and Davis 2001) of
  the aligned frame differences, per cell.
- `traj`: SIFT keypoints in the child's crop matched between consecutive
  frames, minus the camera motion: match counts, speed statistics, a direction
  histogram, mean speed per cell and the rhythm of the speed.
- `sift_bow`: a bag of visual words of the SIFT descriptors in the child's crop
  over the window, against a WORDS-word k-means codebook of descriptors from
  frames of the development (train-folder) videos, fitted without labels.
- `vst_diff`: the frozen Video Swin Transformer on WINDOW frames sampled at
  equal steps of the aligned frame-difference energy (MGSampler's own motion
  measure) instead of the flow energy.

Writes one cache NPZ per clip, in the layout `add_streams` reads:

    motion_h, motion_diff, motion_mv  [3, steps, MOTION_DIM]  float32
    mhi                               [3, steps, MHI_DIM]     float32
    traj                              [3, steps, TRAJ_DIM]    float32
    sift_bow                          [3, steps, WORDS]       float32
    vst_diff                          [3, steps, D]           float16
    tracked                           [3, steps]
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from .face import step_frames
from .motion_features import (
    BANDS,
    MOTION_WINDOW,
    cell_means,
    dominant,
    energy_features,
    farneback,
    field_features,
    flow_descriptor,
    grey_frames,
    motion_slots,
    wide_frames,
)
from .prepare import FLANK_S, load_annotations
from .video_features import (
    BACKBONES,
    CHILD_DROP,
    CHILD_SIDE,
    GRID,
    HOG_SIZE,
    VideoEncoder,
    hellinger,
    read_windows,
    root_track,
)

RATIO = 0.75  # Lowe's ratio test for SIFT matches
MIN_BACKGROUND, MIN_INLIERS = 12, 6  # matches to fit the camera on the background
PHASE_MIN = 0.1  # phase-correlation response below which a cell's shift is 0
MHI_THRESHOLD = 15  # grey levels of aligned difference that count as motion
QUARTER = 4  # codec vectors are kept at 1/QUARTER resolution
SIFT_SIDE = 480  # SIFT runs on frames scaled down to at most this long side
WORDS, CODEBOOK_FRAMES, CODEBOOK_SAMPLE = 64, 20, 200_000
DIRECTIONS = 8
MHI_DIM = 2 * GRID * GRID
TRAJ_DIM = 2 + 3 + DIRECTIONS + GRID * GRID + (len(BANDS) - 1) + 4
PIXELS = np.stack(np.meshgrid(np.arange(HOG_SIZE), np.arange(HOG_SIZE)), -1)


def crop_box(centre, side: float, width: int, height: int) -> tuple[float, ...]:
    """(x0, y0, size) in frame pixels of `video_features.crop`'s square."""
    if centre is None:
        centre, side = np.array([width / 2, height / 2]), max(width, height)
    size = max(int(round(side)), 1)
    x0, y0 = np.round(centre - side / 2).astype(int)
    return float(x0), float(y0), float(size)


def to_crop(box: tuple[float, ...]) -> np.ndarray:
    """3x3 map from frame pixels to HOG_SIZE crop pixels."""
    x0, y0, size = box
    k = HOG_SIZE / size
    return np.array([[k, 0, -k * x0], [0, k, -k * y0], [0, 0, 1.0]])


def inside(points: np.ndarray, box: tuple[float, ...]) -> np.ndarray:
    x0, y0, size = box
    x, y = points[:, 0], points[:, 1]
    return (x >= x0) & (x < x0 + size) & (y >= y0) & (y < y0 + size)


def sift_features(sift, grey: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SIFT points [N, 2] (in `grey`'s pixels) and descriptors [N, 128]."""
    factor = min(1.0, SIFT_SIDE / max(grey.shape))
    if factor < 1:
        size = (round(grey.shape[1] * factor), round(grey.shape[0] * factor))
        grey = cv2.resize(grey, size, interpolation=cv2.INTER_AREA)
    found, descriptors = sift.detectAndCompute(grey, None)
    points = np.array([k.pt for k in found], np.float32).reshape(-1, 2) / factor
    if descriptors is None:
        descriptors = np.zeros((0, 128), np.float32)
    return points, descriptors


class Keypoints:
    """SIFT keypoints of full frames, and cached ratio-test matches."""

    def __init__(self, grey: dict[int, np.ndarray]):
        sift = cv2.SIFT_create()
        self.points, self.descriptors, self.cache = {}, {}, {}
        for index, image in grey.items():
            self.points[index], self.descriptors[index] = sift_features(sift, image)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)

    def match(self, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
        """Matched points [N, 2] in frame a and in frame b."""
        if (a, b) not in self.cache:
            da, db = self.descriptors[a], self.descriptors[b]
            pairs = []
            if len(da) >= 2 and len(db) >= 2:
                pairs = [
                    pair[0]
                    for pair in self.matcher.knnMatch(da, db, k=2)
                    if len(pair) == 2 and pair[0].distance < RATIO * pair[1].distance
                ]
            ia = np.array([m.queryIdx for m in pairs], int)
            ib = np.array([m.trainIdx for m in pairs], int)
            self.cache[(a, b)] = self.points[a][ia], self.points[b][ib]
        return self.cache[(a, b)]


def camera_transform(pa: np.ndarray, pb: np.ndarray, box) -> np.ndarray:
    """3x3 similarity from frame a to frame b, fitted to the background matches."""
    background = ~inside(pa, box) & ~inside(pb, box)
    if background.sum() >= MIN_BACKGROUND:
        pa, pb = pa[background], pb[background]
    if len(pa) >= MIN_INLIERS:
        matrix, inliers = cv2.estimateAffinePartial2D(
            pa, pb, method=cv2.RANSAC, ransacReprojThreshold=2.0
        )
        if matrix is not None and inliers.sum() >= MIN_INLIERS:
            return np.vstack([matrix, [0, 0, 1]])
    return np.eye(3)


def camera_field(transform: np.ndarray) -> np.ndarray:
    """[S, S, 2] displacement of each crop pixel under a crop-pixel transform."""
    return PIXELS @ transform[:2, :2].T + transform[:2, 2] - PIXELS


def aligned_differences(grey: list[np.ndarray], cameras: np.ndarray) -> np.ndarray:
    """[T-1, S, S] |frame t - frame t-1 warped by the camera|, in grey levels."""
    size = (HOG_SIZE, HOG_SIZE)
    out = []
    for a, b, camera in zip(grey, grey[1:], cameras):
        warped = cv2.warpAffine(a, camera[:2], size).astype(np.float32)
        valid = cv2.warpAffine(
            np.ones_like(a), camera[:2], size, flags=cv2.INTER_NEAREST
        )
        out.append(np.abs(b.astype(np.float32) - warped) * valid)
    return np.stack(out)


def cells(images: list[np.ndarray]) -> np.ndarray:
    """[T, GRID, GRID, c, c] mean-removed cells of square grey images."""
    cell = HOG_SIZE // GRID
    x = np.stack(images).astype(np.float64)
    x = x.reshape(len(x), GRID, cell, GRID, cell).transpose(0, 1, 3, 2, 4)
    return x - x.mean((-2, -1), keepdims=True)


def parabola(minus: np.ndarray, centre: np.ndarray, plus: np.ndarray) -> np.ndarray:
    """Offset of a parabola's vertex through three equally spaced samples."""
    curvature = minus - 2 * centre + plus
    safe = np.where(np.abs(curvature) > 1e-9, curvature, -1.0)
    return np.where(np.abs(curvature) > 1e-9, 0.5 * (minus - plus) / safe, 0.0)


def cell_shifts(grey: list[np.ndarray], cameras: np.ndarray) -> np.ndarray:
    """[T-1, GRID, GRID, 2] phase-correlation shift (x, y) per cell after alignment.

    Integer peak of the normalised cross-power spectrum, refined by a parabola
    through its neighbours; shifts whose peak is below PHASE_MIN are 0.
    """
    cell = HOG_SIZE // GRID
    size = (HOG_SIZE, HOG_SIZE)
    warped = [cv2.warpAffine(a, c[:2], size) for a, c in zip(grey, cameras)]
    hanning = np.outer(np.hanning(cell), np.hanning(cell))
    before = np.fft.fft2(cells(warped) * hanning)
    after = np.fft.fft2(cells(grey[1:]) * hanning)
    cross = after * np.conj(before)
    surface = np.real(np.fft.ifft2(cross / (np.abs(cross) + 1e-9)))
    flat = surface.reshape(*surface.shape[:3], -1)
    peak = flat.argmax(-1)
    response = flat.max(-1)
    row, col = np.divmod(peak, cell)

    def at(r: np.ndarray, c: np.ndarray) -> np.ndarray:
        index = (r % cell) * cell + c % cell
        return np.take_along_axis(flat, index[..., None], -1)[..., 0]

    dy = row + parabola(at(row - 1, col), response, at(row + 1, col))
    dx = col + parabola(at(row, col - 1), response, at(row, col + 1))
    shifts = (np.stack([dx, dy], -1) + cell / 2) % cell - cell / 2
    return np.where((response >= PHASE_MIN)[..., None], shifts, 0.0)


def diff_descriptor(
    grey: list[np.ndarray], cameras: np.ndarray, camera: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[MOTION_DIM] flow-free descriptor, [T-1] energy and the differences."""
    differences = aligned_differences(grey, cameras)
    energy = differences.mean((1, 2))
    shifts = cell_shifts(grey, cameras)
    exposure = np.stack(grey).astype(np.float32).std(0) / 255
    descriptor = np.concatenate(
        [
            np.log1p(cell_means(differences.mean(0))),
            cell_means(exposure),
            energy_features(energy),
            field_features(shifts[..., 0], shifts[..., 1]),
            [np.log1p(camera)],
        ]
    )
    return descriptor.astype(np.float32), energy, differences


def history_descriptor(differences: np.ndarray) -> np.ndarray:
    """[MHI_DIM] motion history image (1 = moving now, fading) and energy image per cell."""
    moving = differences > MHI_THRESHOLD
    history = np.zeros(moving.shape[1:])
    for now in moving:
        history = np.where(now, 1.0, np.maximum(history - 1 / len(moving), 0))
    return np.concatenate(
        [cell_means(history), cell_means(moving.any(0).astype(float))]
    )


def trajectory_descriptor(
    keypoints: Keypoints, indices: np.ndarray, box, transforms: np.ndarray
) -> np.ndarray:
    """[TRAJ_DIM] camera-compensated motion of the child's matched SIFT keypoints."""
    k = HOG_SIZE / box[2]
    crop = to_crop(box)
    counts, shares, speeds, vectors, cells = [], [], [], [], []
    curve, vx, vy = [], [], []
    for (a, b), transform in zip(zip(indices, indices[1:]), transforms):
        pa, pb = keypoints.match(a, b)
        child = inside(pb, box)
        pa, pb = pa[child], pb[child]
        moved = k * (pb - (pa @ transform[:2, :2].T + transform[:2, 2]))
        where = (pb @ crop[:2, :2].T + crop[:2, 2]) * GRID // HOG_SIZE
        counts.append(len(pa))
        shares.append(len(pa) / max(inside(keypoints.points[a], box).sum(), 1))
        speed = np.hypot(*moved.T) if len(moved) else np.zeros(0)
        speeds.append(speed)
        vectors.append(moved)
        cells.append(where.clip(0, GRID - 1).astype(int))
        curve.append(speed.mean() if len(speed) else 0.0)
        vx.append(moved[:, 0].mean() if len(moved) else 0.0)
        vy.append(moved[:, 1].mean() if len(moved) else 0.0)
    speed, moved, where = (
        np.concatenate(speeds),
        np.concatenate(vectors),
        np.concatenate(cells),
    )
    statistics = (
        np.log1p([speed.mean(), speed.std(), np.percentile(speed, 90)])
        if len(speed)
        else np.zeros(3)
    )
    angle = (
        np.arctan2(moved[:, 1], moved[:, 0]) % (2 * np.pi)
        if len(moved)
        else np.zeros(0)
    )
    which = np.floor(angle / (2 * np.pi) * DIRECTIONS).astype(int) % DIRECTIONS
    directions = hellinger(np.bincount(which, weights=speed, minlength=DIRECTIONS))
    cell = where[:, 1] * GRID + where[:, 0] if len(where) else np.zeros(0, int)
    total = np.bincount(cell, weights=speed, minlength=GRID * GRID)
    number = np.bincount(cell, minlength=GRID * GRID)
    per_cell = np.log1p(total / np.maximum(number, 1))  # row-major, as `cell_means`
    curve = np.array(curve)
    return np.concatenate(
        [
            [np.log1p(np.mean(counts)), np.mean(shares)],
            statistics,
            directions,
            per_cell,
            energy_features(curve)[4:],  # spectral band shares of the speed
            dominant(np.array(vx)) + dominant(np.array(vy)),
        ]
    ).astype(np.float32)


def nearest_words(descriptors: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    """[N] index of each descriptor's nearest codebook centre."""
    if not len(descriptors):
        return np.zeros(0, int)
    distance = (codebook**2).sum(1) - 2 * descriptors @ codebook.T
    return distance.argmin(1)


def words(keypoints: Keypoints, labels: dict, indices: np.ndarray, box) -> np.ndarray:
    """[WORDS] Hellinger-normalised visual-word histogram of the child's keypoints."""
    found = [labels[i][inside(keypoints.points[i], box)] for i in set(indices)]
    return hellinger(np.bincount(np.concatenate(found), minlength=WORDS)).astype(
        np.float32
    )


def vector_field(vectors: np.ndarray, height: int, width: int) -> np.ndarray:
    """[H / QUARTER, W / QUARTER, 2] codec flow from the previous frame, in pixels."""
    rows, cols = -(-height // QUARTER), -(-width // QUARTER)
    total, count = np.zeros((rows * cols, 2)), np.zeros(rows * cols)
    motion = np.stack([vectors["motion_x"], vectors["motion_y"]], 1).astype(np.float64)
    motion *= (np.sign(vectors["source"]) / vectors["motion_scale"])[:, None]
    for bw, bh in {(int(w), int(h)) for w, h in zip(vectors["w"], vectors["h"])}:
        chosen = (vectors["w"] == bw) & (vectors["h"] == bh)
        left = (vectors["dst_x"][chosen] - bw // 2) // QUARTER
        top = (vectors["dst_y"][chosen] - bh // 2) // QUARTER
        dx, dy = np.meshgrid(
            np.arange(max(bw // QUARTER, 1)), np.arange(max(bh // QUARTER, 1))
        )
        x = (left[:, None] + dx.ravel()).clip(0, cols - 1)
        y = (top[:, None] + dy.ravel()).clip(0, rows - 1)
        flat = (y * cols + x).ravel()
        for axis in (0, 1):
            weights = np.repeat(motion[chosen, axis], x.shape[1])
            total[:, axis] += np.bincount(flat, weights, rows * cols)
        count += np.bincount(flat, minlength=rows * cols)
    field = total / np.maximum(count, 1)[:, None]
    return field.reshape(rows, cols, 2).astype(np.float32)


def read_frames(video: Path, grey_at: set[int], vectors_at: set[int]):
    """Grey full frames and codec flow fields at the requested frame indices."""
    import av

    grey, fields, known = {}, {}, {}
    stop = max(grey_at | vectors_at)
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.codec_context.options = {"flags2": "+export_mvs"}
        for index, frame in enumerate(container.decode(stream)):
            if index > stop:
                break
            if index in grey_at:
                grey[index] = frame.to_ndarray(format="gray")
            if index in vectors_at:
                data = frame.side_data.get("MOTION_VECTORS")
                if data is not None:
                    known[index] = vector_field(
                        data.to_ndarray(), frame.height, frame.width
                    )
    have = np.array(sorted(known))
    for index in vectors_at:
        if len(have):
            fields[index] = known[int(have[np.abs(have - index).argmin()])]
    return grey, fields


def crop_field(field: np.ndarray, box) -> np.ndarray:
    """[S, S, 2] quarter-resolution flow field cropped to the child, in crop pixels."""
    x0, y0, size = box
    k = HOG_SIZE / size
    matrix = np.array([[QUARTER * k, 0, -k * x0], [0, QUARTER * k, -k * y0]])
    return k * cv2.warpAffine(field, matrix, (HOG_SIZE, HOG_SIZE))


def fit_codebook(videos: list[Path], seed: int = 0) -> np.ndarray:
    """[WORDS, 128] k-means centres of SIFT descriptors from frames of `videos`."""
    sift, found = cv2.SIFT_create(), []
    for video in videos:
        capture = cv2.VideoCapture(str(video))
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        wanted = set(np.linspace(0, max(total - 1, 0), CODEBOOK_FRAMES).astype(int))
        index = 0
        while index <= max(wanted):
            ok, frame = capture.read()
            if not ok:
                break
            if index in wanted:
                found.append(
                    sift_features(sift, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))[1]
                )
            index += 1
        capture.release()
    descriptors = np.concatenate(found)
    rng = np.random.default_rng(seed)
    if len(descriptors) > CODEBOOK_SAMPLE:
        descriptors = descriptors[
            rng.choice(len(descriptors), CODEBOOK_SAMPLE, replace=False)
        ]
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-3)
    _, _, centres = cv2.kmeans(
        descriptors.astype(np.float32), WORDS, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    return centres


def extract_clip(
    pose_npz: Path, video: Path, encoder: VideoEncoder, steps: int, codebook: np.ndarray
):
    with np.load(pose_npz, allow_pickle=False) as data:
        root, times = data["root_px"], data["frame_time_s"]
        scale = float(data["scale_px"])
        fps, fps_in = float(data["fps"]), float(data["fps_in"])
        last = int(data["n_frames_in"]) - 1
    frames = step_frames(len(root), fps, steps)
    track = root_track(root)
    needs: dict[int, list[tuple]] = {}
    windows = []  # (frame indices, centre) per window
    for window, (region, step) in enumerate(np.ndindex(frames.shape)):
        frame = frames[region, step]
        centre = (
            None if track is None else track[frame] + np.array([0, CHILD_DROP * scale])
        )
        middle = min(int(round(times[frame] * fps_in)), last)
        indices = wide_frames(middle, fps_in, last)
        windows.append((indices, centre))
        for slot, index in enumerate(indices):
            needs.setdefault(int(index), []).append(
                (window, slot, centre, CHILD_SIDE * scale)
            )
    crops = read_windows(video, needs, frames.size, MOTION_WINDOW)
    between = {
        int(i) for indices, _ in windows for a, b in zip(indices, indices[1:])
        for i in range(a + 1, b + 1)
    }  # fmt: skip
    grey, fields = read_frames(video, set(needs), between)
    height, width = next(iter(grey.values())).shape
    keypoints = Keypoints(grey)
    labels = {i: nearest_words(d, codebook) for i, d in keypoints.descriptors.items()}
    out = {
        name: []
        for name in ("motion_h", "motion_diff", "motion_mv", "mhi", "traj", "sift_bow")
    }
    sampled = []
    for crop_frames, (indices, centre) in zip(crops, windows):
        box = crop_box(centre, CHILD_SIDE * scale, width, height)
        crop = to_crop(box)
        transforms = np.stack(
            [
                np.eye(3) if a == b else camera_transform(*keypoints.match(a, b), box)
                for a, b in zip(indices, indices[1:])
            ]
        )
        cameras = crop @ transforms @ np.linalg.inv(crop)
        camera = np.stack([camera_field(c) for c in cameras])
        moved = np.hypot(camera[..., 0], camera[..., 1]).mean()
        frames_grey = grey_frames(crop_frames)
        flow = farneback(frames_grey)
        out["motion_h"].append(flow_descriptor(frames_grey, flow - camera, moved)[0])
        descriptor, energy, differences = diff_descriptor(frames_grey, cameras, moved)
        out["motion_diff"].append(descriptor)
        sampled.append(crop_frames[motion_slots(energy)])
        codec = np.stack(
            [
                sum(
                    (
                        crop_field(fields[i], box)
                        for i in range(a + 1, b + 1)
                        if i in fields
                    ),
                    np.zeros((HOG_SIZE, HOG_SIZE, 2), np.float32),
                )
                for a, b in zip(indices, indices[1:])
            ]
        )
        out["motion_mv"].append(flow_descriptor(frames_grey, codec - camera, moved)[0])
        out["mhi"].append(history_descriptor(differences))
        out["traj"].append(trajectory_descriptor(keypoints, indices, box, transforms))
        out["sift_bow"].append(words(keypoints, labels, indices, box))
    features = {
        name: np.stack(values).reshape(3, steps, -1).astype(np.float32)
        for name, values in out.items()
    }
    features["vst_diff"] = (
        encoder(np.stack(sampled)).reshape(3, steps, -1).astype(np.float16)
    )
    features["tracked"] = np.isfinite(root[frames]).all(-1)
    return features


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--poses", default="ViTPoseFilled")
    parser.add_argument("--output", type=Path, default=Path("dataset/MotionVariants"))
    parser.add_argument("--backbone", choices=BACKBONES, default="swin3d_b")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--shard", default="0/1", help="K/N: extract every N-th clip from the K-th"
    )
    parser.add_argument(
        "--fit-codebook",
        action="store_true",
        help="only fit and save the SIFT codebook (before running shards)",
    )
    args = parser.parse_args(argv)
    annotations = load_annotations(args.dataset / "Final_Annotation_v2.xlsx")
    clips = sorted(annotations.items())
    codebook_path = args.output / "codebook.npy"
    if args.fit_codebook or not codebook_path.exists():
        videos = [
            args.dataset / "full_video" / ann["FolderName"] / f"{clip}.mp4"
            for clip, ann in clips
            if ann["FolderName"] == "train"  # development videos only
        ]
        args.output.mkdir(parents=True, exist_ok=True)
        np.save(codebook_path, fit_codebook([v for v in videos if v.exists()]))
        if args.fit_codebook:
            return
    codebook = np.load(codebook_path)
    shard, shards = map(int, args.shard.split("/"))
    encoder = VideoEncoder(args.backbone, args.device)
    for index, (clip, ann) in enumerate(clips, 1):
        if (index - 1) % shards != shard:
            continue
        split = ann["FolderName"]
        target = args.output / split / f"{clip}.npz"
        pose = args.dataset / args.poses / split / f"{clip}.npz"
        video = args.dataset / "full_video" / split / f"{clip}.mp4"
        if target.exists() or not pose.exists() or not video.exists():
            continue
        with np.load(pose, allow_pickle=False) as data:
            if len(data["valid"]) <= 2 * round(FLANK_S * float(data["fps"])):
                continue  # no event frames; prepare excludes these clips too
        features = extract_clip(pose, video, encoder, args.steps, codebook)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            target, **features, backbone=f"{args.backbone}:{BACKBONES[args.backbone]}"
        )
        print(f"{index}/{len(clips)} {clip}: tracked {features['tracked'].mean():.2f}")


if __name__ == "__main__":
    main()
