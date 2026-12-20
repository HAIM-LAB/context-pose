"""Pixel-level video augmentation: rotation, colour jitter, Gaussian noise and
Gaussian illumination.

The frozen backbones (Swin, EmotionCLIP, the face and pose models) see the
frames, so these augmentations act on the frames before feature extraction:
each augmented copy of a training clip is a new set of features.

Every augmentation is drawn once per clip and applied identically to every
frame: the angle, the colour factors, the illumination spot and the noise
pattern itself. A clip changes how it looks but not how it moves, with no
frame-to-frame flicker that the motion features (frame differences, optical
flow) could mistake for movement. Order: rotation, colour jitter,
illumination, noise.

- rotation: about the frame centre by an angle in [-ROTATION, ROTATION]
  degrees; the corners it uncovers are filled by reflecting the frame at its
  edges rather than with black wedges
- colour jitter: brightness, contrast and saturation factors in
  [1 - JITTER, 1 + JITTER] and a hue shift in [-HUE, HUE] (of a full turn),
  applied in that order
- Gaussian illumination: the frame is multiplied by
  1 + a * exp(-d^2 / (2 s^2)), a soft spot of light (a > 0) or shadow (a < 0),
  with |a| in ILLUMINATION, its centre anywhere in the frame and s a fraction
  SPREAD of the frame's shorter side, so it scales with the resolution
- Gaussian noise: zero-mean, standard deviation in NOISE on the [0, 1] scale
  (0.01-0.03 is about 3-8 grey levels of 255), one pattern for the whole clip

    uv run python -m asd_contextpose.video_augment --preview checkpoints/augmentation_preview
"""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torchvision.transforms.v2 import functional as F

ROTATION = 5.0  # degrees
JITTER = 0.2
HUE = 0.02
ILLUMINATION = (0.15, 0.35)  # |amplitude|
SPREAD = (0.25, 0.6)  # standard deviation, as a fraction of the shorter side
NOISE = (0.01, 0.03)
OPERATIONS = ("rotation", "jitter", "illumination", "noise")


@dataclass(frozen=True)
class Params:
    angle: float  # degrees, counter-clockwise
    brightness: float
    contrast: float
    saturation: float
    hue: float
    amplitude: float  # illumination: > 0 light, < 0 shadow
    centre: tuple[float, float]  # (x, y) as fractions of the width and height
    spread: float  # fraction of the shorter side
    noise: float

    def describe(self, operation: str) -> str:
        if operation == "rotation":
            return f"{self.angle:+.1f} degrees"
        if operation == "jitter":
            return (
                f"b {self.brightness:.2f}  c {self.contrast:.2f}\n"
                f"s {self.saturation:.2f}  h {self.hue:+.3f}"
            )
        if operation == "illumination":
            kind = "light" if self.amplitude > 0 else "shadow"
            x, y = self.centre
            return f"{kind} {self.amplitude:+.2f}\nat ({x:.2f}, {y:.2f}), s {self.spread:.2f}"
        return f"sd {self.noise:.3f} ({self.noise * 255:.1f}/255)"


def sample(generator: torch.Generator) -> Params:
    def uniform(low: float, high: float) -> float:
        return low + (high - low) * torch.rand(1, generator=generator).item()

    sign = 1.0 if torch.rand(1, generator=generator).item() < 0.5 else -1.0
    return Params(
        angle=uniform(-ROTATION, ROTATION),
        brightness=uniform(1 - JITTER, 1 + JITTER),
        contrast=uniform(1 - JITTER, 1 + JITTER),
        saturation=uniform(1 - JITTER, 1 + JITTER),
        hue=uniform(-HUE, HUE),
        amplitude=sign * uniform(*ILLUMINATION),
        centre=(uniform(0, 1), uniform(0, 1)),
        spread=uniform(*SPREAD),
        noise=uniform(*NOISE),
    )


def illumination_field(params: Params, height: int, width: int) -> torch.Tensor:
    """[H, W] multiplicative field 1 + a * Gaussian."""
    y = torch.arange(height, dtype=torch.float32)[:, None]
    x = torch.arange(width, dtype=torch.float32)[None, :]
    cx, cy = params.centre[0] * (width - 1), params.centre[1] * (height - 1)
    s = params.spread * min(height, width)
    blob = torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s**2))
    return 1 + params.amplitude * blob


def rotate(frames: torch.Tensor, degrees: float) -> torch.Tensor:
    """[T, C, H, W] frames rotated about the centre, edges reflected into the corners."""
    t, _, h, w = frames.shape
    a = math.radians(degrees)
    # Pixel rotation, in grid_sample's coordinates (each axis scaled to [-1, 1]).
    theta = torch.tensor(
        [
            [math.cos(a), -math.sin(a) * h / w, 0.0],
            [math.sin(a) * w / h, math.cos(a), 0.0],
        ],
        dtype=frames.dtype,
    ).expand(t, 2, 3)
    grid = torch.nn.functional.affine_grid(
        theta, list(frames.shape), align_corners=False
    )
    return torch.nn.functional.grid_sample(
        frames, grid, mode="bilinear", padding_mode="reflection", align_corners=False
    )


def apply(
    frames: torch.Tensor,
    params: Params,
    generator: torch.Generator,
    operations: tuple[str, ...] = OPERATIONS,
) -> torch.Tensor:
    """[T, 3, H, W] float frames in [0, 1] -> augmented, clipped to [0, 1]."""
    out = frames
    if "rotation" in operations:
        out = rotate(out, params.angle)
    if "jitter" in operations:
        out = F.adjust_brightness(out, params.brightness)
        out = F.adjust_contrast(out, params.contrast)
        out = F.adjust_saturation(out, params.saturation)
        out = F.adjust_hue(out, params.hue)
    if "illumination" in operations:
        out = out * illumination_field(params, *out.shape[-2:])
    if "noise" in operations:  # one pattern, broadcast over the frames
        pattern = torch.randn((1, *out.shape[1:]), generator=generator)
        out = out + params.noise * pattern
    return out.clamp(0, 1)


def read_frames(path: Path, times: list[float]) -> torch.Tensor:
    """[T, 3, H, W] float RGB frames at the given fractions of the clip."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for fraction in times:
        capture.set(cv2.CAP_PROP_POS_FRAMES, min(count - 1, int(fraction * count)))
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"{path}: no frame at {fraction:.2f}")
        frames.append(torch.from_numpy(frame[..., ::-1].copy()))
    capture.release()
    return torch.stack(frames).permute(0, 3, 1, 2).float() / 255


# Varied training clips: resolution, orientation, lighting and source.
PREVIEW_CLIPS = (
    "train/100_v_ArmFlapping_50_seg1_ctx",
    "train/8_v_ArmFlapping_08_seg1_ctx",
    "train/57_v_Spinning_07_seg1_ctx",
    "train/v_Head_banging_19_ctx",
    "train/v_Spinning_19_ctx",
    "train/v_Spinning_16_ctx",
)
# More clips for the over-time figures: other behaviours, sources and scenes.
OVER_TIME_CLIPS = (
    "train/82_v_ArmFlapping_32_seg1_ctx",
    "train/142_v_Spinning_29_seg2_ctx",
    "train/170_v_Spinning_57_seg1_ctx",
    "train/186_v_HandAction_07_seg1_ctx",
    "train/46_v_HeadBanging_21_seg1_ctx",
    "train/v_Arm_flapping_04_ctx",
    "train/v_Head_banging_41_ctx",
    "train/v_Spinning_10_ctx",
)
TITLES = {
    "original": "Original",
    "rotation": "Rotation",
    "jitter": "Colour jitter",
    "noise": "Gaussian noise",
    "illumination": "Gaussian illumination",
    "all": "All four",
}


def show(ax, frame: torch.Tensor, title: str = "", note: str = "") -> None:
    ax.imshow(frame.permute(1, 2, 0).numpy())
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=10, color="#0b0b0b")
    if note:
        ax.set_xlabel(note, fontsize=7.5, color="#52514e")


def preview(root: Path, output: Path, seed: int = 0) -> list[Path]:
    """Write the preview figures; one parameter draw per clip, shown per operation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(seed)
    clips = [root / f"{name}.mp4" for name in PREVIEW_CLIPS]
    paths = []

    # 1. Each operation alone and all four, on the middle frame of each clip.
    columns = ("original", "rotation", "jitter", "noise", "illumination", "all")
    figure, axes = plt.subplots(
        len(clips), len(columns), figsize=(2.6 * len(columns), 2.3 * len(clips))
    )
    for index, (row, path) in enumerate(zip(axes, clips)):
        frame = read_frames(path, [0.5])
        params = sample(generator)
        for ax, column in zip(row, columns):
            title = TITLES[column] if index == 0 else ""
            if column == "original":
                show(ax, frame[0], title, path.stem)
                continue
            ops = OPERATIONS if column == "all" else (column,)
            out = apply(frame, params, generator, ops)[0]
            note = "" if column == "all" else params.describe(column)
            show(ax, out, title, note)
    figure.suptitle(
        "Each augmentation alone and all four (one draw per clip, middle frame)",
        fontsize=12,
    )
    figure.tight_layout()
    paths.append(output / "1_operations.png")
    figure.savefig(paths[-1], dpi=130, facecolor="white")
    plt.close(figure)

    # 2. The range: six random draws of all four on two clips.
    draws = 6
    figure, axes = plt.subplots(2, draws + 1, figsize=(2.4 * (draws + 1), 4.6))
    for row, path in zip(axes, (clips[0], clips[3])):
        frame = read_frames(path, [0.5])
        show(row[0], frame[0], "Original", path.stem)
        for index, ax in enumerate(row[1:], 1):
            params = sample(generator)
            out = apply(frame, params, generator)[0]
            note = (
                f"{params.angle:+.1f} deg, b {params.brightness:.2f}\n"
                f"c {params.contrast:.2f}, illum {params.amplitude:+.2f}"
            )
            show(ax, out, f"Draw {index}", note)
    figure.suptitle("Six random draws of all four augmentations", fontsize=12)
    figure.tight_layout()
    paths.append(output / "2_draws.png")
    figure.savefig(paths[-1], dpi=130, facecolor="white")
    plt.close(figure)

    # 3. Over time: one draw applied identically to frames across each clip.
    times = [0.1, 0.3, 0.5, 0.7, 0.9]
    for number, name in enumerate(PREVIEW_CLIPS + OVER_TIME_CLIPS, 1):
        path = root / f"{name}.mp4"
        frames = read_frames(path, times)
        params = sample(generator)
        out = apply(frames, params, generator)
        figure, axes = plt.subplots(2, len(times), figsize=(2.6 * len(times), 4.6))
        for index, fraction in enumerate(times):
            show(axes[0, index], frames[index], f"{fraction:.0%} of the clip")
            show(axes[1, index], out[index])
        axes[0, 0].set_ylabel("Original", fontsize=10)
        axes[1, 0].set_ylabel("Augmented", fontsize=10)
        figure.suptitle(
            f"{path.stem}: one draw for the whole clip\n"
            f"rotation {params.angle:+.1f} deg, brightness {params.brightness:.2f}, "
            f"contrast {params.contrast:.2f}, saturation {params.saturation:.2f}, "
            f"hue {params.hue:+.3f}, {params.describe('illumination').replace(chr(10), ' ')}, "
            f"noise {params.noise:.3f}",
            fontsize=10,
        )
        figure.tight_layout()
        paths.append(output / f"3_over_time_{number:02d}_{path.stem}.png")
        figure.savefig(paths[-1], dpi=130, facecolor="white")
        plt.close(figure)

    # 4. Noise at full resolution: 200 x 200 pixel crops.
    figure, axes = plt.subplots(2, 3, figsize=(8.4, 5.8))
    for row, path in zip(axes, (clips[0], clips[4])):
        frame = read_frames(path, [0.5])
        params = sample(generator)
        h, w = frame.shape[-2:]
        size = min(200, h, w)
        top, left = (h - size) // 2, (w - size) // 2
        crop = frame[..., top : top + size, left : left + size]
        show(row[0], crop[0], "Original (crop)", path.stem)
        noisy = apply(crop, params, generator, ("noise",))[0]
        show(row[1], noisy, "Gaussian noise", params.describe("noise"))
        strong = Params(**{**params.__dict__, "noise": NOISE[1]})
        show(
            row[2],
            apply(crop, strong, generator, ("noise",))[0],
            "Strongest noise",
            strong.describe("noise"),
        )
    figure.suptitle(
        "Noise at full resolution (centre crops, 1 pixel = 1 pixel)", fontsize=12
    )
    figure.tight_layout()
    paths.append(output / "4_noise_crops.png")
    figure.savefig(paths[-1], dpi=130, facecolor="white")
    plt.close(figure)

    # 5. Rotation at the ends of its range; the corners are reflected edges.
    angles = (-ROTATION, -ROTATION / 2, 0.0, ROTATION / 2, ROTATION)
    figure, axes = plt.subplots(3, len(angles), figsize=(2.6 * len(angles), 6.6))
    for row, path in zip(axes, (clips[2], clips[3], clips[4])):
        frame = read_frames(path, [0.5])
        for ax, angle in zip(row, angles):
            note = path.stem if angle == 0 else ""
            show(ax, rotate(frame, angle)[0], f"{angle:+.1f} degrees", note)
    figure.suptitle(
        "Rotation across its range (corners filled by reflection)", fontsize=12
    )
    figure.tight_layout()
    paths.append(output / "5_rotation_range.png")
    figure.savefig(paths[-1], dpi=130, facecolor="white")
    plt.close(figure)
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, required=True, metavar="DIR")
    parser.add_argument("--root", type=Path, default=Path("dataset/ASBD+AAD_combined"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    for path in preview(args.root, args.preview, args.seed):
        print(path)


if __name__ == "__main__":
    main()
