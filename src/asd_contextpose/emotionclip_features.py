"""Frozen EmotionCLIP features of a clip's frames, with a subject mask.

EmotionCLIP (Zhang et al., CVPR 2023; https://github.com/Xeaver/EmotionCLIP,
MIT licence) is a CLIP ViT-B/32 trained on videos with a subject mask: a binary
[H, W] mask over the person, average-pooled per patch into an extra positional
token. The code is cloned at commit ca142dd into `third_party/EmotionCLIP`
and the weights are `~/.cache/asd_contextpose/emotionclip/emotionclip_latest.pt`.

For each step frame the image is a square of 0.875 x the frame's short side
(EmotionCLIP's resize-256 / centre-crop-224, but centred on the subject box and
kept inside the frame), resized to 224 px and ImageNet-normalised; the mask is
the subject box in crop coordinates. A step without a box gets a plain centre
crop and an empty mask. Per region:

    frame_emb [steps, 512]  `encode_image` of every step (L2-normalised)
    video_emb [512]         `encode_video` of 8 evenly spaced steps (L2-normalised)
"""

import importlib.util
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "third_party" / "EmotionCLIP"
WEIGHTS = Path.home() / ".cache" / "asd_contextpose" / "emotionclip" / "emotionclip_latest.pt"  # fmt: skip
CROP, SHORT_SIDE = 224, 0.875
VIDEO_LEN = 8
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def crop_with_mask(frame: np.ndarray, box) -> tuple[np.ndarray, np.ndarray]:
    """RGB [CROP, CROP, 3] crop and its binary mask, for a box (x0, y0, x1, y1)."""
    height, width = frame.shape[:2]
    side = int(round(SHORT_SIDE * min(height, width)))
    if box is None:
        cx, cy = width / 2, height / 2
    else:
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    x0 = int(np.clip(round(cx - side / 2), 0, width - side))
    y0 = int(np.clip(round(cy - side / 2), 0, height - side))
    image = cv2.resize(frame[y0 : y0 + side, x0 : x0 + side], (CROP, CROP), interpolation=cv2.INTER_AREA)  # fmt: skip
    mask = np.zeros((side, side), np.uint8)
    if box is not None:
        a = np.clip(np.round([box[0] - x0, box[1] - y0]), 0, side).astype(int)
        b = np.clip(np.round([box[2] - x0, box[3] - y0]), 0, side).astype(int)
        mask[a[1] : b[1], a[0] : b[0]] = 1
    mask = cv2.resize(mask, (CROP, CROP), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB), mask


def read_crops(video: Path, frames: np.ndarray, boxes: list) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Crops [N, CROP, CROP, 3] and masks [N, CROP, CROP] of the wanted frames.

    Decodes sequentially (seeking is unreliable); a frame past the last
    decodable one repeats the last decoded frame.
    """
    wanted: dict[int, list[int]] = {}
    for slot, index in enumerate(frames):
        wanted.setdefault(int(index), []).append(slot)
    images = np.zeros((len(frames), CROP, CROP, 3), np.uint8)
    masks = np.zeros((len(frames), CROP, CROP), np.uint8)
    capture, index, last = cv2.VideoCapture(str(video)), 0, None
    stop = max(wanted)
    while index <= stop:
        ok, frame = capture.read()
        if not ok:
            break
        last = frame
        for slot in wanted.get(index, ()):
            images[slot], masks[slot] = crop_with_mask(frame, boxes[slot])
        index += 1
    capture.release()
    for missing in range(index, stop + 1):
        for slot in wanted.get(missing, ()):
            images[slot], masks[slot] = crop_with_mask(last, boxes[slot])
    return images, masks


class EmotionCLIPEncoder:
    def __init__(self, device: str):
        import torch

        spec = importlib.util.spec_from_file_location(
            "emotionclip_base", REPO / "src" / "models" / "base.py"
        )
        base = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(base)
        config = REPO / "src" / "models" / "model_configs" / "ViT-B-32.json"
        model = base.EmotionCLIP(backbone_config=str(config), video_len=VIDEO_LEN)
        state = torch.load(WEIGHTS, map_location="cpu", weights_only=False)["model"]
        model.load_state_dict(state, strict=True)
        self.torch, self.device = torch, torch.device(device)
        self.model = model.eval().to(self.device)
        self.mean = torch.tensor(MEAN, device=self.device)[:, None, None]
        self.std = torch.tensor(STD, device=self.device)[:, None, None]

    def _inputs(self, images: np.ndarray, masks: np.ndarray):
        torch = self.torch
        x = torch.from_numpy(images).to(self.device).permute(0, 3, 1, 2).float() / 255
        return (x - self.mean) / self.std, torch.from_numpy(masks).to(self.device)

    def __call__(self, images: np.ndarray, masks: np.ndarray, batch: int = 32):
        """Per-frame [N, 512] embeddings (L2-normalised)."""
        torch, out = self.torch, []
        with torch.no_grad():
            for start in range(0, len(images), batch):
                x, m = self._inputs(images[start : start + batch], masks[start : start + batch])  # fmt: skip
                out.append(torch.nn.functional.normalize(self.model.encode_image(x, m), dim=-1).cpu())  # fmt: skip
        return torch.cat(out).numpy()

    def video(self, images: np.ndarray, masks: np.ndarray) -> np.ndarray:
        """[512] embedding of VIDEO_LEN frames (L2-normalised)."""
        torch = self.torch
        with torch.no_grad():
            x, m = self._inputs(images, masks)
            emb = self.model.encode_video(x[None], m[None])
            return torch.nn.functional.normalize(emb, dim=-1)[0].cpu().numpy()


def extract(video: Path, frames: np.ndarray, boxes: list, encoder: EmotionCLIPEncoder) -> dict:  # fmt: skip
    """`frame_emb` [3, steps, 512], `video_emb` [3, 512] for step frames [3, steps].

    `boxes` holds a subject box (x0, y0, x1, y1) or None per step, region-major.
    """
    regions, steps = frames.shape
    images, masks = read_crops(video, frames.ravel(), boxes)
    frame_emb = encoder(images, masks).reshape(regions, steps, -1)
    pick = np.round(np.linspace(0, steps - 1, VIDEO_LEN)).astype(int)
    images, masks = images.reshape(regions, steps, *images.shape[1:]), masks.reshape(regions, steps, *masks.shape[1:])  # fmt: skip
    video_emb = np.stack([encoder.video(images[r, pick], masks[r, pick]) for r in range(regions)])  # fmt: skip
    return {"frame_emb": frame_emb.astype(np.float16), "video_emb": video_emb}
