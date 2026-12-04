import cv2
import numpy as np

from asd_contextpose import motion_features as mf
from asd_contextpose import motion_variants as mv
from asd_contextpose import video_features as vf


def texture(size: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = (rng.random((size, size)) * 255).astype(np.uint8)
    return cv2.GaussianBlur(image, (0, 0), 1.5)


def test_crop_box_matches_the_video_crop():
    frame = np.zeros((240, 320, 3), np.uint8)
    frame[100:110, 150:160] = 255  # a white square
    centre, side = np.array([155.0, 105.0]), 60.0
    crop = vf.crop(frame, centre, side)
    grey = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), (vf.HOG_SIZE,) * 2)
    to_crop = mv.to_crop(mv.crop_box(centre, side, 320, 240))
    x, y = (to_crop @ [155, 105, 1])[:2]
    assert grey[int(y), int(x)] > 200 and grey[5, 5] == 0


def test_camera_transform_is_fitted_to_the_background():
    rng = np.random.default_rng(0)
    background = rng.uniform(0, 320, (60, 2)).astype(np.float32)
    background = background[~mv.inside(background, (100.0, 60.0, 120.0))]
    child = rng.uniform(110, 210, (40, 2)).astype(np.float32)  # inside the crop
    pa = np.concatenate([background, child])
    pb = np.concatenate([background + [3, -2], child + [-9, 7]])
    transform = mv.camera_transform(pa, pb, (100.0, 60.0, 120.0))
    np.testing.assert_allclose(transform[:2, 2], [3, -2], atol=0.1)
    np.testing.assert_allclose(transform[:2, :2], np.eye(2), atol=0.01)


def test_aligned_differences_cancel_a_camera_pan():
    big = texture(140)
    grey = [
        big[10 : 10 + vf.HOG_SIZE, 10 + 2 * t : 10 + 2 * t + vf.HOG_SIZE]
        for t in range(4)
    ]
    pan = np.tile(np.array([[1, 0, -2], [0, 1, 0], [0, 0, 1.0]]), (3, 1, 1))
    raw = mv.aligned_differences(grey, np.tile(np.eye(3), (3, 1, 1)))
    aligned = mv.aligned_differences(grey, pan)
    assert aligned[:, :, :-4].mean() < 0.1 * raw.mean()
    shifts = mv.cell_shifts(grey, np.tile(np.eye(3), (3, 1, 1)))
    np.testing.assert_allclose(np.median(shifts[..., 0]), -2, atol=0.3)


def test_still_window_gives_finite_flow_free_features():
    grey = [texture(vf.HOG_SIZE)] * mf.MOTION_WINDOW
    cameras = np.tile(np.eye(3), (mf.MOTION_WINDOW - 1, 1, 1))
    descriptor, energy, differences = mv.diff_descriptor(grey, cameras, 0.0)
    assert descriptor.shape == (mf.MOTION_DIM,) and np.isfinite(descriptor).all()
    assert energy.max() == 0
    history = mv.history_descriptor(differences)
    assert history.shape == (mv.MHI_DIM,) and history.max() == 0


def test_codec_vectors_point_from_the_reference_to_the_frame():
    fields = ("source", "w", "h", "dst_x", "dst_y", "motion_x", "motion_y")
    vectors = np.zeros(2, dtype=[(f, "i4") for f in fields] + [("motion_scale", "u2")])
    # past reference: the block came from 2 px to the right, so it moved left
    vectors[0] = (-1, 16, 16, 8, 8, 8, 0, 4)
    # future reference: the block goes 1 px down
    vectors[1] = (1, 16, 16, 24, 8, 0, 4, 4)
    field = mv.vector_field(vectors, 16, 32)
    np.testing.assert_allclose(field[0, 0], [-2, 0])
    np.testing.assert_allclose(field[0, 7], [0, 1])
