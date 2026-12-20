import torch

from asd_contextpose import video_augment as va


def test_every_augmentation_is_the_same_on_every_frame():
    # A still clip must stay still: no per-frame rotation, colour, light or noise.
    generator = torch.Generator().manual_seed(0)
    frame = torch.rand(1, 3, 24, 32, generator=generator)
    clip = frame.repeat(5, 1, 1, 1)
    for _ in range(10):
        params = va.sample(generator)
        out = va.apply(clip, params, torch.Generator().manual_seed(1))
        assert torch.equal(out, out[:1].expand_as(out))
        # and each frame is what the same draw does to that frame alone
        alone = va.apply(frame, params, torch.Generator().manual_seed(1))
        assert torch.allclose(out[:1], alone, atol=1e-6)


def test_frame_differences_survive_the_augmentation():
    # Motion is kept: identical frames stay identical, different ones differ.
    generator = torch.Generator().manual_seed(2)
    clip = torch.rand(2, 3, 16, 16, generator=generator)
    clip[1] = clip[0]
    clip[1, :, 4:8, 4:8] = 0.5
    out = va.apply(clip, va.sample(generator), generator, ("noise",))
    moved = (out[1] - out[0]).abs() > 1e-6
    assert moved[:, 4:8, 4:8].any() and not moved[:, 8:, 8:].any()


def test_parameters_stay_in_range():
    generator = torch.Generator().manual_seed(3)
    for _ in range(200):
        p = va.sample(generator)
        assert abs(p.angle) <= va.ROTATION
        assert all(
            1 - va.JITTER <= f <= 1 + va.JITTER
            for f in (p.brightness, p.contrast, p.saturation)
        )
        assert va.ILLUMINATION[0] <= abs(p.amplitude) <= va.ILLUMINATION[1]
        assert va.NOISE[0] <= p.noise <= va.NOISE[1]


def test_zero_rotation_is_the_identity():
    frames = torch.rand(2, 3, 20, 30, generator=torch.Generator().manual_seed(4))
    assert torch.allclose(va.rotate(frames, 0.0), frames, atol=1e-5)
