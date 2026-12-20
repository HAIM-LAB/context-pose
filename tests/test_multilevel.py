import numpy as np
import pytest
import torch

from asd_contextpose import ModelConfig, build_model
from asd_contextpose import multilevel as ml
from asd_contextpose import multilevel_features as mlf


def multilevel_inputs(config, batch=2):
    out = {}
    for key, (_, kind, _, shape) in config.multilevel_keys.items():
        if kind == "tracked":
            out[key] = torch.ones(batch, *shape, dtype=torch.float16)
        else:
            out[key] = torch.randn(batch, *shape).half()
    return out


def video_config(**kwargs):
    return ModelConfig(
        4,
        11,
        4,
        steps=8,
        width=16,
        model="annotation_attention",
        subject="none",
        inputs="pose",
        **{"multilevel": (3, 4), **kwargs},
    )


def forward(model, config, extra, batch=2):
    return model(
        torch.zeros(batch, 4),
        *(torch.zeros(batch, 8, 11, 4) for _ in range(3)),
        **extra,
    )


def test_channels_follow_the_groups():
    np.testing.assert_array_equal(ml.channels(("diff",)), [18])
    assert len(ml.channels(("hog", "hof"))) == 18
    assert len(ml.channels(tuple(ml.GROUPS))) == ml.HANDCRAFTED


@pytest.mark.parametrize("mode", ml.MODES)
def test_handcrafted_branch_starts_at_zero(mode):
    plain = video_config()
    fused = video_config(
        handcrafted=("hog", "hof"), handcrafted_stages=(3, 4), handcrafted_mode=mode
    )
    base = build_model(plain).eval()
    model = build_model(fused).eval()
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(".hc" in k or "pca" in k for k in missing)
    extra = multilevel_inputs(fused)
    plain_extra = {k: v for k, v in extra.items() if "mlhc" not in k}
    if mode == "vector":
        samples = [{k: v[0] for k, v in extra.items()}]
        model.multilevel.fit_pca(samples * 2, torch.device("cpu"))
    with torch.no_grad():
        np.testing.assert_allclose(
            forward(model, fused, extra), forward(base, plain, plain_extra), atol=1e-5
        )
    pred = forward(model.train(), fused, extra)
    pred.sum().backward()
    assert model.multilevel.hc["3"].weight.grad.abs().sum() > 0


def test_multilevel_needs_known_stages_and_groups():
    with pytest.raises(ValueError):
        video_config(multilevel=(5,))
    with pytest.raises(ValueError):
        video_config(handcrafted=("nope",), handcrafted_stages=(3,))
    with pytest.raises(ValueError):
        video_config(handcrafted=("hog",), handcrafted_stages=(1,))


def test_histograms_land_in_the_cell_of_the_edge():
    image = np.zeros((224, 224), np.float32)
    image[:, 120:] = 1.0  # a vertical edge at x = 120: stage-3 cell column 7
    gx, gy = mlf.gradients(image)
    magnitude, angle = np.hypot(gx, gy), np.arctan2(gy, gx) % np.pi
    hist = mlf.histogram(magnitude, angle, mlf.HOG_BINS, np.pi, ml.NATIVE[3])
    energy = hist.sum(0)
    assert set(np.flatnonzero(energy.sum(0))) == {7}  # column 7 only
    assert hist[0].sum() == energy.sum()  # horizontal gradient: bin 0


def test_pooling_keeps_alignment():
    values = np.zeros((1, 56, 56))
    values[0, 8:12, 20:24] = 1  # one stage-1 cell block -> stored cell (2, 5)
    pooled = mlf.pool(values, ml.GRID[1])
    assert pooled.shape == (1, 14, 14)
    assert np.unravel_index(pooled[0].argmax(), (14, 14)) == (2, 5)
    assert mlf.pool(values, 14, "max")[0, 2, 5] == 1


def test_dense_sift_gives_one_descriptor_per_cell():
    rng = np.random.default_rng(0)
    grey = (rng.random((224, 224)) * 255).astype(np.uint8)
    sift = mlf.dense_sift(grey, ml.NATIVE[4])
    assert sift.shape == (32, 7, 7) and np.isfinite(sift).all()
    np.testing.assert_allclose((sift**2).sum(0), 1, atol=1e-3)  # RootSIFT
