import numpy as np
import torch

from asd_contextpose import ModelConfig, build_model
from asd_contextpose import train as training
from asd_contextpose.new_clips import arousal_class, valence_class


def test_classes_put_zero_valence_in_neutral_and_zero_arousal_in_high():
    np.testing.assert_array_equal(valence_class([-0.5, 0.0, 0.2]), [0, 1, 2])
    np.testing.assert_array_equal(arousal_class([-0.1, 0.0, 0.7]), [0, 1, 1])


def test_class_weights_balance_the_classes_present():
    targets = np.array([[1, -1], [1, -1], [1, 0], [0, -1.0]])
    weights = training.class_weights(targets)
    # valence: 3 positive, 1 neutral, no negative -> 4 / (2 * 3), 4 / (2 * 1)
    np.testing.assert_allclose(weights["valence"], [0, 2, 2 / 3])
    np.testing.assert_allclose(weights["arousal"], [4 / 6, 2])


def test_class_loss_and_metrics_agree_on_a_perfect_model():
    target = torch.tensor([[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0]])
    perfect = torch.tensor(
        [[9.0, 0, 0, -9], [0, 9, 0, 9], [0, 0, 9, 9]]
    )  # three valence logits, arousal log-odds
    weights = training.class_weights(target.numpy())
    loss = training.class_loss(perfect, target, weights)
    assert loss.shape == (3, 2) and loss.max() < 1e-3
    metrics = training.class_metrics(perfect.numpy(), target.numpy())
    assert metrics["valence"]["auc"] == 1.0 and metrics["arousal"]["auc"] == 1.0
    assert metrics["mean_loss"] < 1e-3
    for name in ("valence", "arousal"):
        assert metrics[name]["accuracy"] == metrics[name]["balanced_accuracy"] == 1.0


def test_balanced_accuracy_weighs_each_class_equally():
    target = np.array([[1.0, 1], [1, 1], [1, 1], [-1, -1]])
    always_positive = np.tile([0.0, 0, 9, 9], (4, 1))
    metrics = training.class_metrics(always_positive, target)
    assert metrics["valence"]["accuracy"] == metrics["arousal"]["accuracy"] == 0.75
    # recall 1 on the positive class, 0 on the other class present
    assert metrics["valence"]["balanced_accuracy"] == 0.5
    assert metrics["arousal"]["balanced_accuracy"] == 0.5


def test_class_priors_per_group():
    rows = [{"event": "a"}] * 3 + [{"event": "b"}]
    targets = np.array([[1, 1], [1, 1], [-1, -1], [0, 1.0]])
    residual = training.group_class_logits(rows, targets, "event")
    assert set(residual["groups"]) == {"a"}  # b has fewer than 3 clips
    logits = np.array(residual["groups"]["a"])
    # counts + 1: negative 2, neutral 1, positive 3
    np.testing.assert_allclose(np.exp(logits[:3]), [2 / 6, 1 / 6, 3 / 6])
    assert logits[3] > 0  # two of three high


def test_classes_objective_outputs_four_values():
    config = ModelConfig(4, 11, 4, steps=8, width=16, objective="classes")
    model = build_model(config)
    pred = model(
        torch.randn(2, 4),
        *(torch.randn(2, 8, 11, 4) for _ in range(3)),
    )
    assert pred.shape == (2, 4)


def test_each_hoghof_pair_follows_its_vst_row():
    from asd_contextpose.new_clips_tables import video_rows

    rows = video_rows()
    runs = [run for *_, run in rows]
    for twin, vst in (("E_H", "E_VST"), ("H_A", "VST_A"), ("H_F", "VST_F")):
        at = runs.index(f"final/video/{vst}")
        assert runs[at + 1] == f"final/video/{twin}"
        assert rows[at + 1][0] == rows[at][0]  # same group
    labels = {label for _, label, _ in rows}
    assert {"EmotionCLIP + HOG-HOF", "Annotation + HOG-HOF", "Face + HOG-HOF"} <= labels
