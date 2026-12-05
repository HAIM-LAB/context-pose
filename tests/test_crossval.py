import csv
import json

import numpy as np
import pytest

from asd_contextpose.crossval import assign_folds, main
from asd_contextpose.votes import best_threshold, vote_labels


def test_folds_keep_participants_together_and_balance_categories():
    rows = [
        {"participant_id": f"{category}-{n}", "category": category}
        for category in ("a", "b")
        for n in range(6)
        for _ in range(2)  # two clips per participant
    ]
    fold_of = assign_folds(rows, folds=3, seed=0)
    assert set(fold_of) == {row["participant_id"] for row in rows}
    for category in ("a", "b"):
        folds = [fold_of[f"{category}-{n}"] for n in range(6)]
        assert sorted(folds) == [0, 0, 1, 1, 2, 2]


def test_every_clip_is_scored_once_out_of_fold(make_manifest, tmp_path):
    manifests = [
        make_manifest(split, participant=f"p{n}", recording=f"r{n}")
        for n, split in enumerate(["train"] * 4 + ["val"] * 2)
    ]
    output = tmp_path / "cv"
    main(
        ["--manifests", *map(str, manifests), "--folds", "3", "--output", str(output)]
        + ["--text-dim", "8", "--num-joints", "3", "--joint-features", "3"]
        + ["--epochs", "1", "--batch-size", "2"]
    )
    report = json.loads((output / "cv_report.json").read_text())
    scored = [(p["participant_id"], p["path"]) for p in report["predictions"]]
    assert len(scored) == len(set(scored)) == 12  # 6 participants x 2 clips
    for p in report["predictions"]:
        for split in ("train", "val"):
            with (output / f"fold_{p['fold']}" / f"{split}.csv").open() as handle:
                seen = {row["participant_id"] for row in csv.DictReader(handle)}
            assert p["participant_id"] not in seen
    assert report["model"]["n"] == 12


def test_rejects_test_manifests(make_manifest, tmp_path):
    with pytest.raises(SystemExit):
        main(["--manifests", str(make_manifest("test")), "--output", str(tmp_path)])


def vote_manifests(make_manifest):
    """Six participants: even ones majority positive/high, odd ones not.

    The final annotation is positive/high for the first four, so it disagrees
    with the vote majority for participants 1 and 3.
    """
    manifests = []
    for n, split in enumerate(["train"] * 4 + ["val"] * 2):
        high = n % 2 == 0
        votes = {
            "valence_votes": "1|1|0" if high else "0|0|1",
            "arousal_votes": "1|1|-1" if high else "-1|-1|1",
        }
        share = np.float32(2 / 3 if high else 1 / 3)
        final = np.float32(0.4 if n < 4 else -0.4)
        manifests.append(
            make_manifest(
                split,
                participant=f"p{n}",
                recording=f"r{n}",
                metadata=votes,
                overrides={
                    "votes": np.array([share, share]),
                    "target": np.array([final, final]),
                },
            )
        )
    return manifests


@pytest.mark.parametrize("objective", ["regression", "votes", "final"])
def test_classification_report_scores_the_final_annotation(
    make_manifest, tmp_path, objective
):
    output = tmp_path / "cv"
    main(
        ["--manifests", *map(str, vote_manifests(make_manifest)), "--folds", "3"]
        + ["--output", str(output), "--objective", objective]
        + ["--text-dim", "8", "--num-joints", "3", "--joint-features", "3"]
        + ["--epochs", "1", "--batch-size", "2"]
    )
    report = json.loads((output / "cv_report.json").read_text())
    assert report["objective"] == objective
    assert ("mean_bce" in report["model"]) == (objective != "regression")
    majority = {}
    for prediction in report["predictions"]:
        assert prediction["classes"] == [int(t > 0) for t in prediction["target"]]
        calls = majority.setdefault(prediction["fold"], prediction["calls"]["majority"])
        assert prediction["calls"]["majority"] == calls  # one class per fold
    for target in ("valence", "arousal"):
        entry = report["classification"][target]
        assert entry["n"] == 12 and entry["positives"] == 8  # vote majority: 6
        assert set(entry) >= {"model", "lookup", "annotators"}
        assert 0 <= entry["model"]["auc"] <= 1


def test_best_threshold_and_vote_labels():
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert best_threshold(scores, np.array([0, 0, 1, 1])) == pytest.approx(0.5)
    shares, classes = vote_labels(
        [{"valence_votes": "1|0|", "arousal_votes": "1|1|-1"}]
    )
    np.testing.assert_allclose(shares, [[0.5, 2 / 3]])
    assert classes.tolist() == [[-1, 1]]  # valence tie, arousal high


def test_classes_objective_scores_the_holdout_with_every_fold(make_manifest, tmp_path):
    labels = [(-0.5, -1.0), (0.0, 0.0), (1.0, 0.5)]
    manifests = [
        make_manifest(
            "train",
            participant=f"p{n}",
            recording=f"r{n}",
            metadata=dict(
                zip(("final_valence", "final_arousal"), map(str, labels[n % 3]))
            ),  # fmt: skip
        )
        for n in range(6)
    ]
    holdout = make_manifest(
        "test",
        participant="held",
        recording="held",
        metadata={"final_valence": "1.0", "final_arousal": "-0.5"},
    )
    output = tmp_path / "cv"
    main(
        ["--manifests", *map(str, manifests), "--holdout", str(holdout)]
        + ["--folds", "3", "--output", str(output), "--objective", "classes"]
        + ["--text-dim", "8", "--num-joints", "3", "--joint-features", "3"]
        + ["--epochs", "1", "--batch-size", "2"]
    )
    report = json.loads((output / "cv_report.json").read_text())
    assert {len(p["pred"]) for p in report["predictions"]} == {4}
    assert sorted(p["fold"] for p in report["holdout"]) == [0, 0, 1, 1, 2, 2]
    assert {tuple(p["target"]) for p in report["holdout"]} == {(1.0, -0.5)}
    assert "valence" in report["model"] and "mean_loss" in report["model"]
