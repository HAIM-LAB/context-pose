import numpy as np

from asd_contextpose import tenfold
from asd_contextpose.crossval import fixed_folds


def test_copies_map_to_their_original():
    assert tenfold.source_name("9_v_ArmFlapping_09_seg1_ctx_rot") == (
        "9_v_ArmFlapping_09_seg1_ctx",
        "rot",
    )
    assert tenfold.source_name("v_Head_banging_19_ctx_cj") == ("v_Head_banging_19_ctx", "cj")  # fmt: skip
    assert tenfold.source_name("v_Spinning_03_ctx") == ("v_Spinning_03_ctx", "original")


def test_fixed_folds_test_from_the_end_and_validate_on_the_fold_before():
    rows = [{"fold": f"F{k}"} for k in range(1, 11)]
    run_of = fixed_folds(rows, "fold")
    assert run_of["F10"] == 0 and run_of["F9"] == 1 and run_of["F1"] == 9
    # crossval validates run k on the fold that run k + 1 tests
    test = {run: fold for fold, run in run_of.items()}
    val = {run: test[(run + 1) % 10] for run in range(10)}
    assert val[0] == "F9" and val[8] == "F1" and val[9] == "F10"
    assert sorted(test.values()) == sorted(run_of)


def test_event_text_follows_the_template():
    none = dict.fromkeys(tenfold.PHRASES, 0)
    assert tenfold.event_text(none) == tenfold.NO_EVENT
    two = {**none, "social_interaction": 1, "auditory_event": 1}
    assert tenfold.event_text(two) == "During the main event, people interact and a sound is heard."  # fmt: skip
    three = {**two, "activity_object_change": 1}
    assert tenfold.event_text(three) == (
        "During the main event, people interact, a sound is heard, and an "
        "activity or an object in the environment changes."
    )


def test_flanks_are_five_seconds_unless_the_event_would_vanish():
    assert tenfold.flank_frames(30 * 12, 30.0) == 150  # 2 s event left
    assert tenfold.flank_frames(30 * 10, 30.0) == 100  # no event: thirds
    assert tenfold.flank_frames(int(30 * 8.8), 30.0) == 88


def test_step_bins_cover_the_region_without_empty_bins():
    for start, end in ((0, 150), (150, 170), (10, 45)):
        bins = tenfold.step_bins(start, end)
        assert len(bins) == tenfold.STEPS and all(len(b) for b in bins)
        assert bins[0].start == start and bins[-1].stop == end


def test_face_steps_average_found_frames_and_mask_the_rest():
    frames = 96
    found = np.zeros(frames, bool)
    found[:32] = True  # a face only in the pre-event region
    embed = np.full((frames, tenfold.FACE_DIM), np.nan, np.float32)
    embed[found] = np.arange(32, dtype=np.float32)[:, None]
    regions = tenfold.face_regions({"face_found": found, tenfold.FACE_KEY: embed}, frames, 32)  # fmt: skip
    pre, event = regions["pre_face"], regions["event_face"]
    assert pre[:, -1].all() and not event[:, -1].any()
    assert np.allclose(pre[:, 0], np.arange(32)) and not event.any()
    # a clip whose features have no embedding arrays gets the no-face mask
    empty = tenfold.face_regions({"face_found": np.zeros(frames, bool)}, frames, 32)
    assert all(not r.any() for r in empty.values())


def test_confusion_counts_rows_true_columns_predicted():
    from asd_contextpose.tenfold_tables import confusion

    target = np.array([[-0.5, 0.2], [0.0, -0.4], [0.6, 0.0], [0.6, -0.1]])
    probs = np.array(
        [
            [0.7, 0.2, 0.1, 0.9],  # negative called negative; high called high
            [0.1, 0.2, 0.7, 0.8],  # neutral called positive; low called high
            [0.1, 0.1, 0.8, 0.2],  # positive called positive; high (0) called low
            [0.1, 0.1, 0.8, 0.1],  # positive called positive; low called low
        ]
    )
    m = confusion(probs, target)
    assert m["valence"].tolist() == [[1, 0, 0], [0, 0, 1], [0, 0, 2]]
    assert m["arousal"].tolist() == [[1, 1], [1, 1]]


def test_stream_arrays_append_the_face_seen_flag(tmp_path):
    steps, rng = tenfold.STEPS, np.random.default_rng(0)
    tracked = rng.random((3, steps)) > 0.5
    dims = {"vst": 1024, "hoghof": 274, "motion": 53, "vst_motion": 1024}
    cache = {k: rng.random((3, steps, d)).astype(np.float16) for k, d in dims.items()}
    cache["eclip_frame"] = rng.random((3, steps, 512)).astype(np.float16)
    np.savez(tmp_path / "f.npz", tracked=tracked, eclip_video=np.zeros((3, 512)), **cache)  # fmt: skip
    out = tenfold.stream_arrays(tmp_path / "f.npz")
    assert out["event_vst"].shape == (steps, 1025) and out["post_eclip"].shape == (steps, 513)  # fmt: skip
    assert out["pre_motion"].dtype == np.float32
    assert np.array_equal(out["event_hoghof"][:, -1], tracked[1].astype(np.float32))
    assert np.allclose(out["post_vst_motion"][:, :-1], cache["vst_motion"][2])
