# ASBD+AAD_combined: dataset checks

Checked on 2026-12-08, before any experiments were run; updated 2026-12-10
with the new AAD context clips, VLM embeddings and context annotations.

- Dataset folder: `dataset/ASBD+AAD_combined/{train,test}/*.mp4`
- Label sheet: `dataset/ASBD+AAD_combined/ASBD_plus_AAD_annotated_splited.xlsx`
  - The `ASBD_Plus_AAD` tab has one row per clip.
  - The `Split_summary` tab describes how the split was made.

## Summary

The dataset is usable. Every clip has a row in the sheet, every row has both
labels, every video decodes, and no subject group is split between train and
test.

Two clips were in the wrong folder; they have now been moved (issue 1). The
AAD context clips and their VLM embeddings now match our clips (issues 9 and
10). The classes are decided (issue 3). All 190 clips now have context annotations
in the sheet (issue 4). Three decisions are still open before the experiments
can be run: which annotations to use (issue 4), the short clips (issue 6) and
the flagged clips (issue 8).

| | All | Train | Test |
|---|---|---|---|
| Clips | 190 | 152 | 38 |
| Subject groups | 107 | 80 | 27 |
| ASBD | 170 | 137 | 33 |
| AAD | 16 | 12 | 4 |
| YouTube | 4 | 3 | 1 |

## What was checked and passed

- **Sheet and folders agree.** The folders hold 190 mp4 files and the sheet has
  190 rows. Every clip name appears in both, with no duplicates, no blank rows
  and no stray whitespace.
- **Every video decodes.** Each file was decoded in full with ffmpeg, with no
  errors. All are H.264 with an AAC audio track.
- **Labels are complete.** Every row has a numeric `final_valence` and
  `final_arousal` in [-1, 1].
- **Final scores match their definition.** `final_*` is the average of Dr. Tracey's
  rating and the three-rater mean (`V_hat by 3`, `A_hat by 3`). For the 20 new clips
  the only differences are rounding to two decimals.
- **The sheet's class columns match its own rule.** `valence_class` and `arousal_class`
  agree with the neutral band |x| ≤ 0.33 on every row.
- **No subject is in both train and test.** Each of the 107 `subject_group` values
  sits wholly in one split, and every row has a group.
- **The 170 ASBD clips are the `new_clips` clips.** Each one is byte-identical to the
  clip of the same name in `dataset/new_clips`. Its `final_valence` and
  `final_arousal` are identical to `Final_videos_ratings_v1.xlsx`. Their
  existing pose, face, VLM, EmotionCLIP, video, motion and multi-level features
  can therefore be reused.
- **No file is duplicated.** No two clips in the dataset are byte-identical.

## Issues

### 1. Two clips were in the wrong folder (fixed)

| Clip | Folder on disk | Sheet `FolderName` |
|---|---|---|
| `112_v_HeadBanging_27_seg1_ctx` | test | train |
| `122_v_HeadBanging_36_seg1_ctx` | train | test |

The `Split_summary` tab lists `122_v_HeadBanging_36_seg1_ctx` as a manual move
to test, so the folders had not been updated after the split was finalised.
Each clip is the only member of its subject group, so neither placement leaks
a subject across splits.

**Fix:** both files were moved to the folder the sheet gives. The folders now
match `FolderName` for all 190 clips, and the counts are unchanged at 152 train
and 38 test.

### 2. The split differs from the `new_clips` split

54 of the 170 ASBD clips are in the other split from where they were in
`dataset/new_clips`:

- 27 moved from train to test;
- 27 moved from test to train.

The new split is grouped by subject, as `Split_summary` describes (a grouped
search with seed 42 over 20,000 trials, plus 4 manual moves). The cost is that
results on this dataset cannot be compared row for row with the `new_clips`
tables.

### 3. The sheet defines different classes from the `new_clips` rule (decided)

**Decision (2026-12-10):** the `new_clips` rule. Valence has three classes:
negative (< 0), neutral (exactly 0) and positive (> 0). Arousal has two:
positive (>= 0, so 0 counts as positive) and negative (< 0). The sheet's
`valence_class` and `arousal_class` columns are not used.

The sheet's `valence_class` and `arousal_class` columns use a neutral band of
|x| ≤ 0.33 for both dimensions, so arousal also has three classes. The `new_clips`
experiments used a different rule:

- valence: neutral only when the value is exactly 0;
- arousal: two classes, high when the value is 0 or more.

| | Rule | Negative | Neutral | Positive |
|---|---|---|---|---|
| Valence | `new_clips` (exactly 0 is neutral) | 16 | 20 | 154 |
| Valence | sheet (|x| ≤ 0.33 is neutral) | 15 | 44 | 131 |
| Arousal | `new_clips` (≥ 0 is high) | 135 low | – | 55 high |
| Arousal | sheet (|x| ≤ 0.33 is neutral) | 133 | 9 | 48 |

Per split under the `new_clips` rule:

| Split | Valence neg / neu / pos | Arousal low / high |
|---|---|---|
| Train | 12 / 13 / 127 | 111 / 41 |
| Test | 4 / 7 / 27 | 24 / 14 |

Per split under the sheet's band:

| Split | Valence neg / neu / pos | Arousal neg / neu / pos |
|---|---|---|
| Train | 11 / 35 / 106 | 109 / 6 / 37 |
| Test | 4 / 9 / 25 | 24 / 3 / 11 |

Under the band, neutral arousal is very small: 6 clips in train and 3 in test.
`v_Spinning_19_ctx` has arousal of exactly -0.33, on the band edge. The mean
before rounding would have been -0.335, outside the band.

### 4. Context annotations: now in the sheet, but from one annotator (decision needed)

**Update 2026-12-10.** `ASBD_plus_AAD_annotated_splited.xlsx` now has the five
context indicators as `value:confidence` columns: social interaction, auditory
event, activity/object change, visual/media event and No Event.

**Complete.** All 190 clips, including the 20 new ones, have all five cells.
Every cell is well formed (value 0 or 1, confidence 1–5). Confidences are high:
840 of the 950 cells are 5, 92 are 4 and 18 are 3.

**For ASBD, these are Olivia's annotations, not the consensus the earlier runs
used.** For all 170 ASBD clips, every cell (value and confidence) is identical
to `ContextAnnotation_Olivia_v3.xlsx`. The `new_clips` runs trained on the
three-annotator consensus in `Final_Annotation_v2.xlsx`. The training data's
context vector equals the consensus for all 164 clips, and its event text equals
`ASD_ContextPose_Main_Event_Text_Natural.csv`.

The sheet differs from the consensus in 116 of 850 cells (86% agree), in 82
of the 170 ASBD clips:

| Indicator | Cells that differ |
|---|---|
| Social interaction | 32 |
| Auditory event | 32 |
| Activity/object change | 27 |
| No event | 19 |
| Visual/media event | 6 |

The 20 new clips have only these annotations; no consensus exists for them.
The sheet does not say who annotated them; the table below assumes Olivia.

**Three rows contradict themselves.** In each, No Event is 1 alongside another
indicator:

| Clip | Split | Sheet (Olivia) | Consensus |
|---|---|---|---|
| `4_v_ArmFlapping_04_seg2_ctx` | train | social + no event | social |
| `4_v_ArmFlapping_04_seg3_ctx` | train | social + no event | social |
| `5_v_ArmFlapping_05_seg2_ctx` | train | auditory + no event | no event |

The model's context input is the four event indicators. "No event" is the case
where all four are 0, so it is not an input of its own. Deriving No Event from
the other four resolves all three rows; `load_single_annotator` drops them
instead.

**The event text can be generated.** The sentence in
`ASD_ContextPose_Main_Event_Text_Natural.csv` follows a fixed rule from the four
indicators. The rule reproduces all 192 existing sentences:

- the phrases are "people interact", "a sound is heard", "an activity or an
  object in the environment changes" and "a visual or media-related event occurs";
- they are joined as "During the main event, X." / "X and Y." / "X, Y, and Z.";
- when no indicator is set, the sentence is "No specific environmental event is
  annotated during the main event clip."

The rule covers combinations the CSV never needed: social + activity change
(4 clips under the sheet, including `v_Head_banging_42` and `v_Head_banging_43`),
visual/media only (4 clips, including `v_Arm_flapping_10` and
`v_Head_banging_22`), and all four (2 clips).

**Rows affected.** The annotation stream (A) and the event-text offset are used
by 43 of the 89 table rows (39 of the 72 in the four tables, and 4 of the 17
multi-level rows). The other 46 rows do not use the annotations.

**Decision needed: which annotations to use.**

| Option | ASBD clips (170) | New clips (20) | Trade-off |
|---|---|---|---|
| A. The sheet for all clips | Olivia | sheet | One annotator throughout. 82 ASBD clips change from the earlier runs, so the annotation rows are not comparable with them. |
| B. Consensus where it exists | consensus | sheet | ASBD as in the earlier runs, but two sources: 11% of clips (20 of 190) come from a single annotator. If that is Olivia, her annotations differ from the consensus on 48% of the ASBD clips. |

The VLM stream (V) is not a human annotation. It holds scene descriptions that
Qwen3-Omni generated for each clip (`dataset/VLM_embeddings`; the new clips'
are in `AAD_Context_Clips_embeddings`, issue 9), so it is not affected by this
decision.

### 5. The 20 new clips have no features yet

The 20 new clips now have VLM embeddings (issue 9), but no pose, face,
EmotionCLIP, video, motion or multi-level features yet. All of these can be
extracted here from the videos. Unlike
the ASBD clips, they vary widely in format:

| Property | Range |
|---|---|
| Resolution | 320×240 to 1920×1080, landscape and portrait |
| Frame rate | 14 to 30 fps, including non-standard rates (21.87, 29.95) |
| Duration | 8.8 s to 135.8 s |

Face features need the most work. `asd_contextpose.face` crops each face
around the tracked pose keypoints, so it can only run after pose extraction
(ViTPose 133-keypoint, then the clean and gap-fill steps). The order for the 20
clips is: pose, then face, then the other streams.

Two existing behaviours make a missing face cache easy to miss:

- `prepare --face` treats a missing cache as "no usable face" and fills zeros
  without any error. If the 20 clips were trained now, they would silently
  have no face input.
- The cache is looked up under the clip's split folder
  (`FaceFeatures/<FolderName>/<clip>.npz`). 52 ASBD clips that changed split
  (issue 2) have their cache under the old folder, so they would also silently
  lose their face input. The runner must find caches by clip name, or the
  caches must be re-filed under the new split.

`15_v_ArmFlapping_15_seg2_ctx` has pose but no face cache, because at 10.00 s
it has no event frames (issue 6).

### 6. Three clips are too short for the 5 s context window (decision needed)

The pipeline takes 5 s before the event and 5 s after it, so a clip must be
longer than 10 s to keep any event frames.

| Clip | Split | Duration |
|---|---|---|
| `v_Arm_flapping_21_ctx` | test | 8.96 s |
| `v_Spinning_03_ctx` | test | 8.85 s |
| `15_v_ArmFlapping_15_seg2_ctx` | train | 10.00 s |

The two new clips are half of the four AAD clips in the test set. They can be
kept by using a shorter context window for short clips, or dropped.

### 7. Five ASBD clips have no usable pose

These clips were already excluded from the `new_clips` runs. Each has a region
(before, during or after the event) in which the child is never detected.

| Clip | Split |
|---|---|
| `126_v_HeadBanging_39_seg2_ctx` | train |
| `161_v_Spinning_48_seg2_ctx` | train |
| `66_v_Spinning_16_seg2_ctx` | train |
| `91_v_ArmFlapping_41_seg1_ctx` | train |
| `75_v_Spinning_25_seg1_ctx` | test |

**Expected usable clips:** about 147 train and 35 test if the short clips are
dropped (37 test if they are kept). This assumes the new clips pass detection.

### 8. Dr. Tracey flagged 30 clips (for information)

The `Comment by Dr. tracey` column flags 30 clips, 15 in train and 15 in test.
That is 39% of the test set. The comments:

| Comment | Clips |
|---|---|
| too young / typical development | 13, 15, 4, 5 and 78 (`_ArmFlapping_` clips) |
| finger/hand, not arm flapping | `9_v_ArmFlapping_09`, segments 1 to 6 |
| not spinning / head shaking | `68_v_Spinning_18`, segments 4 to 7 |
| body rocking or rocking | `124_v_HeadBanging_38_0` segments 1 to 3, `44_v_HeadBanging_19_seg1`, `v_Head_banging_24` |
| dancing / no head banging | `47_v_HeadBanging_22`, segments 1 and 3 |
| rolling / flailing | `59_v_Spinning_09`, segments 2 and 3 |
| playing or prompted, not repetitive | `156_v_Spinning_43_seg1`, `102_v_ArmFlapping_52_seg3`, `v_Spinning_03` |

The `new_clips` runs ignored this column and kept every clip. The comments
question whether the clip shows the labelled behaviour, not the valence or
arousal ratings themselves.

### 9. AAD VLM embeddings (fixed)

**Current: `dataset/ASBD+AAD_combined/AAD_Context_Clips_embeddings/`** (added
2026-12-10). It has 20 files, one for each AAD/YouTube clip, made by running the
VLM on `AAD_Context_Clips` (issue 10). Every check passes:

| Check | Result |
|---|---|
| One file per clip | all 20 clips present, none extra |
| File name = clip in the stored `source_path` (key and `metadata_json`) | 20 of 20 |
| Same format as `dataset/VLM_embeddings` (keys, types, shapes) | yes |
| Same settings (`embedding_model`, `embedding_dimensions`, `description_mode`, `aggregation`) | yes: MiniLM-L6-v2, 384-d, "enriched", L2-normalised mean |
| Windows: 6 s, every 5 s, from 0 s to the end of our clip | 20 of 20; the last window ends at the clip's duration (8.85 s to 135.77 s) |
| No failed windows | 0 failed |
| Window embeddings unit length, finite; `clip_embedding` = normalised mean of them | yes |
| Re-encoding the stored descriptions with MiniLM reproduces the stored embeddings | yes (minimum cosine 0.9999998, as for the ASBD files) |
| Description template (`Scene` / `Child actions` / `Audible context` / `Observed contextual events`) | as for the ASBD files |
| Descriptions match the clip's frames | 20 of 20; e.g. the car seat of `v_Arm_flapping_04`, the bicycle helmet of `v_Head_banging_22`, the playground spinning seat of `v_Spinning_03` |

**For information:**

- 13 of the 20 are marked `needs_review`, after the pipeline's audit removed
  invalid model timestamps. That is in line with the ASBD files, 137 of 193 of
  which are marked the same way. Those flags concern the
  model's per-window event labels and timestamps, not the descriptions; the
  models use only `clip_embedding`.
- The AAD embeddings sit slightly further from the ASBD centroid than the ASBD
  clips do (mean cosine 0.82 against 0.86). They are more varied footage, much
  of it with text overlays from YouTube and TikTok, and several descriptions
  mention that text.
- `PROMPT.txt` now starts with a stray "So " before "You are an
  evidence-grounded…". If the run used this file, its prompt differs from the
  ASBD run by that word.

**Earlier upload (`AAD_VLM/`, 2026-12-09, now removed).** It had 17 files
under shuffled names: each `source_path` named a different clip from its file.
Three clips were missing. 14 of the 17 were made from longer videos of the same
name, up to 590 s for the 56 s `v_Head_banging_24`, so their `clip_embedding`
mostly described footage outside our clips. Those files are not used.

### 10. `AAD_Context_Clips` matches our AAD clips (fixed)

`dataset/ASBD+AAD_combined/AAD_Context_Clips/` was first uploaded with 19
videos under shuffled names: each was byte-identical to one of our clips but
named after another, and `v_Head_banging_26` was missing. It was replaced on
2026-12-09.

The new folder has 20 videos, one for each AAD/YouTube clip. Each is
byte-identical to our clip of the same name, in train or test, so durations,
resolutions, frame rates and frame counts all agree. Every file decodes
without errors.

The only difference is a name: `v_Head_banging_41.mp4` has no `_ctx` suffix.
It is identical to our `v_Head_banging_41_ctx.mp4`.

## Open decisions

| # | Decision | Options |
|---|---|---|
| 3 | Classes | **decided:** the `new_clips` rule (valence neutral only at exactly 0; binary arousal, 0 counts as positive) |
| 4 | Annotations | **all 190 clips now annotated in the sheet.** Use the sheet for every clip (Olivia's for ASBD), or the consensus for ASBD plus the sheet for the 20 new clips |
| 9 | AAD VLM embeddings | **resolved:** `AAD_Context_Clips_embeddings` covers all 20 clips and passes every check |
| 6 | Short clips | a shorter context window for clips of 10 s or less, or drop them |
| 8 | Flagged clips | keep all (as in `new_clips`), or drop the 30 flagged clips |
