# Multi-level fusion of Video Swin features with hand-crafted features

This document explains the multi-level fusion experiment: what the idea is,
how each feature is computed, how the features are aligned and fused, and how
the experiment was run and evaluated. The code is in
`src/asd_contextpose/multilevel_features.py` (feature extraction),
`src/asd_contextpose/multilevel.py` (the fusion module) and
`src/asd_contextpose/new_clips_runs.py` (the experiment grid). The results are
in `reports/new_clips_results.md` (section "Multi-level fusion") and
summarised at the end of this document.

## 1. The idea

The suggestion (from a collaborator) was to complement the features a deep
video model learns with established hand-crafted features, at several levels
of the network rather than only at the end:

1. compute HOG and HOF at several scales and spatially align each scale with
   the feature map of a matching layer, using max pooling, average pooling or
   interpolation to match the spatial size, and concatenate them with that
   layer's features;
2. or bring them in as vectors, reduced with PCA, possibly to a different size
   per layer;
3. do the same with SIFT;
4. apply established filters (Gabor, Sobel, Laplacian) as fixed,
   non-trainable kernels to the input or to an earlier layer's feature map,
   resize the responses and concatenate them with a later layer;
5. measure what each hand-crafted feature contributes, alone and combined.

Until now every stream reached our model as one vector per time step: the
Video Swin Transformer (VST) stream is the backbone's last stage averaged
over space and time, and HOG-HOF is a coarse 4 x 4 grid over a 96-pixel crop.
They met only in the small temporal model, after the information about where
in the frame something happens had been averaged away. The point of the
multi-level design is to keep that spatial information: a hand-crafted
descriptor of a patch of the crop is placed next to the network's features for
the same patch, at several depths of the network.

## 2. The backbone and its levels

The backbone is the frozen Kinetics-400 Swin3D-B (torchvision, ImageNet-22K
pre-training), the same network as the VST stream. A window is 16 frames at
15 fps (about 1 s) of a 224 x 224 crop centred on the child (4.5 shoulder
widths square, 0.9 shoulder widths below the shoulder midpoint). The patch
embedding groups 2 frames x 4 x 4 pixels, so time is halved to 8 slots, and the
four stages give:

| Stage | Grid (cells) | Pixels of the crop per cell | Channels |
|---|---|---|---|
| 1 | 56 x 56 | 4 x 4 | 128 |
| 2 | 28 x 28 | 8 x 8 | 256 |
| 3 | 14 x 14 | 16 x 16 | 512 |
| 4 | 7 x 7 | 32 x 32 | 1024 |

Each stage map is averaged over its 8 time slots (motion within the window is
carried by the hand-crafted motion features) and stored on a grid of 14 x 14
cells for stages 1 to 3 (average pooling by 4 and 2 for stages 1 and 2) and
7 x 7 for stage 4. Stage 4 goes through the network's final layer norm, as in
the VST stream. Storing stages 1 and 2 at their native 56 x 56 and 28 x 28
would have needed about 20 times the disk and memory (several hundred GB over
all windows), so their maps are pooled; every stored cell still covers an
exact square of the crop, so the alignment holds.

The windows are those of the VST stream at every other one of its 32 steps:
16 windows per region (pre-event, event, post-event), 48 per clip.

## 3. The hand-crafted maps

All hand-crafted maps are computed on the same 224-pixel crop and the same 16
frames as the Swin input. Each map is first summarised per native cell of a
stage (4, 8, 16 or 32 pixels), so each stage sees the features at its own
scale, and then pooled to the stage's stored grid. Cell (i, j) of a
hand-crafted map and cell (i, j) of the Swin map therefore describe the same
square of the crop.

| Group | Channels | What it is |
|---|---|---|
| `hog` | 9 | Histogram of oriented gradients of the middle frame: unsigned gradient orientation in 9 bins, weighted by gradient magnitude, per native cell, Hellinger-normalised (L1, then square root). |
| `hof` | 9 | Histogram of optical flow over the window: Farneback flow between consecutive frames, each pair's median flow (camera motion and whole-body drift) removed, flow direction in 8 bins weighted by magnitude and summed over the 15 frame pairs, Hellinger-normalised per native cell; plus the cell's log mean flow magnitude. |
| `diff` | 1 | Log mean absolute frame difference over the frame pairs, per native cell. In our earlier motion experiments frame differences beat optical flow for arousal. |
| `filters` | 14 | Fixed, non-trainable kernels. On the middle frame: Sobel gradient magnitude and absolute Laplacian (3 x 3), and Gabor energy at 4 orientations and 2 wavelengths (7 x 7 kernel, wavelength 4; 11 x 11, wavelength 6). On the mean frame difference: Sobel magnitude and absolute Laplacian. On the stage-1 Swin feature map: Sobel magnitude and absolute Laplacian (3 x 3) of every channel, averaged over the channels, then resized to each stage's grid. |
| `sift` | 32 | Dense SIFT of the middle frame: a descriptor at every native cell centre (keypoint size two cells), with its 4 x 4 spatial cells summed into 2 x 2 (128 to 32 dimensions) and RootSIFT-normalised. |
| `hoghof_max` | 18 | `hog` and `hof` again, max- instead of average-pooled to the stored grid (for the pooling comparison). |

The filters change scale with the stage through an image pyramid: stage k
filters the crop after k - 1 halvings (224, 112, 56, 28 pixels), so the same
3 x 3 Sobel kernel covers twice the area at each stage, matching the growth of
the network's receptive field, and a native cell is always 4 pixels of its
pyramid level. The Sobel and Laplacian filters on the stage-1 Swin map are the
"filters on an earlier layer, resized and concatenated with a later layer"
part of the idea.

Average pooling of stage-native summaries is not the same as computing the
feature at the stored resolution: HOG and HOF are normalised per native cell
before pooling, so stage 1 keeps the shape of 4-pixel structure that a
16-pixel HOG would wash out, and dense SIFT uses a support that grows with the
stage.

## 4. Fusion

### Map mode (aligned concatenation)

For each stage k used, a window's Swin map F (C channels) and hand-crafted map
H (K channels, the selected groups) are on the same grid. They are
concatenated along the channels and processed together by a small trainable
adapter:

    a = GELU(W_F * LN(F) + W_H * BN(H))       1 x 1 convolutions, 32 channels
    a = GELU(W_2 * a)                          1 x 1 convolution
    v_k = [mean over cells of a, max over cells of a]          64 values

LN is a layer norm over the Swin channels at each cell; BN is a batch norm of
the hand-crafted channels, which have very different scales. A 1 x 1
convolution of a concatenation is the sum of a 1 x 1 convolution of each part,
which is how it is written. Because the non-linearity comes after the sum,
the adapter can respond to combinations of a cell's network features and the
same cell's hand-crafted features; that is where the spatial alignment
matters.

W_H starts at zero. At the start of training the model is exactly the
Swin-only model, and it moves away from it only as far as the hand-crafted
maps help the training loss. This makes the comparison with the Swin-only row
fair (a unit test checks it).

The vectors of all stages and the window's child-tracked flag are projected to
the model width (64), and a temporal encoder (two 1-D convolutions over the 16
windows of a region) turns them into the tokens that the model's context query
attends over, like any other stream.

### Vector mode (PCA)

In vector mode the hand-crafted map of stage k is flattened (K x G x G values)
and projected onto its first 16 (stages 1 and 2) or 32 (stages 3 and 4)
principal components. The PCA is fitted inside each cross-validation fold on
the training clips' windows only, before training, so no information from the
validation or test clips leaks into it. The projected vector, batch-normalised
and passed through a zero-initialised linear layer, is added to the stage's
pooled vector v_k.

### Why the backbone stays frozen

The idea as stated concatenates the hand-crafted maps with a layer's feature
map so that the network's later layers process them together. With a frozen,
pre-trained Swin, the later layers were never trained to read the extra
channels, so that would mean retraining the backbone (88 million parameters)
on 133 training clips, which would overfit, and running the backbone for every
window in every training step (about 6,400 windows per epoch for each of 25
models per row), which would take days per row. The adapters play the role of
the later layers instead: the hand-crafted and network features of each level
are processed together by trained layers, while the pre-trained backbone is
kept as it is. A second, smaller departure: the network maps are pooled over
time within a window.

## 5. Protocol

Everything is on the `new_clips` dataset (`dataset/new_clips`), labelled by
`final_valence` and `final_arousal` of `Final_videos_ratings_v1.xlsx`:

- valence has three classes: negative (< 0), neutral (exactly 0), positive (> 0);
- arousal has two: high (>= 0, so a 0 counts as high) and low (< 0).

The train folder (133 clips with features) is the cross-validation pool:
video-grouped 5-fold cross-validation, each fold model selected on the next
fold and scored on its own, 5 seeds. The test folder (31 clips with features)
is never used for training or model selection; it is scored by the average of
all 25 fold models (5 folds x 5 seeds). Six clips have no prepared features
and are left out (one is 10 s long, so the 5 s pre/post flanks leave no event
frames; in five the child is never detected in one of the regions); all six
have positive valence.

Two objectives are trained for every row:

- classes: three valence logits and an arousal logit, cross-entropy with each
  class weighted by its inverse training frequency (so a rare class counts as
  much as a common one, and the most probable class is the call);
- regression: the two scores on [-1, 1], squared error.

All rows share the settings of the earlier video tables (width 64, dropout
0.3, weight decay 0.05, learning rate 3e-4, up to 60 epochs with patience 10).

The grid (MULTILEVEL_ROWS in `new_clips_runs.py`):

| Row | What it tests |
|---|---|
| Swin stage maps only | the multi-level baseline: all four stages, no hand-crafted maps |
| + HOG-HOF / frame differences / fixed filters / dense SIFT | each hand-crafted group, at all four stages |
| + all hand-crafted maps | all groups together |
| + HOG-HOF at stage 1 / 2 / 3 / 4 only | which level benefits |
| + HOG-HOF, max-pooled | max instead of average pooling to the grid |
| + HOG-HOF as PCA vectors, + all as PCA vectors | the vector form of the idea |
| Annotation + VLM (+ stage maps, + all hand-crafted) | whether it adds to the best arousal context |
| Annotation + face (+ stage maps, + all hand-crafted) | whether it adds to the best valence context of the earlier tables |

The video-only rows have no context stream (constant offset); the context rows
use the event-text offset, as in the earlier tables.

## 6. Results

The full tables, with intervals and every row of the earlier tables retrained
on the same labels, are in `reports/new_clips_results.md` (and `.tex`). The
cross-validation pool has 9 negative, 13 neutral and 111 positive clips and
38 high-arousal clips; the test set has 1, 5 and 25, and 5 high-arousal clips.
Chance balanced accuracy is 33% for valence and 50% for arousal.

### Classes, 5-fold cross-validation (133 clips)

| Row | V bal. acc. | V macro-F1 | V AUC | A bal. acc. [95% CI] | A MCC | A AUC |
|---|---|---|---|---|---|---|
| VST stream (pooled last stage, earlier tables) | 32% | 0.30 | 0.45 | 65% [54, 76] | 0.43 | 0.67 |
| VST + HOG-HOF streams (earlier tables) | 32% | 0.30 | 0.48 | 59% [51, 68] | 0.33 | 0.67 |
| Swin stage maps only (multi-level) | 27% | 0.28 | 0.42 | 63% [52, 75] | 0.36 | 0.62 |
| + HOG-HOF maps | 35% | 0.34 | 0.40 | 60% [48, 71] | 0.24 | 0.61 |
| + frame-difference maps | 30% | 0.29 | 0.39 | 63% [52, 74] | 0.33 | 0.65 |
| + fixed-filter maps | 36% | 0.35 | 0.44 | 66% [56, 77] | 0.43 | 0.70 |
| + dense SIFT maps | 34% | 0.33 | 0.42 | 63% [52, 74] | 0.36 | 0.71 |
| + all hand-crafted maps | 31% | 0.29 | 0.37 | 58% [49, 69] | 0.24 | 0.61 |
| + HOG-HOF at stage 1 only | 33% | 0.32 | 0.42 | 64% [53, 76] | 0.36 | 0.71 |
| + HOG-HOF at stage 2 only | 33% | 0.32 | 0.43 | 65% [54, 76] | 0.37 | 0.68 |
| + HOG-HOF at stage 3 only | 34% | 0.33 | 0.40 | 63% [51, 74] | 0.32 | 0.61 |
| + HOG-HOF at stage 4 only | 33% | 0.32 | 0.45 | 62% [50, 74] | 0.28 | 0.64 |
| + HOG-HOF, max-pooled | 35% | 0.34 | 0.40 | 60% [48, 71] | 0.24 | 0.61 |
| + HOG-HOF as PCA vectors | 31% | 0.32 | 0.42 | 54% [48, 63] | 0.15 | 0.59 |
| + all hand-crafted as PCA vectors | 32% | 0.29 | 0.40 | 57% [49, 67] | 0.23 | 0.71 |
| Annotation + VLM (earlier tables) | 32% | 0.32 | 0.53 | 64% [53, 76] | 0.26 | 0.66 |
| Annotation + VLM + stage maps | 37% | 0.35 | 0.43 | 63% [50, 76] | 0.24 | 0.65 |
| Annotation + VLM + stage maps + all hand-crafted | 38% | 0.36 | 0.43 | 62% [51, 73] | 0.22 | 0.63 |
| Annotation + face (earlier tables) | 30% | 0.29 | 0.41 | 55% [43, 67] | 0.10 | 0.65 |
| Annotation + face + stage maps | 38% | 0.37 | 0.41 | 62% [50, 74] | 0.23 | 0.69 |
| Annotation + face + stage maps + all hand-crafted | 38% | 0.38 | 0.42 | 63% [52, 74] | 0.25 | 0.61 |

### Regression (Spearman rho against the scores)

| Row | CV valence | CV arousal | Test valence | Test arousal |
|---|---|---|---|---|
| VST stream | 0.01 | 0.15 | 0.20 | 0.12 |
| Swin stage maps only | -0.10 | 0.09 | 0.04 | 0.20 |
| + HOG-HOF maps | -0.19 | 0.08 | 0.00 | 0.10 |
| + fixed-filter maps | -0.18 | 0.09 | 0.37 | 0.13 |
| + dense SIFT maps | -0.12 | 0.07 | 0.43 | 0.14 |
| + all hand-crafted maps | -0.19 | 0.12 | 0.28 | 0.21 |
| + HOG-HOF at stage 4 only | -0.11 | 0.17 | 0.24 | 0.09 |
| Annotation + VLM | 0.17 | 0.08 | 0.20 | 0.35 |
| Annotation + VLM + stage maps | 0.11 | 0.24 | 0.29 | 0.30 |
| Annotation + face | 0.28 | 0.08 | 0.24 | 0.36 |
| Annotation + face + stage maps | 0.17 | 0.29 | 0.35 | 0.36 |
| Annotation + face + stage maps + all hand-crafted | 0.19 | 0.21 | 0.38 | 0.35 |

### What the results say

- **The hand-crafted maps did not give a reliable gain.** The best video-only
  arousal row was the stage maps with the fixed-filter maps (66% balanced
  accuracy, AUC 0.70, against 63% and 0.62 for the stage maps alone and 65%
  and 0.67 for the pooled VST stream), with HOG-HOF at stage 1 and dense SIFT
  close behind on AUC (0.71). All of these differences are a few points, far
  inside the intervals (about plus or minus 11 points). HOG-HOF at all stages
  and all groups together were slightly worse than the stage maps alone, and
  the PCA-vector form was the worst. Max pooling made no difference.
- **No level stood out.** HOG-HOF at stage 1 or 2 alone did as well as or
  better than HOG-HOF at all four stages, which suggests that adding the same
  features at every level mostly adds parameters.
- **The multi-level stage maps were not better than the pooled last stage.**
  Keeping spatial detail from four stages did not beat one averaged vector
  from the last stage on this data.
- **Added to the context rows, the stage maps helped arousal ranking.**
  Annotation + face went from rho 0.08 to 0.29 for arousal in
  cross-validation (balanced accuracy 55% to 62%), and annotation + VLM from
  0.08 to 0.24. On the test set there was no such gain (annotation + face
  0.36 with and without; annotation + VLM 0.35 without, 0.30 with). The
  hand-crafted maps added nothing on top.
- **Valence (three classes) stayed near chance for every row** in this
  experiment and in the earlier tables: the best cross-validated balanced
  accuracy was 41% (VLM only), and only three multi-level rows ever
  recognised a negative clip (1 of 9). The context rows with stage maps
  recognised more neutral clips (38% against 0 to 23%), which is why their
  valence balanced accuracy is higher (37-38%). On the test set, valence
  balanced accuracy jumps to about 65% whenever the single negative test clip
  is called negative, so test valence numbers should not be read as evidence.
- **The test set is small**: 31 clips, 5 high-arousal and 1 negative-valence.
  Its intervals are very wide, and rows that look best on it differ from the
  rows that are best in cross-validation (for arousal, annotation + face is
  77% on the test set and 55% in cross-validation; VLM only is 79% in
  cross-validation and 45% on the test set).

### Why the gain was small: the hand-crafted branch stayed small

The weights that read the hand-crafted maps start at zero. In the trained
checkpoints they grew to about 0.02-0.04 per input channel, against
0.1-0.3 for the weights that read the Swin channels (both inputs are
normalised to unit scale). Early stopping, on validation folds of 18 to 35
clips, usually picks an early epoch (often 1 to 15), so the branch has little
time to move from zero. In short, the models used the hand-crafted maps only
lightly, which matches their small effect.

### Limitations and possible next steps

- 133 training clips with 9 negative-valence clips are too few to learn three
  valence classes from any of the streams; more negative and neutral clips
  would matter more than any feature.
- The backbone is frozen; fine-tuning its last stage together with the
  hand-crafted maps (the closest version of the original idea) needs more
  data than we have.
- A larger learning rate or a separate warm-up for the hand-crafted branch,
  or selecting the epoch on a loss averaged over folds, would let that branch
  move further from zero; this was not tuned, to keep the comparison with the
  earlier tables fair (same settings for every row).

## 7. Reproducing

    # labels and manifests (data/new_<name>/{train,test}.csv)
    uv run python -m asd_contextpose.new_clips --data data/vitpose_face_det_variants data/vitpose_face_vlm_variants
    # multi-level features (dataset/MultiLevelFeatures), in 4 shards
    uv run python -m asd_contextpose.multilevel_features --device cuda --shard 0/4
    # manifests with the multilevel cache column
    uv run python -m asd_contextpose.multilevel_features --link data/new_vitpose_face_det_variants data/new_mlf_det
    uv run python -m asd_contextpose.multilevel_features --link data/new_vitpose_face_vlm_variants data/new_mlf_vlm
    # the experiment and the tables
    uv run python -m asd_contextpose.new_clips_runs --set multilevel --workers 4
    uv run python -m asd_contextpose.new_clips_tables --output reports/new_clips_results.tex --markdown reports/new_clips_results.md
