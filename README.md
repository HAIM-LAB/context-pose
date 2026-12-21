# Contextual Affect (ASD-ContextPose)

Code for *Event-Centric Multimodal Affective Representation Learning from
Self-Stimulatory Behaviors in Autism*. **Contextual Affect** classifies the
perceived valence (negative vs positive) and arousal (high vs low) of
event-centred clips of children with autism stimming (arm flapping, head
banging, spinning). It combines streams that describe the child (EmotionCLIP,
Video Swin Transformer, face) with streams that describe what is happening
around the child (human event annotations, VLM scene descriptions). The context
does not get concatenated with the behaviour: it is the attention query that
picks which moments of the child's behaviour to summarise.

The package is still called `asd_contextpose`. The paper does not use pose; the
earlier pose pipeline is summarised at the end.

## Setup and verification

The project requires Python 3.13. Install with uv:

```bash
uv sync --locked
uv run pytest
uv run ruff check .
```

On Windows and Linux, `pyproject.toml` pins torch to the PyTorch CUDA 13.2 wheel
index (`cu132`, which includes Blackwell `sm_120` kernels and needs an NVIDIA
driver supporting CUDA ≥ 13.2); macOS uses the PyPI build. To target a different
CUDA version, change the `pytorch-cu132` index URL and run `uv lock`. Check the
install with `uv run python -c "import torch; print(torch.cuda.is_available())"`.

The tests use synthetic tensors in temporary directories and need no downloads;
they check optimisation and plumbing, not predictive performance. Feature
extraction downloads frozen encoders: Swin3D-B (Kinetics-400) from torchvision,
EmotionCLIP (code cloned at commit `ca142dd` into `third_party/EmotionCLIP`,
weights at `~/.cache/asd_contextpose/emotionclip/emotionclip_latest.pt`), and
the face detector. All encoders are frozen; only the layers that combine the
streams are trained.

The paper's experiments ran on one workstation (RTX 5090 32 GB, Ryzen 9
7950X3D, 64 GB RAM, Windows 11, CUDA 13.2). Features were extracted once on the
GPU; most models were trained on the CPU, the multi-level and baseline models on
the GPU.

## Dataset

190 event-centred context clips from 107 public home videos, pooled from three
sources:

| Source | Videos | Clips | Arm flapping* | Head banging | Spinning |
| --- | --- | --- | --- | --- | --- |
| ASBD (SSBD, ESBD, Wei et al.) | 87 | 170 | 95 | 23 | 52 |
| AAD (videos not already in ASBD) | 16 | 16 | 6 | 4 | 6 |
| Targeted YouTube search | 4 | 4 | – | 4 | – |
| **Total** | **107** | **190** | **101** | **31** | **58** |

\*Includes 6 hand-action clips (4 videos), merged with arm flapping because they
are too few to model separately; clip names keep the original label. Five ASBD
videos (22 clips) were excluded after expert review.

**Context clips.** For an event from `t_s` to `t_e`, the clip covers the pre-event
interval `[t_s − 5 s, t_s)`, the event `[t_s, t_e]` and the post-event interval
`(t_e, t_e + 5 s]`, each cut short by the start or end of the video and by
neighbouring events.

**Contextual events.** One annotator experienced in ABA and autism labelled every
clip with four non-exclusive binary indicators: `social_interaction`,
`auditory_event`, `activity_object_change` and `visual_media_event` (all zero
means no identifiable event), each with a 1–5 confidence. They describe only what
an observer can see or hear around the child.

| Event | Clips (%) | Mean confidence |
| --- | --- | --- |
| Social interaction | 70 (36.8) | 4.90 |
| Auditory event | 139 (73.2) | 4.80 |
| Activity/object change | 38 (20.0) | 4.61 |
| Visual/media event | 57 (30.0) | 4.72 |
| No identifiable event | 25 (13.2) | 4.92 |

**Valence and arousal.** Each clip is rated as a whole on `[−1, +1]` in two
stages. Three annotators rate valence and arousal with a confidence
`c ∈ {1, …, 5}`, combined into a confidence-weighted mean with weights `c / 5`.
An autism expert (associate professor of psychology) rates every clip on the same
scale, and the final label is `½ · expert + ½ · consensus` (consensus alone for
the two clips without an expert valence rating). Expert–consensus agreement (CCC,
video bootstrap): 0.78 [0.63, 0.87] for valence, 0.71 [0.61, 0.80] for arousal.
The expert flagged 30 clips whose behaviour may not be stimming; they are kept,
and the notes are released with the labels.

**Class rule.** Every binary result, for our models and the zero-shot models,
uses one rule: valence is negative below 0 and positive otherwise; arousal is low
below 0 and high otherwise. Clips rated exactly 0 (20 for valence, 3 for arousal)
count as positive or high. Under this rule 174 of 190 clips are positive and 135
are low arousal; only 9 are negative and aroused, 8 of them head banging.

**Subject-level split.** Clips are grouped by source video, and the annotators
found no child in more than one video, so no child crosses splits. The held-out
test set is 38 clips from 27 videos (4 negative valence, 14 high arousal), chosen
from 20,000 random grouped splits to cover every behaviour and both sides of 0,
with four clips moved in by hand to cover the negative, aroused quadrant. It is
used once. The other 152 clips from 80 videos form ten fixed folds (F1–F10),
balanced for behaviour, valence and arousal. Only 9 training videos contain
negative valence, so F3 and F6 have no negative clip.

**Augmentation.** Each of the 152 training clips has four augmented copies, which
keep its labels and fold (760 training samples). Copies are used for training and
validation only; scored clips are always originals.

| Augmentation | Level | Parameters |
| --- | --- | --- |
| Rotation | Clip | ±(2°–3°) about the centre, reflected borders |
| Gradient illumination | Clip | linear brightness ramp of 15–25%, random direction |
| Gaussian noise | Frame | σ ∈ [0.01, 0.03] on [0, 1] intensities |
| Color jitter | Clip | brightness, contrast, saturation ×(1 ± [0.15, 0.20]); hue ±0.02 |

The source videos cannot be redistributed. Video links, clip timestamps and
annotations are in
[`dataset/ASBD_plus_AAD_annotated_splited_10Fold_noHAction_v04.xlsx`](dataset/ASBD_plus_AAD_annotated_splited_10Fold_noHAction_v04.xlsx)
(see also the paper's data availability statement).

### Data layout

`dataset/ASBD_Plus_AAD_10Fold` (git-ignored) holds `main_10Fold/F1..F10` (the
152 originals), `aug_10Fold/Fk` (copies, suffixed `_cj`, `_grad`, `_noise`,
`_rot`) and `test/` (38 clips). The 10-fold sheet with labels, folds, context
indicators and subject groups is the tracked
`dataset/ASBD_plus_AAD_annotated_splited_10Fold_noHAction_v04.xlsx`. The face
features are the per-frame EQFormer embeddings in `ASBD_Plus_AAD_EQFormer_ViT_Features`; the VLM embeddings of the
ASBD clips are in `dataset/VLM_embeddings` (a copy uses its original's
embedding).

## Model

Each clip is split into the regions `r ∈ {pre, event, post}`, and each region is
resampled to `T = 32` evenly spaced steps, so the event can cover a different
duration from either flank. Clips of 10 s or less have no event frames and are
omitted.

### Streams

| Stream | Per step / per clip | Source (frozen) | Role |
| --- | --- | --- | --- |
| EmotionCLIP | 512-d subject-masked frame embedding + tracked flag | EmotionCLIP ViT-B/32 | Attended tokens |
| VST | 1024-d embedding of a ~1 s window, cropped to the child, + flag | Swin3D-B, Kinetics-400 | Attended tokens |
| Face | 768-d face embedding + validity mask | EQFormer (ASD-FER) | Gated output correction |
| Annotation | 4 binary event indicators | Human annotator | Query and output prior |
| VLM | 384-d scene-description embedding | Qwen3-Omni + all-MiniLM-L6-v2 | Query |

The child is located from the face track. EmotionCLIP sees a square crop around a
head-and-torso subject box, which is also its mask; VST sees a square of 4.5
shoulder widths around the child. The VLM context is Qwen3-Omni's description of
the scene, the child's actions and the audible context in 6 s windows every 5 s,
each embedded with all-MiniLM-L6-v2, averaged and ℓ2-normalised.

### Architecture

- **Temporal subject encoder.** Each subject stream is layer-normalised and
  encoded by its own two-layer 1-D convolution (kernel 3, GELU, five-step
  receptive field) to width `W`, shared across the three regions. With
  EmotionCLIP + VST, the two token sequences are concatenated along time and a
  learned stream embedding marks the VST tokens. There is no positional
  embedding.
- **Context encoder.** The context `c` (4-d annotations or 384-d VLM) is projected
  to `W`. When both context streams are used, the VLM embedding is the query and
  the annotations act only through the output prior.
- **Context-queried attention.** For each region the query
  `q_r = W_c c + b_c + e_r` (projected context plus a learned region embedding)
  attends over that region's subject tokens with 4-head attention, shared across
  regions. The context chooses which moments count; the summary's content comes
  only from the child's behaviour.
- **Inter-region Transformer.** One post-norm Transformer layer (4 heads, FFN
  `2W`, ReLU) over the three region summaries, averaged into one clip vector.
  An optional context skip adds the projected context. A two-layer MLP
  (hidden `W/2`) gives the behaviour logits.
- **Gated face stream.** Face crops (0.9 shoulder widths, 224 px) are embedded by
  EQFormer. A step is kept only when the nose and both eyes are tracked, YuNet
  finds a face with confidence ≥ 0.8, and mean brightness and Laplacian variance
  exceed 40 and 10. Kept steps are projected to 32-d (LayerNorm, Linear, GELU),
  averaged per region, and an MLP (96 → `W/2` → 2 or 3) adds a correction to the
  valence logits or to all three. Its last layer is zero-initialised, the
  correction is zero for clips with no kept face, and the whole face stream is
  hidden for a training sample with probability 0.3.
- **Output.** Three logits, negative and positive valence and high arousal:
  `y = y_beh + Δ_face + b_prior`. The fixed prior holds the log training
  proportions of negative and positive valence and the log-odds of high arousal.
  Annotation models compute it separately for each combination of the four
  indicators; all other models use the whole training set. It is set before
  training and the network learns how far to move from it.
- **Loss and prediction.** Class-weighted cross-entropy per dimension
  (`w_c = N / (2 N_c)`), summed. At inference, class probabilities are averaged
  over the trained copies; the clip gets the more probable class. No threshold is
  tuned.

With `W = 64` and the annotation context, a one-stream model has 164.8k trainable
parameters with EmotionCLIP and 264.2k with VST; the five-stream model has 638.3k,
and the face branch adds 29.4k.

### Additional features (appendix)

Supplementary experiments add hand-crafted video features from the same subject
crop, none trained on the labels:

- **HOG-HOF** (274-d per 1 s window): HOG of the middle frame and HOF over the
  window on a 4 × 4 grid, camera motion removed by subtracting the median flow.
- **Motion descriptor** (53-d per 2 s window) and variants: SIFT/RANSAC camera
  compensation, frame-difference motion, H.264 codec vectors, motion history
  images, SIFT trajectories, a bag of SIFT words, and motion-guided VST (frames
  sampled by motion energy).
- **Multi-level fusion**: HOG, HOF, frame-difference, fixed-filter and dense SIFT
  maps added to each of the four frozen Swin stages by a small adapter whose
  hand-crafted projection is zero-initialised.

HOG-HOF and motion tokens are concatenated with the subject tokens; the
multi-level stream gives one token per window.

## Training and evaluation

All variants use AdamW (lr 3e-4, weight decay 0.05, batch 16), dropout 0.3 in the
Transformer layer and on the head input, at most 60 epochs and early stopping
after 10 epochs without validation improvement (lowest validation loss). Each of
ten runs tests one fold, validates on the fold before it and trains on the other
eight; copies go to training and validation, only originals are scored. Five
seeds are trained per run. A cross-validation clip is scored by the five models
of the run that held it out; a test clip by all 50 models.

Balanced accuracy (BA) is the primary metric, as both tasks are imbalanced. Tables
also report AUC, per-class recall and macro-F1 (valence), and F1 of the
high-arousal class and MCC (arousal). 95% intervals resample participants
(videos), not clips. Every table includes a majority-class reference.

```bash
uv run python -m asd_contextpose.tenfold_features --device cuda   # VST, EmotionCLIP, HOG-HOF, motion, multi-level
uv run python -m asd_contextpose.tenfold --streams --output data/tenfold_streams
uv run python -m asd_contextpose.tenfold_runs --workers 6         # context and face rows
uv run python -m asd_contextpose.tenfold_runs --set streams --device cpu
uv run python -m asd_contextpose.tenfold_runs --set streams --only ML --workers 1  # ~20 GB per process
uv run python -m asd_contextpose.tenfold_tables --json reports/tenfold_results.json
uv run python -m asd_contextpose.curves --all checkpoints/tenfold
```

`tenfold_runs` calls `crossval --fold-column fold --test-version original
--holdout test.csv` with 5 seeds per row. The streams map to `train` flags:

| Stream | Flags |
| --- | --- |
| Annotation (query) | `--model annotation_attention` |
| VLM (query) | `--model text_attention --text-dim 384` |
| Face | `--face-dim 768 --face-dropout 0.3 --face-targets both` |
| EmotionCLIP | `--subject eclip --eclip-dim 512` |
| VST | `--stream vst:1024` |
| HOG-HOF / motion / motion-guided VST | `--stream hoghof:274` / `motion:53` / `vst_motion:1024` |
| Multi-level | `--multilevel 1,2,3,4 --handcrafted hog,hof,diff,filters,sift` |
| Per-indicator prior | `--residual-by event_text` (otherwise a global prior) |

The recurrent baselines replace the model with `--model {text,annotation}_{gru,bilstm}`.
The zero-shot AffectGPT pipeline is in `README_AffectGPT.md`.

## Results

Balanced accuracy, 10-fold cross-validation (152 clips) and held-out test
(38 clips), 95% participant-bootstrap intervals. Full tables are in the paper.

| Streams | Arousal CV | Arousal test | Valence CV | Valence test |
| --- | --- | --- | --- | --- |
| Majority class | 50% | 50% | 50% | 50% |
| Annotation only | 70% [60, 79] | 44% [24, 68] | 52% [39, 72] | 66% [38, 94] |
| Annotation + VLM | 69% [56, 80] | 57% [35, 74] | 55% [43, 76] | **75%** [50, 100] |
| Annotation + VLM + face | **71%** [60, 80] | 48% [27, 71] | 53% [40, 73] | 74% [47, 100] |
| VLM only | 64% [54, 73] | 54% [39, 69] | 61% [45, 73] | 62% [50, 100] |
| Face only | 50% [38, 62] | 57% [37, 73] | **63%** [44, 77] | 60% [43, 94] |
| VST only | 56% [45, 66] | 69% [51, 83] | 57% [47, 73] | 49% [45, 50] |
| Face + VST | 51% [40, 63] | **72%** [54, 87] | 55% [46, 72] | 44% [37, 50] |
| EmotionCLIP + face + VST | 57% [47, 68] | **72%** [54, 87] | 59% [46, 78] | 60% [44, 96] |
| EmotionCLIP + annotation + VST | **71%** [59, 80] | 62% [45, 77] | **63%** [49, 85] | 58% [41, 94] |
| All five streams | 69% [57, 79] | 60% [43, 75] | 54% [45, 71] | 58% [41, 94] |
| AffectGPT (zero-shot) | – | 50% [50, 50] | – | 68% [33, 88] |
| Emotion-LLaMA (zero-shot) | – | 50% [50, 50] | – | 46% [27, 82] |

What the results do and do not show:

- **No model is best in both evaluations**, for either task, and no valence model
  has an interval entirely above 50%. With 4 negative test clips, one more correct
  negative clip is worth 12.5 points.
- **Arousal reverses between evaluations.** Annotation models lead in
  cross-validation because the indicator–arousal associations hold across folds
  (sound-only clips are 52% high arousal); on the test set sound-only clips are
  only 28% high, and the annotation-only model's expected test BA from its CV
  rates (44%) matches what it scores. VST models gain on the test set, but the
  gain rests on about three clips and is consistent with sampling variability.
- **The valence test gain of the annotation models** comes from the
  per-indicator prior on two negative test clips and from averaging all 50 models
  (median single-fold ensemble for Annotation + VLM: 63%). Without the prior they
  find no negative test clip.
- **More streams do not help.** The five-stream model is below the best smaller
  models. Hand-crafted features add at most 3–5 points in cross-validation (best
  74% arousal, 68% valence) and none is best in both evaluations.
- **Baselines.** Frozen CLIP or ResNet-50 frame features with a GRU/BiLSTM reach
  at most 62%/52% (CV) and 67%/62% (test) for arousal/valence. On the same input
  streams, Contextual Affect averages higher test BA than a GRU or BiLSTM, the
  BiLSTM is higher in cross-validation, and the intervals overlap.
- **Zero-shot MLLMs do not transfer.** AffectGPT and Emotion-LLaMA (emotion words
  mapped to valence and arousal with the NRC VAD Lexicon v2.1) label every test
  clip as aroused, while annotators rate most clips calm; their continuous
  predictions have CCC ≤ 0.18 and errors above a constant training-median
  prediction.
- **Faces.** Py-Feat smile units (AU12, AU06) track how positive a clip is
  (ρ = +0.42) but do not separate negative from positive clips (AUC 0.51);
  distress cues are weak and none survives Bonferroni correction.

## Interpretation and scope

The labels are observers' perceived affect over a short clip, not what the child
felt, and the hypotheses concern associations, not causation. Contextual events
and post-event observations characterise a completed window; this is not a
prospective predictor. Attention weights are not causal explanations.

The dataset is small (190 clips, 107 videos) and skewed toward pleasant, calm
ratings; negative and aroused cases come mostly from 31 head-banging clips and a
few children. The videos are uncontrolled home recordings with no clinical
information, cover three behaviours, and give only 5 s of context on each side.
Contextual events come from one annotator. No clinical claims follow from these
results.

## Manifests and leakage checks

`tenfold` writes one NPZ per video and the manifests `pool.csv` (originals and
copies of the ten folds, with `fold` and `version` columns) and `test.csv`. Each
NPZ holds `context` [4], `text_embedding` [384] (VLM), `{pre,event,post}_face`
[32, 769] (EQFormer features, then the 0/1 face flag), `target` [2] (valence,
arousal), and with `--streams` the `{region}_eclip` [32, 513] and
`{region}_<stream>` [32, D + 1] features. The `*_pose` arrays are zeros. NPZ files
load with `allow_pickle=False`, and all samples are validated before training.

Manifest columns `path,participant_id,recording_id,split` are required; paths are
relative to the CSV. Participants, recording IDs and sample paths must be
disjoint across train, validation and test, and all clips and copies of a video
stay in one split. `participant_id` is the source video; the annotators checked
that no child appears in two videos. Never relax the group checks or describe a
random-window split as participant independent.

## Earlier pose pipeline (not used in the paper)

Before the paper's model, the project conditioned ViTPose keypoints (11 joints,
`[x, y, confidence]` in shoulder widths) on frozen CLIP ViT-L/14 text embeddings
of event sentences, on the indicators (`annotation_attention`,
`annotation_film`), with an optional FER2013 ViT face stream, on an earlier
153-clip labelling with 5 participant-grouped folds and an annotator-vote
objective. Its tools remain: `gapfill` (recovers frames ViTPoseClean lost, into
`dataset/ViTPoseFilled`), `prepare` (pose NPZs and manifests, `--speed`,
`--face`), `face` (FER2013 features), `wholebody` (133-keypoint poses), and
`train --objective {regression,votes,final}`. Pose did not help, and the
EmotionCLIP and Video Swin streams replaced it.
