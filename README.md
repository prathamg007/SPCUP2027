# ChromaPulse

**Robust remote heart-rate estimation from compressed, low-light and occluded facial video.**

Submission of Team ChromaPulse (Team ID 28923, Indian Institute of Technology Kanpur) to
Round 1 of the IEEE Signal Processing Cup 2027, *FaceVitals: Contactless, Bias-Robust
Estimation of Heart Rate, SpO2 and Blood Pressure from RGB Facial Videos*.

ChromaPulse estimates heart rate (HR) from an ordinary RGB video of a face. It is designed for
the acquisition conditions that the competition defines as constraints: low light (C1),
multiple faces (C3), low resolution (C4), low bandwidth (C5), ageing skin (C6) and masks (C7).
The complete system runs on a CPU in real time, from a recorded file or from a camera, and
needs no network connection.

This repository contains the implementation of the submitted system, the six trained networks,
the submitted configuration, the Round 1 processing script, the tools used to train and to
evaluate the system, and the result tables of the report.

![Overview of ChromaPulse](docs/figures/architecture.png)

## Contents

1. [Results at a glance](#results-at-a-glance)
2. [Method](#method)
3. [Repository layout](#repository-layout)
4. [Installation](#installation)
5. [Round 1 processing script](#round-1-processing-script)
6. [Command-line tools](#command-line-tools)
7. [Results](#results)
8. [Ablation variants](#ablation-variants)
9. [Other models evaluated](#other-models-evaluated)
10. [Training](#training)
11. [Evaluation protocol](#evaluation-protocol)
12. [Limitations](#limitations)
13. [Data, models and third-party material](#data-models-and-third-party-material)
14. [References](#references)

## Results at a glance

All errors are mean absolute errors (MAE) in beats per minute (bpm), computed on 10-second
windows advanced in 1-second steps against the contact reference. ChromaPulse is trained on
MCD-rPPG only; UBFC-rPPG is never used for training (cross-dataset test).

| Quantity | UBFC-rPPG (42 subjects) | MCD-rPPG (90 held-out subjects) |
|---|---:|---:|
| Unmodified video, MAE | 1.50 | 1.43 |
| Unmodified video, windows within the ANSI/AAMI EC13 limit | 98.6 % | 96.9 % |
| Worst single constraint (C1, C4, C5, C6, C7), MAE | 2.82 | 2.90 |
| Mean over the ten video tests, MAE | 5.61 | 4.51 |
| Two faces, designated target (C3), MAE | 2.15 | 2.82 |
| Best published checkpoint, mean over the ten tests | 12.18 | 13.43 |
| Best signal-processing method, mean over the ten tests | 13.28 | 14.72 |

- One network has 6,217 parameters and needs 0.46 GFLOPs per 10-second chunk.
- End-to-end processing runs at a real-time factor of 0.93 to 0.96 on four CPU threads
  (Intel Xeon Platinum 8480+, no GPU, fixed-lag decoding with a lag of 5 s).
- On the Round 1 target video (UBFC-rPPG subject 1, as delivered in H.264) the submitted system
  reaches an MAE of 1.20 bpm, an RMSE of 1.41 bpm and a Pearson correlation of 0.83 over 43
  windows (MAE 1.19 bpm on the lossless source of the dataset).

## Method

ChromaPulse has five stages. The settings of the submitted system are in
[`configs/submission.yaml`](configs/submission.yaml); every other option keeps the default
defined in [`src/chromapulse/config.py`](src/chromapulse/config.py).

**1. Face front end** (`chromapulse.face`, `chromapulse.pipeline.frontend`). Faces are found
with the full-range BlazeFace detector and tracked with the 478-point MediaPipe face mesh;
small faces are landmarked on an enlarged crop. When several faces are present, a tracker with
Kalman box prediction, Hungarian assignment and an appearance signature keeps the identity of
a designated target; without a designation the largest central face is used. Eight skin
regions are defined on the mesh (glabella, medial forehead, left and right lateral forehead,
left and right malar region, left and right lower cheek). Pixels are weighted by a
per-subject skin chromaticity model, and an occlusion score per region detects a mask. Region
colour traces and a 72 x 72 face crop are resampled onto a uniform 10 Hz grid using the real
frame timestamps.

**2. Chrominance branch** (`chromapulse.chrominance`). The CHROM projection is applied to the
mean colour of each region. The region pulses are pooled with weights proportional to the
region SNR (as a power ratio), the unoccluded skin fraction, the fraction of valid samples and
a pixel-count factor min(1, N / 400) that lowers the weight of regions with fewer than 400
skin pixels; the weights are smoothed over time. When a mask is detected only the upper-face regions are pooled.

**3. Network branch** (`chromapulse.network`). A FactorizePhys network in which every
3 x 3 x 3 convolution is replaced by a depthwise-separable convolution (6,217 parameters)
receives raw 72 x 72 crops in chunks of 100 frames (10 s), advanced by 50 frames, and outputs
a blood-volume-pulse waveform. Six networks trained with different seeds are averaged after
per-chunk standardisation. The crops are blurred with a Gaussian of 1.5 pixels when the lower
face is visible.

**4. Spectral fusion** (`chromapulse.fusion`). For each 10-second window each branch yields a
normalised periodogram and an SNR computed over the fundamental and the first harmonic. The
spectra are combined with softmax weights of the SNR (temperature 1.5 dB, a bias of 8 dB in
favour of the network branch, and a gate at -3 dB).

**5. Heart-rate decoding** (`chromapulse.hr_tracker`). A Viterbi decoder finds the most
probable HR trajectory through the sequence of fused spectra on a 0.5 bpm grid from 42 to
180 bpm, with a Gaussian random-walk prior (2 bpm per square root of a second) and evidence
scaled by the window SNR (from 0.1 at -3 dB to 1 at 6 dB). Recorded video is decoded once over
the whole recording; a fixed-lag mode commits each estimate after a chosen number of further
windows.

| Component | Setting |
|---|---|
| Front end | BlazeFace full range; 478 landmarks; 8 skin regions; 10 Hz grid |
| Chrominance branch | CHROM per region; weights SNR x unoccluded fraction x pixel-count factor; mask rule |
| Network branch | separable FactorizePhys, 6,217 parameters; 72 x 72 raw crops; 100-frame chunks, hop 50; crop blur 1.5 px; 6 seeds |
| Fusion | SNR softmax, temperature 1.5 dB, network bias 8 dB, gate -3 dB |
| Decoder | Viterbi, 0.5 bpm grid, 2 bpm/sqrt(s), evidence floor 0.01, SNR scale over [-3, 6] dB |
| Output | one HR value per second from 10-second windows |
| Runtime | CPU only, ONNX Runtime (or PyTorch) |

## Repository layout

```
configs/
  submission.yaml               configuration of the submitted system
  train_network.yaml            training recipe of one network
  metadata_ubfc_subject1.yaml   acquisition metadata of the Round 1 target video
weights/
  chromapulse_seed{0..5}.onnx   the six networks of the submitted ensemble (inference)
  chromapulse_seed{0..5}.pt     the same networks as PyTorch checkpoints (fine-tuning)
  SHA256SUMS
models/                         MediaPipe face landmarker and face detector files
scripts/
  process_round1.py             Round 1 processing script
  process_round1.m              MATLAB entry point that calls the Python script
  export_onnx.py                export of trained checkpoints to ONNX
src/chromapulse/
  config.py                     typed configuration with strict validation
  types.py                      containers for signals, colour traces and HR estimates
  resample.py                   resampling of frames and signals onto a uniform grid
  io/                           video and camera readers with real timestamps, video writer
  face/                         landmarks, target tracking, skin regions, skin and occlusion scoring
  signals/                      filters, spectra, chrominance projections, signal quality
  chrominance.py                chrominance branch
  network/                      network branch: model, losses, training data, training, inference
  fusion.py                     quality-weighted spectral fusion
  hr_tracker.py                 Viterbi decoder and Kalman tracker
  confidence_gate.py            optional withholding of low-confidence estimates
  reference.py                  reference heart rate per analysis window
  pipeline/                     offline and streaming pipelines, Round 1 deliverables, command line
  degrade/                      simulation of the competition constraints
  eval/                         metrics, frozen test sets, evaluation runner, model comparison
  data/                         loaders for UBFC-rPPG and MCD-rPPG
tests/                          unit tests
results/tables/                 result tables of the report (CSV)
LICENSE                         MIT License
docs/
  EVALUATION.md                 datasets, test recipes, metrics and the configuration rule
  RESULTS.md                    complete result tables
  ROUND1_PACKAGE.md             contents of the Round 1 files
  figures/
```

## Installation

Python 3.10 or later and `ffmpeg` / `ffprobe` on the system path are required.

```
git clone <repository URL> chromapulse
cd chromapulse
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e .                     # inference: NumPy, SciPy, OpenCV, MediaPipe, ONNX Runtime
pip install -e ".[all]"              # adds PyTorch, ONNX, PyAV, pandas, matplotlib and pytest
```

The results of the report were produced with Python 3.12, NumPy 2.2, SciPy 1.18, OpenCV 5.1,
MediaPipe 1.2, ONNX Runtime 1.32 and PyTorch 2.5.1. The two MediaPipe model files are included
in `models/`, so no download is needed at run time.

## Round 1 processing script

```
python scripts/process_round1.py <video> --reference <ground_truth> \
    --metadata configs/metadata_ubfc_subject1.yaml --out Round1_Baseline
```

The script runs the complete pipeline with the submitted configuration and the six networks in
`weights/`. The same result is obtained with every option written out:

```
python scripts/process_round1.py <video> \
    --reference <ground_truth> \
    --config configs/submission.yaml \
    --weights weights/chromapulse_seed0.onnx,weights/chromapulse_seed1.onnx,weights/chromapulse_seed2.onnx,weights/chromapulse_seed3.onnx,weights/chromapulse_seed4.onnx,weights/chromapulse_seed5.onnx \
    --out Round1_Baseline
```

`<ground_truth>` is a CSV file (a `time_s` column with `bvp` and/or `hr`), a UBFC-rPPG
`ground_truth.txt` or a UBFC-rPPG `gtdump.xmp`. The output folder receives:

| File | Content |
|---|---|
| `Round1_Baseline_None.mat` | `facial_video`, `roi_data`, `reference_signal`, `processed_signal`, `metrics`, `params` |
| `target_video.mp4` | the input video (re-encoded to H.264 at constant rate factor 10 if it is not an MP4 file) |
| `reference_signal.csv` | the synchronised reference signal |
| `processed_output.csv` | one row per window: HR, confidence, HR of each branch, fusion weight, SNR, reference HR |
| `summary.json` | MAE, RMSE, MAPE, Pearson r with interval, Bland-Altman bias and limits, coverage, timing |

The structures of the `.mat` file are described field by field in
[`docs/ROUND1_PACKAGE.md`](docs/ROUND1_PACKAGE.md). The Round 1 target video is UBFC-rPPG
DATASET_2, subject 1. The public datasets do not record illuminance, subject age or skin type
per subject: `params` gives the acquisition facts documented for the dataset, stores unknown
quantities as NaN, and reports a Fitzpatrick type estimated from skin colour, marked as an
estimate.

## Command-line tools

Installing the package provides the following commands. Every command accepts
`--config <file>` and `--set section.key=value ...` overrides.

**Heart rate from a file or a camera**

```
chromapulse-run video.mp4 --config configs/submission.yaml --weights <networks> --out results/
chromapulse-run --camera 0 --config configs/submission.yaml --weights <networks>
```

`--weights` takes one file or a comma-separated list. Without it only the chrominance branch
runs. To designate a target among several faces, add
`--set face.tracker=multi face.target_box=[x0,y0,x1,y1]` with the face box of the target in
the first frame. A recorded file is decoded with a fixed lag of `k` windows by
`--set tracker.viterbi_lag_windows=k` (each output is then available 10 + k seconds after the
moment it describes). The camera mode uses the causal window-by-window Kalman tracker and
emits one estimate per second.

**Simulation of the constraints**

```
chromapulse-degrade in.mp4 out.mp4 --lux 0.1667 --lux-model rules_poisson --fps 10 --crf 0   # C1
chromapulse-degrade in.mp4 out.mp4 --res 320x240 --res-method bicubic --crf 0               # C4
chromapulse-degrade in.mp4 out.mp4 --fps 10 --kbps 500                                      # C5
chromapulse-degrade in.mp4 out.mp4 --mask surgical --fps 10 --crf 0                         # C7
```

**Evaluation on a frozen test set**

```
chromapulse-eval build --dataset ubfc --data-root <UBFC-rPPG/DATASET_2> --split all \
    --out testsets/ubfc/c5_full --conditions c5_full
chromapulse-eval run --root testsets/ubfc/c5_full --out runs/ubfc/c5_full \
    --methods chrom network fused --config configs/submission.yaml \
    --set network.weights=<networks>
chromapulse-eval compare --group A=runs/a --group B=runs/b
```

`build` writes the degraded videos with a SHA-256 manifest; `run` scores every method on the
same windows and reports MAE, RMSE, MAPE, Pearson r, Bland-Altman statistics and coverage;
`compare` tests the difference between runs with a bootstrap over subjects.

**Training and export**

```
chromapulse-chunks --dataset mcd --data-root <MCD-rPPG> --out cache/chunks/mcd
chromapulse-train --config configs/train_network.yaml --set chunks=cache/chunks/mcd out=runs/seed0 seed=0
python scripts/export_onnx.py runs/seed0/last.pt --out weights
```

## Results

The complete tables are in [`docs/RESULTS.md`](docs/RESULTS.md) and, as CSV files, in
[`results/tables/`](results/tables). The figure below gives the window-level MAE of
ChromaPulse, of four published architectures retrained on the training data of this study, of
nine published checkpoints and of seven signal-processing methods on every test.

![Window-level MAE per test](docs/figures/results_heatmap.png)

**ChromaPulse per test** (window MAE in bpm; RMSE, Pearson r, Bland-Altman bias and the share
of windows within the ANSI/AAMI EC13 limit `|error| <= max(5 bpm, 10 %)`):

| Test | Constraint | UBFC MAE | RMSE | r | Bias | EC13 % | MCD MAE | RMSE | r | Bias | EC13 % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unmodified video | - | 1.50 | 2.55 | 0.99 | -0.29 | 98.62 | 1.43 | 3.61 | 0.97 | -0.07 | 96.89 |
| Low light (gain 50/300, Poisson noise), 10 fps | C1 | 2.82 | 5.53 | 0.95 | -1.28 | 93.84 | 2.90 | 6.53 | 0.89 | 0.50 | 90.74 |
| 320 x 240, bicubic | C4 | 1.50 | 2.52 | 0.99 | -0.29 | 98.79 | 1.39 | 3.54 | 0.97 | -0.04 | 96.78 |
| 10 fps, H.264 at 500 kbit/s | C5 | 2.64 | 5.43 | 0.95 | -1.42 | 94.51 | 2.44 | 6.35 | 0.90 | -0.86 | 93.46 |
| Synthetic ageing, 10 fps | C6 | 1.53 | 2.57 | 0.99 | -0.32 | 98.66 | 1.65 | 4.25 | 0.96 | -0.34 | 95.81 |
| Surgical mask, 10 fps | C7 | 1.80 | 3.22 | 0.98 | -0.63 | 97.65 | 1.92 | 4.68 | 0.95 | -0.30 | 94.70 |
| Low light + 10 fps + 500 kbit/s | C1, C5 | 15.37 | 21.24 | 0.14 | -8.52 | 49.20 | 12.69 | 16.68 | 0.24 | 4.21 | 43.58 |
| Mask + 10 fps + 500 kbit/s | C5, C7 | 6.50 | 12.97 | 0.75 | -4.98 | 81.56 | 3.26 | 7.04 | 0.87 | -0.37 | 88.97 |
| All constraints together | C1, C4-C7 | 17.17 | 21.54 | 0.40 | -11.60 | 37.09 | 13.81 | 17.49 | 0.08 | 3.58 | 38.81 |
| Six unseen codec settings | C5 | 5.22 | 10.60 | 0.81 | -2.66 | 85.34 | 3.59 | 7.93 | 0.84 | -0.40 | 87.58 |
| Pooled over the ten tests | | 5.57 | 11.30 | 0.80 | -3.18 | 83.65 | 4.51 | 9.19 | 0.78 | 0.59 | 82.73 |

**Comparison** (mean window MAE over the ten tests; the difference to ChromaPulse is tested
with a paired bootstrap over subjects, 2,000 resamples, 95 % interval):

| System | UBFC | MCD | Difference to ChromaPulse, UBFC | MCD |
|---|---:|---:|---|---|
| **ChromaPulse** (six networks) | **5.61** | **4.51** | | |
| ChromaPulse with three networks | 6.17 | 4.48 | 0.57 [0.15, 1.04] | -0.03 [-0.17, 0.14] (tie) |
| Initial release of the same pipeline (reference) | 5.62 | 4.62 | 0.03 [-0.17, 0.23] (tie) | 0.11 [-0.04, 0.27] (tie) |
| RhythmFormer, retrained, in the ChromaPulse pipeline | 5.97 | 4.43 | 0.34 [-0.48, 1.14] (tie) | -0.08 [-0.35, 0.17] (tie) |
| RhythmFormer, retrained, alone | 6.55 | 4.86 | 0.85 [0.19, 1.51] | 0.34 [0.09, 0.60] |
| EfficientPhys, retrained, alone | 7.75 | 8.00 | 2.04 [1.50, 2.58] | 3.48 [3.10, 3.88] |
| PhysFormer, retrained, alone | 9.50 | 5.56 | 3.78 [3.09, 4.46] | 1.04 [0.71, 1.41] |
| PhysNet, retrained, alone | 12.14 | 5.87 | 6.35 [4.87, 8.06] | 1.36 [0.92, 1.82] |
| FactorizePhys, published checkpoint | 12.18 | 13.43 | 6.59 [5.91, 7.33] | 8.92 [8.33, 9.52] |
| CHROM on the eight regions (chrominance branch alone) | 13.28 | 15.74 | 7.62 [6.86, 8.34] | 11.24 [10.63, 11.88] |

The retrained RhythmFormer ensemble placed in the ChromaPulse pipeline is statistically tied
with ChromaPulse on both datasets, at about twenty times the computation of the six
ChromaPulse networks (11.1 against 0.55 GFLOPs per second of video).

![Accuracy against computational cost](docs/figures/accuracy_vs_cost.png)

**Two faces (C3).** With the target designated by its face box in the first frame and both
faces side by side at 320 x 240, the MAE against the target's reference is 2.15 bpm
(UBFC-rPPG, 42 composites) and 2.82 bpm (MCD-rPPG, 179 composites); 1.6 % and 3.3 % of the
windows are closer to the bystander's HR. Without a designation the largest central face is
followed and the error rises to 12.68 and 12.38 bpm. A target shown as a 160 x 120 inset next
to a full-frame bystander (face about 50 pixels wide) is not detected, and no estimate is
returned.

**Online decoding.** Mean window MAE over the ten tests with the fixed-lag decoder:

| Decoder | Output delay | UBFC | MCD |
|---|---|---:|---:|
| Whole recording | end of video | 5.60 | 4.47 |
| Fixed lag 20 s | 30 s | 5.59 | 4.51 |
| Fixed lag 10 s | 20 s | 5.69 | 4.62 |
| Fixed lag 5 s | 15 s | 5.81 | 4.79 |
| Fixed lag 0 s (causal) | 10 s | 6.02 | 5.05 |

**Processing time.** Wall time divided by video duration on four CPU threads without a GPU,
fixed lag 5 s, on three UBFC-rPPG videos of 52 to 61 s: 0.94, 0.93 and 0.96 for the six-network
system, against 0.91, 0.90 and 0.93 with three networks. The face front end, not the networks,
dominates the processing time.

## Ablation variants

Each variant changes one component of the submitted system. The mean window MAE over the ten
tests is given for both datasets; the per-test values are in
[`results/tables/ablation.csv`](results/tables/ablation.csv). The last column gives the
option that reproduces the variant with `chromapulse-eval run` or `chromapulse-run`.

| Variant | UBFC | MCD | How to run |
|---|---:|---:|---|
| Full system | 5.61 | 4.51 | `--methods fused` |
| Network branch only | 6.34 | 5.50 | `--methods network` |
| Chrominance branch only | 13.28 | 15.74 | `--methods chrom` |
| Kalman tracker instead of the Viterbi decoder | 5.95 | 5.24 | `--set tracker.mode=kalman` |
| Crop blur off | 5.20 | 4.70 | `--set network.crop_blur_sigma=0` |
| Crop blur off, network branch only | 6.06 | 5.67 | `--methods network --set network.crop_blur_sigma=0` |
| Mask rule off | 5.70 | 4.50 | `--set 'chrominance.mask_mode="off"'` |
| SNR scaling of the decoder evidence off | 5.64 | 4.58 | `--set tracker.viterbi_snr_lo_db=0 tracker.viterbi_snr_hi_db=0` |
| Three networks instead of six | 6.17 | 4.48 | `--weights` with seeds 0 to 2 only |
| Fixed-lag decoding, lag 5 s | 5.81 | 4.79 | `--set tracker.viterbi_lag_windows=5` |

The fixed-lag row is obtained by decoding the stored fused spectra of the full system with the
fixed-lag decoder; the other rows are complete evaluation runs.

Fusing the two branches lowers the error of the networks by 0.73 and 0.99 bpm. Replacing the
Viterbi decoder by the window-by-window Kalman tracker costs 0.34 and 0.73 bpm. The mask rule
matters for masked UBFC-rPPG video (C7: 1.80 against 2.15 bpm). The crop blur helps on
MCD-rPPG and costs accuracy on UBFC-rPPG; it belongs to the configuration that was fixed
before the study and was not changed after the test results were seen.

The number of networks was the only free choice of the system. It was fixed by a rule written
before any network of the study had been trained and decided on the 90 validation subjects
only (six networks: 5.696 bpm, three networks: 5.769 bpm); see
[`docs/EVALUATION.md`](docs/EVALUATION.md).

## Other models evaluated

The report compares ChromaPulse with three groups of models. All were scored on the same
windows and tests; the trained ones were retrained from random initialisation on the same
subject split and the same damaged training videos. Mean window MAE over the ten tests:

| Group | Model | UBFC | MCD |
|---|---|---:|---:|
| Other models of the team | RegionTCN on 32 skin patches, Viterbi decoded | 8.15 | 6.29 |
| | Multi-region 3D-CDC network | 10.45 | 6.20 |
| | Hybrid region pipeline (own front end, CHROM) | 13.46 | 17.33 |
| | BeatFormer adaptation, window peak | 16.95 | 12.05 |
| | ICA pipeline | 18.63 | 16.04 |
| | HR-regression CNN | 21.45 | 12.50 |
| Published architectures, retrained | RhythmFormer | 6.55 | 4.86 |
| | EfficientPhys | 7.75 | 8.00 |
| | PhysFormer | 9.50 | 5.56 |
| | PhysNet | 12.14 | 5.87 |
| Published checkpoints, as released | FactorizePhys | 12.18 | 13.43 |
| | RhythmFormer | 17.13 | 31.87 |
| | TS-CAN | 17.60 | 21.57 |
| | DeepPhys | 17.81 | 20.83 |
| | PhysMamba | 19.31 | 25.87 |
| | EfficientPhys | 19.49 | 15.41 |
| | PhysFormer | 19.52 | 30.32 |
| | iBVPNet | 20.76 | 14.83 |
| | PhysNet | 22.14 | 21.73 |
| Signal-processing methods | CHROM | 15.10 | 14.72 |
| | POS | 15.56 | 16.39 |
| | ICA | 22.20 | 16.89 |
| | LGI | 23.66 | 21.98 |
| | OMIT | 23.65 | 21.98 |
| | PBV | 24.20 | 21.78 |
| | GREEN | 27.66 | 20.24 |

The published checkpoints are accurate on unmodified UBFC-rPPG video (1.80 to 3.71 bpm) and
when the video is only down-scaled, and fail once the pulse itself is corrupted by coding or
by low-light sensor noise. Retraining the published architectures on the damaged training
videos of this study reduces their error on UBFC-rPPG by 45 to 62 %, which shows that the
training recipe carries over to other architectures.

The comparison models are not part of this repository: the other models of the team are
separate developments, and the published architectures and checkpoints are those of the
rPPG-Toolbox. Their results are provided in `results/tables/`.

## Training

- **Data.** MCD-rPPG, frontal camera, split once by subject (seed 0) into 420 training, 90
  validation and 90 test subjects. Each training recording is used as recorded and in about
  two copies damaged with real codecs, which rotate through eight recipes: 10 fps; 10 fps at
  700 to 1,500 kbit/s; 10 fps and 320 x 240 at 500 kbit/s; the previous with a mask in half of
  the copies and a face width of 24 to 80 pixels; 10 fps and 320 x 240 at 100 to 500 kbit/s
  with a mask and a small face; low light (factor 1/8 to 1/3) at 10 fps and 300 to
  1,000 kbit/s; a 30 fps re-encode at constant rate factor 18, half at 320 x 240; and a masked
  30 fps re-encode. This gives 49,399 training and 9,444 validation chunks of 10 s.
- **Loss.** Negative Pearson correlation, plus 0.5 times a spectral cross-entropy between the
  predicted in-band spectrum and a Gaussian target centred on the reference HR, plus 0.1 times
  the fraction of power outside the HR band (0.7 to 3.0 Hz).
- **Curriculum and sampling.** The highest severity level admitted rises from 1 to 4 at epochs
  0, 5, 10 and 12. Every admitted level receives an equal share of the epoch and the hardest
  level a tenth of a share. Chunks are balanced over 10 bpm bins of the reference HR, and
  chunks whose reference PPG has an SNR below 2 dB are dropped (90.6 % are kept).
- **Optimisation.** AdamW, one-cycle learning rate with a maximum of 0.001, batch size 8, 15
  epochs, random initialisation; the last epoch is kept. Six seeds (0 to 5) form the ensemble.

Validation MAE of the six networks (bpm): 3.195, 3.606, 3.265, 3.195, 3.081, 3.222.

## Evaluation protocol

[`docs/EVALUATION.md`](docs/EVALUATION.md) documents the datasets and the subject split, the
recipe of every test (including the exact encoder settings of the six unseen codecs and the
layout of the two-face composites), the metrics, the paired bootstrap, and the rule that fixed
the configuration.

## Limitations

- Both public datasets are 640 x 480; the controlled baseline of the competition specifies
  1280 x 720 at 30 fps. No new recordings were made.
- Low light, low resolution, ageing and masks are simulated. Only six MCD-rPPG test subjects
  are older than 60 years.
- Skin tone (C2) was not evaluated: the available data contain too few subjects with darker
  skin for a per-type error.
- Low light combined with coding remains unsolved for every method tested (12.7 to 17.2 bpm for
  ChromaPulse): the estimate regresses towards the middle of the HR range when the pulse is
  too weak.
- A small designated target next to a large bystander is not detected.
- The fusion settings were tuned for the compact network; other networks placed in the
  pipeline may be disadvantaged.
- Real-time operation was measured on a server CPU, not on embedded hardware.

## Data, models and third-party material

- **Licence.** The source code, the configuration files and the trained networks in `weights/`
  are released under the MIT License ([`LICENSE`](LICENSE)). The files in `models/` are
  third-party material under their own licence, as stated below.
- **Datasets are not included.** UBFC-rPPG and MCD-rPPG must be obtained from their providers
  under their own terms. Following the terms of UBFC-rPPG, subjects 21 and 27 are not shown in
  any figure. MCD-rPPG is distributed under the CC BY 4.0 licence; the networks in `weights/`
  were trained on it.
- **MediaPipe models.** `models/face_landmarker.task` and `models/blaze_face_full_range.tflite`
  are distributed by Google under the Apache License 2.0 and are included unchanged.
- **Comparison methods.** The published architectures, their released checkpoints and the
  signal-processing baselines were run with the rPPG-Toolbox; none of its code or weights is
  included here.
- **AI tools.** Generative AI tools were used as disclosed in the report.

## References

1. *2027 IEEE Signal Processing Cup: FaceVitals: Contactless, Bias-Robust Estimation of Heart
   Rate, SpO2, Blood Pressure from RGB Facial Videos.* Official competition document, IEEE
   Signal Processing Society, 2026.
2. *Robust pulse rate from chrominance-based rPPG.* IEEE Transactions on Biomedical
   Engineering, 2013. (CHROM and the SNR measure.)
3. *Algorithmic principles of remote PPG.* IEEE Transactions on Biomedical Engineering, 2017.
   (POS.)
4. *FactorizePhys: Matrix factorization for multidimensional attention in remote physiological
   sensing.* NeurIPS, 2024.
5. *rPPG-Toolbox: Deep remote PPG toolbox.* NeurIPS Datasets and Benchmarks Track, 2023.
6. *Unsupervised skin tissue segmentation for remote photoplethysmography.* Pattern
   Recognition Letters, 2019. (UBFC-rPPG.)
7. *Gaze into the heart: A multi-view video dataset for rPPG and health biomarkers estimation.*
   ACM Multimedia, 2025. (MCD-rPPG.)
8. *BlazeFace: Sub-millisecond neural face detection on mobile GPUs.* 2019.
9. *Real-time facial surface geometry from monocular video on mobile GPUs.* 2019. (Face mesh.)
10. *MobileNets: Efficient convolutional neural networks for mobile vision applications.*
    2017. (Depthwise-separable convolutions.)
11. *The Viterbi algorithm.* Proceedings of the IEEE, 1973.
12. *Cardiac monitors, heart rate meters, and alarms.* ANSI/AAMI EC13:2002.
13. *Measurement in medicine: The analysis of method comparison studies.* Journal of the Royal
    Statistical Society, Series D, 1983. (Bland-Altman analysis.)
