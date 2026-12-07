# Evaluation protocol

This document specifies how the results of the report were obtained: the data and their
partition, the recipe of every test, the metrics, the statistical test, and the rule that fixed
the configuration of the submitted system.

## Datasets and partition

| | MCD-rPPG | UBFC-rPPG (DATASET_2) |
|---|---|---|
| Subjects | 600 (median age 20; 26 aged 60 or more) | 42 |
| Video | frontal webcam, 640 x 480, MPEG-4, about 3 min; at rest and after exercise | Logitech C920, 640 x 480, about 30 fps, uncompressed; 1 to 2 min |
| Reference | contact PPG at 100 Hz | finger pulse oximeter (PPG and HR) |
| Use | training, validation and test | test only |

MCD-rPPG is split once by subject with seed 0 into 420 training, 90 validation and 90 test
subjects. The validation subjects are used only to monitor training and to choose the
configuration; the test subjects are used for neither. A check before training confirmed that
no test subject appears in any training or validation list and that all 510 training and
validation subjects are covered.

Test sets:

| Set | Recordings | Length |
|---|---|---|
| UBFC-rPPG | 42 (all subjects) | full recording |
| MCD-rPPG test | 180 (90 subjects, both recordings) | first 60 s |
| MCD-rPPG validation | 90 (one recording per subject, alternating rest and after exercise) | first 30 s |

The reference time stamps of UBFC-rPPG are irregular; the reference PPG is resampled onto a
uniform grid at its mean sampling rate before the reference HR is computed. All 42 UBFC-rPPG
subjects are used in every table. Following the terms of the dataset, subjects 21 and 27 are
not shown in any figure.

## Test battery

Every test video is degraded in ten ways with the same recipes, seeds and software for both
test datasets. Tests 2 to 9 are produced with `chromapulse.degrade` (`DegradeSpec`); "lossless"
means H.264 at constant rate factor 0.

| # | Test | Constraint | Recipe |
|---|---|---|---|
| 1 | Base | - | original video |
| 2 | C1 | C1 | low-light simulation suggested in the competition document: gain 50/300 followed by Poisson noise (`lux_factor=50/300, lux_model="rules_poisson"`); 10 fps; lossless |
| 3 | C4 | C4 | bicubic down-scaling to 320 x 240 (`max_res=(320, 240), res_method="bicubic"`); original frame rate; lossless |
| 4 | C5 | C5 | 10 fps, H.264 with the bitrate capped at 500 kbit/s (`fps=10, kbps=500`) |
| 5 | C6 | C6 | synthetic ageing: landmark-anchored wrinkle lines, filtered-noise skin texture, desaturation and spots (`aging=1.0`); 10 fps; lossless |
| 6 | C7 | C7 | surgical mask drawn over the lower face from the landmarks (`mask="surgical"`); 10 fps; lossless |
| 7 | C1+C5 | C1, C5 | the darkening of test 2 with 10 fps and 500 kbit/s |
| 8 | C5+C7 | C5, C7 | surgical mask with 10 fps and 500 kbit/s |
| 9 | All | C1, C4 to C7 | low light, 320 x 240 (bicubic), 10 fps, 500 kbit/s, synthetic ageing and surgical mask together |
| 10 | Codec | C5 | one of six codec settings that never occur in training, per recording |
| 11 | C3 | C3 | two faces in one frame, target designated by its face box in the first frame |

The single-constraint tests 1 to 6 are the named conditions `clean`, `c1_rules`, `c4_spec`,
`c5_full`, `c6_synth` and `c7_ll` of `chromapulse.eval.testset` and are built with
`chromapulse-eval build --conditions <name>`.

**Test 10, unseen codecs.** The recordings are sorted by identifier, permuted with a fixed
seed (NumPy `default_rng(0)`), and the recording at position `i` receives setting `i mod 6`, so
that the settings are balanced across recordings. Each clean video is re-encoded with `ffmpeg`:

| Setting | Encoder options |
|---|---|
| AV1, 300 kbit/s | `-c:v libsvtav1 -b:v 300k -preset 8 -pix_fmt yuv420p` |
| H.264, 250 kbit/s, 10 fps, long group of pictures | `-vf fps=10 -c:v libx264 -b:v 250k -maxrate 250k -bufsize 500k -g 300 -bf 3 -preset veryfast -pix_fmt yuv420p` |
| HEVC, constant rate factor 32 | `-c:v libx265 -crf 32 -preset medium -pix_fmt yuv420p` |
| HEVC, 320 x 240, 10 fps | `-vf fps=10,scale=320:240:flags=bicubic -c:v libx265 -b:v 150k -preset medium -pix_fmt yuv420p` |
| MPEG-4 Part 2, 800 kbit/s | `-c:v mpeg4 -b:v 800k -pix_fmt yuv420p` |
| VP9, 500 kbit/s, 10 fps | `-vf fps=10 -c:v libvpx-vp9 -b:v 500k -deadline good -cpu-used 4 -pix_fmt yuv420p` |

**H.265 version of test 4.** The frames of the lossless 10 fps version of each video are
encoded with `-c:v libx265 -b:v 500k -maxrate 500k -bufsize 500k -g 30 -preset veryfast
-pix_fmt yuv420p`. This test belongs to the configuration rule below and is reported outside
the mean of the ten tests.

**Test 11, two faces.** The recordings are sorted by their median reference HR, and recording
`i` is paired with recording `(i + n/2) mod n` of another subject, so that the two heart rates
differ clearly. Each clean video is the target once.

- *Side by side:* both videos are scaled to 320 x 240 and placed next to each other on a
  640 x 480 canvas (target on the left), encoded with H.264 at constant rate factor 12.
- *Small target:* the bystander fills the 640 x 480 frame and the target is a 160 x 120 inset in
  the upper right corner (face about 50 pixels wide).

The target is designated by the largest face found by a Haar cascade inside the target's part
of the first frame (`face.tracker=multi`, `face.target_box`). Composites in which no face is
found there are dropped: 42 UBFC-rPPG composites, and 179 (side by side) and 178 (small
target) MCD-rPPG composites remain.

The mean over tests 1 to 10 is the single summary of the report; it is an unweighted mean over
tests.

## Metrics

HR is evaluated on 10-second windows advanced in 1-second steps. The reference HR of a window
is the dominant frequency of the band-passed reference PPG (0.7 to 3.0 Hz) in the same window.
A window receives an estimate only if at least 80 % of its samples are valid.

- **MAE, RMSE** in bpm, and **MAPE** in percent.
- **Pearson correlation** between estimate and reference over the pooled windows.
- **Bland-Altman** bias (estimate minus reference) and 95 % limits of agreement (bias plus and
  minus 1.96 standard deviations).
- **EC13 agreement:** share of windows with `|estimate - reference| <= max(5 bpm, 10 % of the
  reference)`, the accuracy requirement of ANSI/AAMI EC13 for heart rate meters.
- **Coverage:** share of windows for which a method returns an estimate. Windows without an
  estimate do not enter the error means and lower the coverage.

Window-level scoring is stricter than the single HR per video used in many publications. The
video-level protocol of the rPPG-Toolbox is reported in addition
(`results/tables/video_level_mae.csv`); there the video HR of ChromaPulse is the median of its
HR track.

## Paired bootstrap

Differences between ChromaPulse and another system are tested with a paired bootstrap over
subjects. The score of a subject is its mean error over all windows of tests 1 to 10 for which
the system gives an estimate. Subjects are resampled with replacement 2,000 times; the
reported interval is the 2.5 to 97.5 percentile range of the mean difference (other system
minus ChromaPulse), and P is the share of resamples in which ChromaPulse is more accurate. All
42 UBFC-rPPG and all 90 MCD-rPPG test subjects are used.

## Comparison systems

- **Published architectures retrained** (PhysNet, PhysFormer, EfficientPhys, RhythmFormer):
  the rPPG-Toolbox implementations, trained from random initialisation on the chunks, recipe
  and curriculum of the ChromaPulse networks, three seeds each; evaluated alone and in place
  of the network branch. PhysFormer receives the crops up-sampled to 128 x 128; RhythmFormer
  runs on the 72 x 72 crops with the clip padded to a multiple of 32 frames. The fusion
  settings are those of ChromaPulse and were not re-tuned per architecture.
- **Published checkpoints as released** (PhysNet, PhysFormer, EfficientPhys, TS-CAN, DeepPhys,
  RhythmFormer, FactorizePhys, iBVPNet, PhysMamba; weights trained on the PURE dataset) and the
  **signal-processing methods** (POS, CHROM, ICA, GREEN, LGI, PBV, OMIT): run with the
  face cropping, chunking and post-processing of the rPPG-Toolbox and scored on the windows
  defined above. Frames are interpolated onto a 30 fps grid, the last partial chunk is
  predicted from a chunk aligned to the end of the clip, and FactorizePhys uses the Haar
  detector. PBV is run with the right-hand side of its batched linear solve passed as column
  vectors, which NumPy 2 requires; the computation is otherwise unchanged.
- **Initial release:** a first version of the same pipeline with three networks trained before
  the study on 200 training and 50 validation recordings of a different MCD-rPPG partition
  (420/60/120 subjects), whose 120 test subjects contain all 90 test subjects used here. It is
  a reference row only.

## Configuration rule

The number of networks in the ensemble was the only free choice of the system. It was fixed by
a rule written, and made read-only, on 6 December 2026 at 18:10:18, before any network of the
study had been trained. The SHA-256 hash of the rule file is

```
0789beb32d81135bc11898fa2c3bcb71ccfc309bf71d443ef381fd0731fb66dc
```

The rule, with the names of team members removed, reads:

- **Candidates.** ChromaPulse-3 averages the networks of seeds 0 to 2; ChromaPulse-6 averages
  the networks of seeds 0 to 5. Everything else (pipeline and settings of
  `configs/submission.yaml`) is identical. The initial release is reported for reference and
  cannot be selected.
- **Selection data and score.** The 90 validation subjects, one recording each (rest and after
  exercise alternating), first 30 s, under ten video tests: tests 1 to 9 above and the H.265
  version of test 4. The score is the mean over the ten tests of the window MAE of the fused
  system output.
- **Rule 1.** ChromaPulse-6 is chosen only if its score is lower than that of ChromaPulse-3 by
  at least 0.05 bpm; otherwise ChromaPulse-3 is chosen, as the simpler and faster system.
- **Rule 2.** The chosen configuration must run in real time on four CPU threads without a GPU:
  the wall time of the whole program divided by the video duration must not exceed 1.0 with
  fixed-lag decoding at a lag of 5 s, measured on UBFC-rPPG subjects 1, 3 and 5. If it fails,
  the other candidate is taken if it passes.
- **Rule 3.** The results on UBFC-rPPG and on the MCD-rPPG test subjects are computed for every
  candidate and are not used for the choice.

Outcome: ChromaPulse-6 scored 5.696 bpm against 5.769 bpm for ChromaPulse-3 (difference
0.073 bpm) and reached a maximum real-time factor of 0.96, and was therefore selected. The hash
refers to the original rule file, which is kept by the team and names team members; the text
above reproduces its content.

## Audit

Every number of the report is copied from the result files by one script. An independent audit
re-checked every training run (epochs, checkpoints, validation error), every test set (number
of recordings and recipe), every result file (number of windows) and the decision above. A
provenance check confirmed that every result file was produced after the rule was frozen, and
a consistency check confirmed that every number that appears in two tables is identical.
