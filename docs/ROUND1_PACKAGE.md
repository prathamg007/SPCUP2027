# Round 1 submission package

The Round 1 files are written by `scripts/process_round1.py` (see the README). This document
describes their content. The package of the submission was produced from UBFC-rPPG DATASET_2,
subject 1. The recording of the dataset was converted to H.264 with the original frame timing
(constant rate factor 10, then 15 to meet the upload limit of the submission portal; the
delivered `target_video.mp4` has about 2.0 Mbit/s), and all other files were then computed from
`target_video.mp4` itself, so that they match the delivered video. At 640x480 this bitrate is
0.22 bits per pixel, more than the 0.18 bits per pixel of the 5 Mbit/s that the competition
specifies for a 1280x720 baseline recording:

```
python scripts/process_round1.py target_video.mp4 --reference <subject1 ground_truth.txt> \
    --metadata configs/metadata_ubfc_subject1.yaml --out Round1_Baseline
```

## Files

| File | Content |
|---|---|
| `Round1_Baseline_None.mat` | the six structures described below |
| `process_round1.py`, `process_round1.m` | the processing script and its MATLAB entry point |
| `target_video.mp4` | the facial video of the subject |
| `reference_signal.csv` | synchronised reference: `time_s`, `bvp`, `hr_bpm` |
| `processed_output.csv` | estimated HR, one row per 10-second window |
| `summary.json` | scalar metrics and processing time |

The file name follows the convention `Round<X>_<Condition>_<Constraint>.mat` of the competition
document; `--name` selects another name for a constrained recording.

## `Round1_Baseline_None.mat`

N is the number of samples on the 10 Hz analysis grid, W the number of HR windows (10 s long,
one per second) and R = 8 the number of skin regions. Times are in seconds from the first
frame. Missing scalars are NaN and missing arrays are empty.

### `facial_video`

| Field | Type | Content |
|---|---|---|
| `file` | text | name of the video file in the package (`target_video.mp4`) |
| `width`, `height` | integer | frame size in pixels |
| `fps_nominal` | real | average frame rate of the source video |
| `n_frames`, `duration_s` | real | frame count and duration of the source video (NaN if the container does not state them) |
| `source_codec` | text | codec of the source video |
| `analysis_fps` | real | rate of the analysis grid (10 Hz) |
| `n_frames_analysis` | integer | N |
| `face_crops` | uint8, N x 72 x 72 x 3 | RGB face crops of the tracked subject on the analysis grid |
| `face_crops_fps` | real | rate of `face_crops` (10 Hz) |

The complete raw video is delivered as `target_video.mp4`; the `.mat` file holds the face
crops that the network branch analyses, so that the file stays small.

### `roi_data`

| Field | Type | Content |
|---|---|---|
| `t` | real, N | time stamps |
| `roi_names` | text, R | glabella, medial forehead, left and right lateral forehead, left and right malar region, left and right lower cheek |
| `boxes_xyxy` | real, N x R x 4 | bounding box (x0, y0, x1, y1) of each region in pixels of the source frame |
| `rgb` | real, N x R x 3 | skin-weighted mean R, G, B of each region (0 to 255) |
| `n_pix` | real, N x R | effective number of skin pixels of each region |
| `occlusion` | real, N x R | unoccluded skin fraction of each region (0 to 1) |
| `face_px` | real, N | face width in pixels |
| `valid` | uint8, N | 1 where the face was tracked |

### `reference_signal`

| Field | Type | Content |
|---|---|---|
| `t_bvp`, `bvp` | real | reference blood volume pulse (contact PPG) with its time stamps |
| `t_hr`, `hr` | real | heart rate reported by the reference device (bpm) with its time stamps |

### `processed_signal`

| Field | Type | Content |
|---|---|---|
| `t` | real, N | time stamps of the pulse signals |
| `bvp` | real, N | fused pulse signal |
| `bvp_valid` | uint8, N | 1 where `bvp` is valid |
| `bvp_chrominance`, `bvp_network` | real, N | pulse signal of the chrominance branch and of the network branch |
| `hr_t` | real, W | window centres |
| `hr_bpm` | real, W | estimated heart rate (the output of the system) |
| `hr_confidence` | real, W | confidence of the estimate (0 to 1) |
| `hr_chrominance`, `hr_network` | real, W | spectral peak of each branch alone |
| `weight_network` | real, W | fusion weight of the network branch |
| `snr_db` | real, W | SNR of the fused spectrum |

### `metrics`

Computed on the windows for which both an estimate and a reference HR exist. The reference HR
of a window is the dominant frequency of the reference BVP in the same window.

| Field | Content |
|---|---|
| `n` | number of windows |
| `mae`, `rmse` | mean absolute error and root mean square error (bpm) |
| `mape` | mean absolute percentage error (%) |
| `pearson_r`, `r_ci_lo`, `r_ci_hi` | Pearson correlation with its 95 % interval (Fisher transform) |
| `ba_bias`, `ba_sd`, `ba_loa_lo`, `ba_loa_hi` | Bland-Altman bias (estimate minus reference), standard deviation and 95 % limits of agreement |
| `within5` | share of windows within 5 bpm of the reference |
| `coverage` | share of reference windows with an estimate |
| `reference_method` | how the reference HR was derived (`fft`) |
| `ref_hr` | reference HR per window (bpm) |
| `timing` | processing time of the front end, of each branch and of fusion and decoding (s) |

### `params`

| Field | Content |
|---|---|
| `camera_resolution` | width and height in pixels |
| `frame_rate_fps` | frame rate of the video |
| `illuminance_lux` | illuminance at the face; NaN when it was not measured |
| `camera_distance_m` | camera-to-subject distance |
| `fitzpatrick_skin_type` | Fitzpatrick type I to VI |
| `fitzpatrick_source` | whether the type was reported with the recording or estimated from skin colour |
| `skin_tone_estimate` | individual typology angle, its category, CIELAB L and b, number of frames used |
| `subject_age_years` | age of the subject; NaN when it is not recorded |
| `constraints_applied` | constraints of the competition applied to the video (`None` for the baseline) |
| `dataset`, `subject_id`, `camera`, `source_video_format`, `reference_device`, `illumination` | acquisition facts from the metadata file |
| `network_branch_used`, `network_ensemble_size` | whether the network branch ran, and with how many networks |
| `config` | the complete configuration of the run |
| `versions` | versions of the numerical packages |

For the submitted video the dataset documents a Logitech C920 webcam at 640 x 480 and 30
frames per second, a subject about 1 m from the camera and ambient indoor light. It records
neither the illuminance nor the age or the skin type of a subject. These fields are therefore
NaN, and the Fitzpatrick type is the estimate from the skin colour of the forehead.

## `processed_output.csv`

`time_s, hr_bpm, confidence, hr_chrominance_bpm, hr_network_bpm, weight_network, snr_db,
face_px, ref_hr_bpm`: window centre, estimated HR, confidence, HR of each branch, fusion weight
of the network branch, SNR of the fused spectrum, median face width in the window and
reference HR. An empty cell means that the value does not exist for that window.

## Result on the submitted video

| Windows | MAE | RMSE | MAPE | Pearson r [95 % interval] | Bias | Limits of agreement | Within 5 bpm | Coverage |
|---:|---:|---:|---:|---|---:|---|---:|---:|
| 43 | 1.13 bpm | 1.34 bpm | 1.05 % | 0.84 [0.73, 0.91] | -0.02 bpm | [-2.67, 2.64] bpm | 100 % | 100 % |

On the lossless recording of the dataset the same system gives an MAE of 1.19 bpm. The ONNX
networks and the PyTorch checkpoints give the same HR track.
