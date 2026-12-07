# Complete result tables

All tables of the report, generated from the CSV files in `results/tables/`. Errors are in beats per minute on 10-second windows advanced in 1-second steps unless stated otherwise. The tests are defined in [EVALUATION.md](EVALUATION.md).

## Window-level MAE on UBFC-rPPG (all 42 subjects)

MAE in bpm per test. "mean of 10" is the unweighted mean over the ten video tests; the H.265 version of the C5 test and the two-face test (C3) are reported outside this mean. "coverage %" is the share of windows with an estimate. Source: [`results/tables/main_ubfc.csv`](../results/tables/main_ubfc.csv).

| group | model | Baseline (original) | C1 low light | C4 320x240 | C5 10 fps 500 kbps | C6 aging | C7 mask | C1+C5 | C5+C7 | All together | Unfamiliar codecs (6-codec mix) | C5 with H.265 (not in mean) | C3 two faces | mean of 10 | coverage % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Final model | ChromaPulse | 1.50 | 2.82 | 1.50 | 2.64 | 1.53 | 1.80 | 15.37 | 6.50 | 17.17 | 5.22 | 2.86 | 2.15 | 5.61 | 99.76 |
| ChromaPulse configurations | ChromaPulse with 6 networks (chosen) | 1.50 | 2.82 | 1.50 | 2.64 | 1.53 | 1.80 | 15.37 | 6.50 | 17.17 | 5.22 | 2.86 |  | 5.61 | 99.76 |
| ChromaPulse configurations | ChromaPulse with 3 networks | 1.50 | 3.10 | 1.51 | 2.63 | 1.52 | 1.80 | 16.57 | 7.28 | 19.55 | 6.22 | 2.94 |  | 6.17 | 99.76 |
| ChromaPulse configurations | Initial release (reference) | 1.50 | 2.58 | 1.50 | 2.64 | 1.52 | 1.94 | 15.15 | 6.73 | 17.11 | 5.57 | 2.53 | 2.04 | 5.62 | 99.76 |
| Other models of the team | RegionTCN (3 seeds), Viterbi decoded | 1.27 | 12.88 | 1.25 | 5.23 | 1.31 | 1.54 | 20.51 | 8.12 | 19.67 | 9.71 | 5.54 |  | 8.15 | 99.89 |
| Other models of the team | RegionTCN (3 seeds), window peak | 1.16 | 15.05 | 1.16 | 8.39 | 1.22 | 1.46 | 21.87 | 10.72 | 19.90 | 10.75 | 6.34 |  | 9.17 | 99.19 |
| Other models of the team | BeatFormer adaptation (3 seeds), Viterbi decoded | 5.27 | 51.69 | 4.68 | 52.20 | 25.56 | 27.01 | 54.62 | 49.88 | 54.25 | 49.47 | 52.13 |  | 37.46 | 99.89 |
| Other models of the team | BeatFormer adaptation (3 seeds), window peak | 3.27 | 21.71 | 3.23 | 22.77 | 10.76 | 11.49 | 24.98 | 24.93 | 23.39 | 23.00 | 24.19 |  | 16.95 | 99.19 |
| Other models of the team | Multi-region 3D-CDC (3 seeds) | 1.81 | 16.19 | 1.95 | 8.49 | 2.10 | 3.99 | 23.69 | 10.71 | 24.47 | 11.13 | 6.31 |  | 10.45 | 99.16 |
| Other models of the team | Multi-region 3D-CDC (3 seeds) in ChromaPulse pipeline | 1.63 | 23.65 | 1.64 | 8.19 | 1.79 | 3.68 | 35.79 | 14.36 | 36.44 | 14.95 | 8.23 |  | 14.21 | 99.76 |
| Other models of the team | HR-regression CNN (3 seeds) | 21.91 | 16.51 | 18.28 | 24.91 | 24.62 | 23.15 | 21.71 | 24.13 | 15.62 | 23.67 | 24.72 |  | 21.45 | 99.19 |
| Other models of the team | ICA pipeline | 3.10 | 23.22 | 3.32 | 27.08 | 8.01 | 8.78 | 29.63 | 28.26 | 27.30 | 27.57 | 27.60 |  | 18.63 | 99.19 |
| Other models of the team | Hybrid region pipeline | 2.80 | 19.54 | 2.89 | 18.84 | 1.32 | 1.56 | 24.75 | 18.73 | 23.46 | 20.69 | 21.85 |  | 13.46 | 98.37 |
| Published architectures retrained from scratch on the training data of this study | PhysNet (3 seeds, alone) | 2.35 | 27.88 | 2.25 | 11.10 | 2.77 | 3.92 | 19.22 | 12.34 | 27.60 | 11.92 | 9.92 |  | 12.14 | 99.16 |
| Published architectures retrained from scratch on the training data of this study | PhysNet (3 seeds) in ChromaPulse pipeline | 2.12 | 41.19 | 2.61 | 10.82 | 3.14 | 4.17 | 18.50 | 12.57 | 32.28 | 12.07 | 9.57 |  | 13.95 | 99.76 |
| Published architectures retrained from scratch on the training data of this study | PhysFormer (3 seeds, alone) | 1.23 | 24.81 | 1.41 | 6.01 | 1.52 | 2.71 | 17.63 | 7.51 | 23.02 | 9.14 | 6.10 |  | 9.50 | 99.16 |
| Published architectures retrained from scratch on the training data of this study | PhysFormer (3 seeds) in ChromaPulse pipeline | 1.51 | 27.01 | 1.46 | 5.32 | 1.55 | 3.19 | 16.23 | 7.58 | 22.55 | 8.53 | 5.26 |  | 9.49 | 99.76 |
| Published architectures retrained from scratch on the training data of this study | EfficientPhys (3 seeds, alone) | 1.23 | 5.20 | 1.30 | 4.69 | 1.27 | 2.19 | 19.64 | 9.60 | 23.20 | 9.17 | 3.90 |  | 7.75 | 99.16 |
| Published architectures retrained from scratch on the training data of this study | EfficientPhys (3 seeds) in ChromaPulse pipeline | 1.54 | 12.79 | 1.54 | 6.86 | 1.55 | 1.71 | 51.43 | 25.42 | 55.94 | 26.39 | 8.05 |  | 18.52 | 99.76 |
| Published architectures retrained from scratch on the training data of this study | RhythmFormer (3 seeds, alone) | 1.43 | 5.36 | 1.36 | 4.66 | 1.35 | 1.97 | 14.96 | 6.82 | 20.27 | 7.29 | 3.50 |  | 6.55 | 99.16 |
| Published architectures retrained from scratch on the training data of this study | RhythmFormer (3 seeds) in ChromaPulse pipeline | 1.55 | 2.99 | 1.62 | 2.92 | 1.55 | 1.69 | 13.65 | 5.76 | 21.41 | 6.53 | 3.36 |  | 5.97 | 99.76 |
| Published architectures retrained from scratch on the training data of this study | RhythmFormer (seeds 1, 2 only; seed 0 learned late), alone | 1.61 | 7.11 | 1.60 | 5.60 | 1.59 | 2.20 | 16.41 | 7.24 | 22.12 | 7.46 | 4.43 |  | 7.29 | 99.16 |
| Published architectures retrained from scratch on the training data of this study | RhythmFormer (seeds 1, 2 only; seed 0 learned late) in ChromaPulse pipeline | 1.84 | 7.12 | 1.66 | 5.32 | 1.52 | 1.72 | 14.29 | 6.18 | 24.70 | 6.35 | 4.21 |  | 7.07 | 99.76 |
| Published checkpoints as released (PURE weights, toolbox protocol) | PhysNet | 3.71 | 31.30 | 4.73 | 31.38 | 8.45 | 13.19 | 30.55 | 36.42 | 32.38 | 29.28 | 31.13 |  | 22.14 | 100 |
| Published checkpoints as released (PURE weights, toolbox protocol) | PhysFormer | 2.34 | 39.69 | 2.82 | 25.45 | 2.99 | 9.41 | 28.84 | 34.24 | 26.76 | 22.62 | 16.52 |  | 19.52 | 100 |
| Published checkpoints as released (PURE weights, toolbox protocol) | EfficientPhys | 2.84 | 28.95 | 2.23 | 23.30 | 2.25 | 12.09 | 34.78 | 29.79 | 32.57 | 26.10 | 18.83 |  | 19.49 | 100 |
| Published checkpoints as released (PURE weights, toolbox protocol) | TS-CAN | 1.89 | 23.33 | 1.94 | 21.65 | 2.03 | 7.61 | 33.10 | 27.20 | 31.99 | 25.32 | 18.14 |  | 17.60 | 100 |
| Published checkpoints as released (PURE weights, toolbox protocol) | DeepPhys | 2.09 | 21.75 | 2.08 | 18.36 | 2.26 | 8.24 | 39.96 | 25.01 | 32.73 | 25.65 | 12.41 |  | 17.81 | 100 |
| Published checkpoints as released (PURE weights, toolbox protocol) | RhythmFormer | 2.50 | 19.40 | 1.83 | 25.97 | 2.24 | 7.14 | 24.53 | 33.43 | 23.23 | 31.03 | 33.74 |  | 17.13 | 100 |
| Published checkpoints as released (PURE weights, toolbox protocol) | FactorizePhys | 1.80 | 15.73 | 1.88 | 15.55 | 2.03 | 4.59 | 21.81 | 19.10 | 21.50 | 17.81 | 15.82 |  | 12.18 | 100 |
| Published checkpoints as released (PURE weights, toolbox protocol) | iBVPNet | 3.01 | 30.41 | 3.03 | 28.30 | 4.12 | 10.53 | 34.07 | 32.26 | 33.70 | 28.16 | 27.04 |  | 20.76 | 100 |
| Published checkpoints as released (PURE weights, toolbox protocol) | PhysMamba | 2.41 | 38.05 | 2.59 | 23.86 | 2.83 | 6.95 | 33.21 | 30.30 | 29.45 | 23.49 | 18.31 |  | 19.31 | 100 |
| Classical (no training) | CHROM, 8 regions (chrominance branch alone) | 1.21 | 19.17 | 1.25 | 18.88 | 1.40 | 1.51 | 24.93 | 18.87 | 25.05 | 20.57 | 21.62 |  | 13.28 | 99.39 |
| Classical (no training) | POS (toolbox) | 2.51 | 19.88 | 2.83 | 22.48 | 4.73 | 9.65 | 22.25 | 26.74 | 21.49 | 23.03 | 23.37 |  | 15.56 | 100 |
| Classical (no training) | CHROM (toolbox) | 3.26 | 21.10 | 3.27 | 20.61 | 4.54 | 8.35 | 23.04 | 22.79 | 22.49 | 21.53 | 23.22 |  | 15.10 | 100 |
| Classical (no training) | ICA (toolbox) | 12.53 | 27.31 | 12.18 | 24.80 | 15.18 | 22.47 | 26.67 | 26.41 | 25.27 | 29.20 | 29.36 |  | 22.20 | 100 |
| Classical (no training) | GREEN (toolbox) | 16.90 | 27.17 | 17.64 | 33.96 | 19.84 | 29.08 | 31.01 | 37.77 | 29.43 | 33.82 | 30.33 |  | 27.66 | 100 |
| Classical (no training) | LGI (toolbox) | 10.07 | 27.04 | 10.41 | 30.66 | 13.44 | 21.13 | 30.51 | 35.29 | 28.05 | 30.04 | 32.25 |  | 23.66 | 100 |
| Classical (no training) | PBV (toolbox) | 11.26 | 27.17 | 11.50 | 30.98 | 14.17 | 22.97 | 30.58 | 34.12 | 28.29 | 30.95 | 32.78 |  | 24.20 | 100 |
| Classical (no training) | OMIT (toolbox) | 9.97 | 27.12 | 10.38 | 30.67 | 13.37 | 21.10 | 30.56 | 35.26 | 28.08 | 30.03 | 32.21 |  | 23.65 | 100 |

## Window-level MAE on MCD-rPPG (90 held-out subjects, 180 recordings, first 60 s)

Layout as in the previous table. The source video of MCD-rPPG is MPEG-4 coded, so the unmodified test already contains coding artefacts. Source: [`results/tables/main_mcd.csv`](../results/tables/main_mcd.csv).

| group | model | Baseline (original) | C1 low light | C4 320x240 | C5 10 fps 500 kbps | C6 aging | C7 mask | C1+C5 | C5+C7 | All together | Unfamiliar codecs (6-codec mix) | C5 with H.265 (not in mean) | C3 two faces | mean of 10 | coverage % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Final model | ChromaPulse | 1.43 | 2.90 | 1.39 | 2.44 | 1.65 | 1.92 | 12.69 | 3.26 | 13.81 | 3.59 | 3.20 | 2.82 | 4.51 | 100 |
| ChromaPulse configurations | ChromaPulse with 6 networks (chosen) | 1.43 | 2.90 | 1.39 | 2.44 | 1.65 | 1.92 | 12.69 | 3.26 | 13.81 | 3.59 | 3.20 |  | 4.51 | 100 |
| ChromaPulse configurations | ChromaPulse with 3 networks | 1.60 | 2.83 | 1.38 | 2.88 | 1.74 | 2.10 | 11.45 | 3.58 | 13.61 | 3.60 | 3.63 |  | 4.48 | 100 |
| ChromaPulse configurations | Initial release (reference) | 1.46 | 3.04 | 1.40 | 2.40 | 1.70 | 2.04 | 13.84 | 3.33 | 13.27 | 3.69 | 3.26 | 2.77 | 4.62 | 100 |
| Other models of the team | RegionTCN (3 seeds), Viterbi decoded | 1.74 | 11.91 | 1.56 | 4.35 | 1.78 | 2.86 | 13.47 | 5.48 | 14.35 | 5.36 | 5.99 |  | 6.29 | 99.32 |
| Other models of the team | RegionTCN (3 seeds), window peak | 1.97 | 15.78 | 1.98 | 5.61 | 2.70 | 3.83 | 15.21 | 7.36 | 16.48 | 8.10 | 6.97 |  | 7.90 | 99.23 |
| Other models of the team | BeatFormer adaptation (3 seeds), Viterbi decoded | 9.42 | 33.12 | 9.37 | 23.30 | 14.72 | 19.94 | 35.70 | 29.98 | 35.75 | 25.48 | 28.55 |  | 23.68 | 99.32 |
| Other models of the team | BeatFormer adaptation (3 seeds), window peak | 6.33 | 17.00 | 5.59 | 11.18 | 7.51 | 10.01 | 17.82 | 13.88 | 18.76 | 12.39 | 14.30 |  | 12.05 | 99.23 |
| Other models of the team | Multi-region 3D-CDC (3 seeds) | 1.62 | 7.98 | 1.70 | 3.87 | 2.05 | 2.78 | 15.30 | 5.12 | 15.88 | 5.69 | 5.31 |  | 6.20 | 99.95 |
| Other models of the team | Multi-region 3D-CDC (3 seeds) in ChromaPulse pipeline | 1.81 | 5.47 | 1.82 | 3.60 | 2.38 | 3.03 | 19.14 | 4.32 | 19.98 | 4.20 | 5.52 |  | 6.57 | 100 |
| Other models of the team | HR-regression CNN (3 seeds) | 12.05 | 15.12 | 12.77 | 11.43 | 11.75 | 12.26 | 11.60 | 11.67 | 14.91 | 11.46 | 11.41 |  | 12.50 | 99.23 |
| Other models of the team | ICA pipeline | 9.53 | 21.01 | 8.77 | 15.40 | 11.64 | 15.13 | 19.02 | 17.18 | 20.95 | 21.76 | 17.15 |  | 16.04 | 99.23 |
| Other models of the team | Hybrid region pipeline | 16.78 | 23.21 | 14.19 | 15.88 | 12.96 | 14.90 | 16.41 | 16.99 | 18.31 | 23.68 | 21.23 |  | 17.33 | 99.88 |
| Published architectures retrained from scratch on the training data of this study | PhysNet (3 seeds, alone) | 1.71 | 6.85 | 1.69 | 3.68 | 2.04 | 3.03 | 14.25 | 5.88 | 13.40 | 6.18 | 5.57 |  | 5.87 | 99.95 |
| Published architectures retrained from scratch on the training data of this study | PhysNet (3 seeds) in ChromaPulse pipeline | 1.97 | 5.62 | 1.86 | 3.32 | 2.03 | 2.88 | 13.71 | 5.26 | 12.77 | 5.40 | 4.53 |  | 5.48 | 100 |
| Published architectures retrained from scratch on the training data of this study | PhysFormer (3 seeds, alone) | 1.26 | 7.47 | 1.21 | 2.68 | 1.52 | 1.63 | 15.66 | 4.20 | 15.09 | 4.85 | 4.63 |  | 5.56 | 99.95 |
| Published architectures retrained from scratch on the training data of this study | PhysFormer (3 seeds) in ChromaPulse pipeline | 1.51 | 4.51 | 1.50 | 2.58 | 1.81 | 1.68 | 15.40 | 3.58 | 14.28 | 4.08 | 3.58 |  | 5.09 | 100 |
| Published architectures retrained from scratch on the training data of this study | EfficientPhys (3 seeds, alone) | 1.45 | 7.35 | 1.54 | 4.31 | 1.93 | 3.72 | 21.02 | 8.95 | 22.63 | 7.08 | 6.62 |  | 8.00 | 99.95 |
| Published architectures retrained from scratch on the training data of this study | EfficientPhys (3 seeds) in ChromaPulse pipeline | 1.79 | 13.01 | 2.20 | 5.47 | 2.44 | 4.89 | 37.02 | 16.38 | 37.67 | 10.31 | 11.22 |  | 13.12 | 100 |
| Published architectures retrained from scratch on the training data of this study | RhythmFormer (3 seeds, alone) | 1.08 | 3.72 | 1.15 | 2.12 | 1.27 | 1.42 | 13.98 | 2.99 | 17.39 | 3.44 | 3.21 |  | 4.86 | 99.95 |
| Published architectures retrained from scratch on the training data of this study | RhythmFormer (3 seeds) in ChromaPulse pipeline | 1.39 | 3.33 | 1.35 | 2.01 | 1.47 | 1.64 | 12.31 | 2.42 | 15.32 | 3.02 | 2.82 |  | 4.43 | 100 |
| Published architectures retrained from scratch on the training data of this study | RhythmFormer (seeds 1, 2 only; seed 0 learned late), alone | 1.11 | 3.95 | 1.18 | 2.09 | 1.26 | 1.45 | 14.25 | 3.04 | 17.99 | 3.49 | 3.29 |  | 4.98 | 99.95 |
| Published architectures retrained from scratch on the training data of this study | RhythmFormer (seeds 1, 2 only; seed 0 learned late) in ChromaPulse pipeline | 1.39 | 3.17 | 1.37 | 1.96 | 1.45 | 1.52 | 12.23 | 2.41 | 15.86 | 2.99 | 2.85 |  | 4.44 | 100 |
| Published checkpoints as released (PURE weights, toolbox protocol) | PhysNet | 14.95 | 20.45 | 14.94 | 26.60 | 12.53 | 18.50 | 26.42 | 31.47 | 25.07 | 26.39 | 26.60 |  | 21.73 | 100 |
| Published checkpoints as released (PURE weights, toolbox protocol) | PhysFormer | 34.63 | 36.20 | 32.88 | 27.74 | 18.91 | 27.65 | 24.83 | 33.88 | 28.20 | 38.26 | 28.90 |  | 30.32 | 100 |
| Published checkpoints as released (PURE weights, toolbox protocol) | EfficientPhys | 14.08 | 17.03 | 14.16 | 10.36 | 4.81 | 12.05 | 27.14 | 17.25 | 21.79 | 15.46 | 13.99 |  | 15.41 | 100 |
| Published checkpoints as released (PURE weights, toolbox protocol) | TS-CAN | 26.01 | 20.19 | 26.89 | 17.68 | 13.47 | 18.23 | 29.85 | 19.96 | 21.10 | 22.32 | 19.78 |  | 21.57 | 100 |
| Published checkpoints as released (PURE weights, toolbox protocol) | DeepPhys | 16.95 | 20.65 | 17.85 | 18.72 | 15.01 | 20.30 | 32.27 | 21.48 | 22.50 | 22.58 | 18.61 |  | 20.83 | 100 |
| Published checkpoints as released (PURE weights, toolbox protocol) | RhythmFormer | 25.71 | 34.03 | 24.34 | 34.11 | 24.71 | 28.83 | 32.47 | 39.23 | 41.17 | 34.12 | 34.01 |  | 31.87 | 100 |
| Published checkpoints as released (PURE weights, toolbox protocol) | FactorizePhys | 4.05 | 15.16 | 4.02 | 16.70 | 4.09 | 8.63 | 18.48 | 24.02 | 20.42 | 18.69 | 20.79 |  | 13.43 | 100 |
| Published checkpoints as released (PURE weights, toolbox protocol) | iBVPNet | 7.79 | 15.67 | 8.26 | 16.67 | 8.13 | 12.15 | 19.24 | 22.06 | 20.47 | 17.82 | 18.75 |  | 14.83 | 100 |
| Published checkpoints as released (PURE weights, toolbox protocol) | PhysMamba | 26.69 | 28.27 | 26.76 | 26.86 | 9.32 | 20.90 | 23.56 | 35.20 | 26.94 | 34.21 | 30.33 |  | 25.87 | 100 |
| Classical (no training) | CHROM, 8 regions (chrominance branch alone) | 8.96 | 22.08 | 9.06 | 15.25 | 12.36 | 14.04 | 16.34 | 18.01 | 19.65 | 21.68 | 20.47 |  | 15.74 | 99.95 |
| Classical (no training) | POS (toolbox) | 4.95 | 17.61 | 5.03 | 21.35 | 8.67 | 15.07 | 16.96 | 30.65 | 20.70 | 22.94 | 28.82 |  | 16.39 | 100 |
| Classical (no training) | CHROM (toolbox) | 7.68 | 16.93 | 7.58 | 19.27 | 9.35 | 13.57 | 16.69 | 21.33 | 17.66 | 17.18 | 29.92 |  | 14.72 | 100 |
| Classical (no training) | ICA (toolbox) | 11.15 | 17.29 | 11.39 | 19.39 | 10.93 | 16.47 | 17.41 | 24.57 | 21.70 | 18.64 | 26.91 |  | 16.89 | 100 |
| Classical (no training) | GREEN (toolbox) | 13.96 | 20.47 | 13.83 | 18.77 | 14.44 | 19.85 | 25.09 | 22.05 | 32.83 | 21.10 | 19.42 |  | 20.24 | 100 |
| Classical (no training) | LGI (toolbox) | 8.77 | 20.03 | 8.90 | 32.90 | 12.65 | 18.75 | 19.37 | 40.06 | 26.81 | 31.54 | 29.99 |  | 21.98 | 100 |
| Classical (no training) | PBV (toolbox) | 12.56 | 21.19 | 13.49 | 25.64 | 15.68 | 21.48 | 19.63 | 34.04 | 26.12 | 27.96 | 25.33 |  | 21.78 | 100 |
| Classical (no training) | OMIT (toolbox) | 8.74 | 20.02 | 8.92 | 32.95 | 12.68 | 18.79 | 19.36 | 40.06 | 26.81 | 31.48 | 29.98 |  | 21.98 | 100 |

## Agreement with the reference per test

MAE and RMSE in bpm, MAPE in percent, Pearson correlation, Bland-Altman bias and half-width of the 95 % limits of agreement (1.96 standard deviations), and share of windows within the ANSI/AAMI EC13 limit. Source: [`results/tables/clinical_agreement.csv`](../results/tables/clinical_agreement.csv).

| dataset | system | test | windows | MAE | RMSE | MAPE_pct | pearson_r | BA_bias | BA_LoA_1p96SD | EC13_within_pct |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| UBFC | Initial release (reference) | Baseline (original) | 2387 | 1.50 | 2.54 | 1.54 | 0.99 | -0.33 | 4.93 | 98.74 |
| UBFC | Initial release (reference) | C1 low light | 2386 | 2.58 | 4.88 | 2.54 | 0.96 | -1.06 | 9.33 | 94.34 |
| UBFC | Initial release (reference) | C4 320x240 | 2387 | 1.50 | 2.46 | 1.54 | 0.99 | -0.43 | 4.75 | 98.99 |
| UBFC | Initial release (reference) | C5 10 fps 500 kbps | 2386 | 2.64 | 5.48 | 2.53 | 0.95 | -1.50 | 10.32 | 94.76 |
| UBFC | Initial release (reference) | C6 aging | 2386 | 1.52 | 2.54 | 1.57 | 0.99 | -0.35 | 4.93 | 98.74 |
| UBFC | Initial release (reference) | C7 mask | 2386 | 1.94 | 3.86 | 1.93 | 0.98 | -0.79 | 7.42 | 96.98 |
| UBFC | Initial release (reference) | C1+C5 | 2386 | 15.15 | 20.72 | 15.42 | 0.16 | -7.81 | 37.62 | 46.81 |
| UBFC | Initial release (reference) | C5+C7 | 2386 | 6.73 | 13.40 | 6.14 | 0.73 | -5.11 | 24.27 | 80.55 |
| UBFC | Initial release (reference) | All together | 2324 | 17.11 | 21.41 | 17.58 | 0.40 | -11.64 | 35.23 | 36.75 |
| UBFC | Initial release (reference) | Unfamiliar codecs (6-codec mix) | 2387 | 5.57 | 10.69 | 5.33 | 0.82 | -3.45 | 19.84 | 83.45 |
| UBFC | Initial release (reference) | all 10 pooled | 23801 | 5.59 | 11.23 | 5.58 | 0.80 | -3.23 | 21.08 | 83.14 |
| UBFC | ChromaPulse | Baseline (original) | 2387 | 1.50 | 2.55 | 1.55 | 0.99 | -0.29 | 4.97 | 98.62 |
| UBFC | ChromaPulse | C1 low light | 2386 | 2.82 | 5.53 | 2.73 | 0.95 | -1.28 | 10.54 | 93.84 |
| UBFC | ChromaPulse | C4 320x240 | 2387 | 1.50 | 2.52 | 1.55 | 0.99 | -0.29 | 4.91 | 98.79 |
| UBFC | ChromaPulse | C5 10 fps 500 kbps | 2386 | 2.64 | 5.43 | 2.52 | 0.95 | -1.42 | 10.27 | 94.51 |
| UBFC | ChromaPulse | C6 aging | 2386 | 1.53 | 2.57 | 1.57 | 0.99 | -0.32 | 4.99 | 98.66 |
| UBFC | ChromaPulse | C7 mask | 2386 | 1.80 | 3.22 | 1.82 | 0.98 | -0.63 | 6.19 | 97.65 |
| UBFC | ChromaPulse | C1+C5 | 2386 | 15.37 | 21.24 | 15.50 | 0.14 | -8.52 | 38.14 | 49.20 |
| UBFC | ChromaPulse | C5+C7 | 2386 | 6.50 | 12.97 | 5.95 | 0.75 | -4.98 | 23.47 | 81.56 |
| UBFC | ChromaPulse | All together | 2324 | 17.17 | 21.54 | 17.75 | 0.40 | -11.60 | 35.58 | 37.09 |
| UBFC | ChromaPulse | Unfamiliar codecs (6-codec mix) | 2387 | 5.22 | 10.60 | 5.06 | 0.81 | -2.66 | 20.12 | 85.34 |
| UBFC | ChromaPulse | all 10 pooled | 23801 | 5.57 | 11.30 | 5.57 | 0.80 | -3.18 | 21.25 | 83.65 |
| MCD | Initial release (reference) | Baseline (original) | 9000 | 1.46 | 3.66 | 1.81 | 0.97 | -0.09 | 7.17 | 96.68 |
| MCD | Initial release (reference) | C1 low light | 9000 | 3.04 | 6.93 | 3.91 | 0.88 | 0.71 | 13.51 | 90.66 |
| MCD | Initial release (reference) | C4 320x240 | 9001 | 1.40 | 3.45 | 1.75 | 0.97 | -0.13 | 6.77 | 96.84 |
| MCD | Initial release (reference) | C5 10 fps 500 kbps | 9000 | 2.40 | 6.37 | 2.74 | 0.90 | -0.73 | 12.40 | 93.94 |
| MCD | Initial release (reference) | C6 aging | 9000 | 1.70 | 4.32 | 2.03 | 0.96 | -0.38 | 8.44 | 95.47 |
| MCD | Initial release (reference) | C7 mask | 9000 | 2.04 | 5.20 | 2.41 | 0.93 | -0.60 | 10.12 | 94.30 |
| MCD | Initial release (reference) | C1+C5 | 9000 | 13.84 | 17.89 | 18.45 | 0.20 | 6.96 | 32.31 | 40.13 |
| MCD | Initial release (reference) | C5+C7 | 9000 | 3.33 | 7.41 | 3.80 | 0.86 | -1.17 | 14.34 | 88.86 |
| MCD | Initial release (reference) | All together | 9000 | 13.27 | 17.17 | 17.64 | 0.11 | 4.35 | 32.56 | 41.74 |
| MCD | Initial release (reference) | Unfamiliar codecs (6-codec mix) | 9000 | 3.69 | 8.19 | 4.41 | 0.83 | -0.63 | 16.01 | 87.89 |
| MCD | Initial release (reference) | all 10 pooled | 90001 | 4.62 | 9.47 | 5.89 | 0.77 | 0.83 | 18.49 | 82.65 |
| MCD | ChromaPulse | Baseline (original) | 9000 | 1.43 | 3.61 | 1.79 | 0.97 | -0.07 | 7.08 | 96.89 |
| MCD | ChromaPulse | C1 low light | 9000 | 2.90 | 6.53 | 3.64 | 0.89 | 0.50 | 12.76 | 90.74 |
| MCD | ChromaPulse | C4 320x240 | 9001 | 1.39 | 3.54 | 1.73 | 0.97 | -0.04 | 6.93 | 96.78 |
| MCD | ChromaPulse | C5 10 fps 500 kbps | 9000 | 2.44 | 6.35 | 2.76 | 0.90 | -0.86 | 12.32 | 93.46 |
| MCD | ChromaPulse | C6 aging | 9000 | 1.65 | 4.25 | 1.97 | 0.96 | -0.34 | 8.30 | 95.81 |
| MCD | ChromaPulse | C7 mask | 9000 | 1.92 | 4.68 | 2.32 | 0.95 | -0.30 | 9.16 | 94.70 |
| MCD | ChromaPulse | C1+C5 | 9000 | 12.69 | 16.68 | 16.64 | 0.24 | 4.21 | 31.63 | 43.58 |
| MCD | ChromaPulse | C5+C7 | 9000 | 3.26 | 7.04 | 3.88 | 0.87 | -0.37 | 13.78 | 88.97 |
| MCD | ChromaPulse | All together | 9000 | 13.81 | 17.49 | 18.18 | 0.08 | 3.58 | 33.57 | 38.81 |
| MCD | ChromaPulse | Unfamiliar codecs (6-codec mix) | 9000 | 3.59 | 7.93 | 4.34 | 0.84 | -0.40 | 15.52 | 87.58 |
| MCD | ChromaPulse | all 10 pooled | 90001 | 4.51 | 9.19 | 5.72 | 0.78 | 0.59 | 17.98 | 82.73 |

## Paired bootstrap against every model

Difference in mean error over the ten tests, other model minus ChromaPulse (bpm; positive: ChromaPulse is more accurate), 95 % interval and share of resamples in which ChromaPulse is more accurate. Source: [`results/tables/paired_bootstrap.csv`](../results/tables/paired_bootstrap.csv).

| dataset | model | people | delta_other_minus_ChromaPulse | ci_lo | ci_hi | P_ChromaPulse_better |
|---|---|---:|---:|---:|---:|---:|
| UBFC | ChromaPulse with 3 networks | 42 | 0.57 | 0.15 | 1.04 | 1.00 |
| UBFC | Initial release (reference) | 42 | 0.03 | -0.17 | 0.23 | 0.60 |
| UBFC | RegionTCN (3 seeds), Viterbi decoded | 42 | 2.58 | 1.76 | 3.48 | 1 |
| UBFC | RegionTCN (3 seeds), window peak | 42 | 3.54 | 2.93 | 4.13 | 1 |
| UBFC | BeatFormer adaptation (3 seeds), Viterbi decoded | 42 | 31.86 | 27.66 | 36.10 | 1 |
| UBFC | BeatFormer adaptation (3 seeds), window peak | 42 | 11.36 | 9.91 | 12.84 | 1 |
| UBFC | Multi-region 3D-CDC (3 seeds) | 42 | 4.72 | 3.50 | 6.00 | 1 |
| UBFC | Multi-region 3D-CDC (3 seeds) in ChromaPulse pipeline | 42 | 8.51 | 5.97 | 11.30 | 1 |
| UBFC | HR-regression CNN (3 seeds) | 42 | 15.89 | 13.13 | 18.90 | 1 |
| UBFC | ICA pipeline | 42 | 13.02 | 11.36 | 14.47 | 1 |
| UBFC | Hybrid region pipeline | 42 | 7.74 | 6.93 | 8.51 | 1 |
| UBFC | PhysNet (3 seeds, alone) | 42 | 6.35 | 4.87 | 8.06 | 1 |
| UBFC | PhysNet (3 seeds) in ChromaPulse pipeline | 42 | 8.27 | 6.43 | 10.26 | 1 |
| UBFC | PhysFormer (3 seeds, alone) | 42 | 3.78 | 3.10 | 4.46 | 1 |
| UBFC | PhysFormer (3 seeds) in ChromaPulse pipeline | 42 | 3.86 | 2.73 | 5.03 | 1 |
| UBFC | EfficientPhys (3 seeds, alone) | 42 | 2.04 | 1.50 | 2.58 | 1 |
| UBFC | EfficientPhys (3 seeds) in ChromaPulse pipeline | 42 | 12.89 | 10.34 | 15.17 | 1 |
| UBFC | RhythmFormer (3 seeds, alone) | 42 | 0.85 | 0.19 | 1.51 | 0.99 |
| UBFC | RhythmFormer (3 seeds) in ChromaPulse pipeline | 42 | 0.34 | -0.48 | 1.14 | 0.80 |
| UBFC | RhythmFormer (seeds 1, 2 only; seed 0 learned late), alone | 42 | 1.60 | 0.71 | 2.61 | 1 |
| UBFC | RhythmFormer (seeds 1, 2 only; seed 0 learned late) in ChromaPulse pipeline | 42 | 1.43 | 0.20 | 2.84 | 0.99 |
| UBFC | PhysNet | 42 | 16.58 | 15.19 | 17.94 | 1 |
| UBFC | PhysFormer | 42 | 13.95 | 12.64 | 15.33 | 1 |
| UBFC | EfficientPhys | 42 | 14.00 | 12.09 | 15.93 | 1 |
| UBFC | TS-CAN | 42 | 12.07 | 10.25 | 13.83 | 1 |
| UBFC | DeepPhys | 42 | 12.26 | 10.31 | 14.12 | 1 |
| UBFC | RhythmFormer | 42 | 11.61 | 10.17 | 12.88 | 1 |
| UBFC | FactorizePhys | 42 | 6.59 | 5.91 | 7.33 | 1 |
| UBFC | iBVPNet | 42 | 15.20 | 12.98 | 17.35 | 1 |
| UBFC | PhysMamba | 42 | 13.76 | 12.66 | 14.85 | 1 |
| UBFC | CHROM, 8 regions (chrominance branch alone) | 42 | 7.62 | 6.86 | 8.34 | 1 |
| UBFC | POS (toolbox) | 42 | 9.95 | 9.00 | 10.99 | 1 |
| UBFC | CHROM (toolbox) | 42 | 9.48 | 8.38 | 10.68 | 1 |
| UBFC | ICA (toolbox) | 42 | 16.49 | 14.05 | 18.95 | 1 |
| UBFC | GREEN (toolbox) | 42 | 21.98 | 18.86 | 25.46 | 1 |
| UBFC | LGI (toolbox) | 42 | 17.99 | 16.11 | 20.11 | 1 |
| UBFC | PBV (toolbox) | 42 | 18.58 | 16.84 | 20.59 | 1 |
| UBFC | OMIT (toolbox) | 42 | 17.98 | 15.97 | 20.16 | 1 |
| MCD | ChromaPulse with 3 networks | 90 | -0.03 | -0.17 | 0.14 | 0.34 |
| MCD | Initial release (reference) | 90 | 0.11 | -0.04 | 0.27 | 0.91 |
| MCD | RegionTCN (3 seeds), Viterbi decoded | 90 | 1.81 | 1.45 | 2.18 | 1 |
| MCD | RegionTCN (3 seeds), window peak | 90 | 3.43 | 3.07 | 3.80 | 1 |
| MCD | BeatFormer adaptation (3 seeds), Viterbi decoded | 90 | 19.17 | 16.77 | 21.75 | 1 |
| MCD | BeatFormer adaptation (3 seeds), window peak | 90 | 7.55 | 6.99 | 8.15 | 1 |
| MCD | Multi-region 3D-CDC (3 seeds) | 90 | 1.69 | 1.31 | 2.08 | 1 |
| MCD | Multi-region 3D-CDC (3 seeds) in ChromaPulse pipeline | 90 | 2.07 | 1.38 | 2.90 | 1 |
| MCD | HR-regression CNN (3 seeds) | 90 | 8.02 | 7.06 | 9.07 | 1 |
| MCD | ICA pipeline | 90 | 11.54 | 10.42 | 12.63 | 1 |
| MCD | Hybrid region pipeline | 90 | 12.82 | 12.10 | 13.63 | 1 |
| MCD | PhysNet (3 seeds, alone) | 90 | 1.36 | 0.92 | 1.82 | 1 |
| MCD | PhysNet (3 seeds) in ChromaPulse pipeline | 90 | 0.97 | 0.54 | 1.44 | 1 |
| MCD | PhysFormer (3 seeds, alone) | 90 | 1.04 | 0.71 | 1.41 | 1 |
| MCD | PhysFormer (3 seeds) in ChromaPulse pipeline | 90 | 0.58 | 0.25 | 0.92 | 1 |
| MCD | EfficientPhys (3 seeds, alone) | 90 | 3.48 | 3.10 | 3.88 | 1 |
| MCD | EfficientPhys (3 seeds) in ChromaPulse pipeline | 90 | 8.61 | 7.22 | 10.15 | 1 |
| MCD | RhythmFormer (3 seeds, alone) | 90 | 0.34 | 0.09 | 0.60 | 0.99 |
| MCD | RhythmFormer (3 seeds) in ChromaPulse pipeline | 90 | -0.08 | -0.35 | 0.17 | 0.29 |
| MCD | RhythmFormer (seeds 1, 2 only; seed 0 learned late), alone | 90 | 0.47 | 0.20 | 0.72 | 1 |
| MCD | RhythmFormer (seeds 1, 2 only; seed 0 learned late) in ChromaPulse pipeline | 90 | -0.07 | -0.39 | 0.25 | 0.33 |
| MCD | PhysNet | 90 | 17.22 | 16.37 | 18.08 | 1 |
| MCD | PhysFormer | 90 | 25.81 | 24.15 | 27.52 | 1 |
| MCD | EfficientPhys | 90 | 10.91 | 9.60 | 12.23 | 1 |
| MCD | TS-CAN | 90 | 17.06 | 15.82 | 18.26 | 1 |
| MCD | DeepPhys | 90 | 16.32 | 14.64 | 18.01 | 1 |
| MCD | RhythmFormer | 90 | 27.36 | 26.10 | 28.56 | 1 |
| MCD | FactorizePhys | 90 | 8.92 | 8.33 | 9.52 | 1 |
| MCD | iBVPNet | 90 | 10.32 | 8.83 | 11.85 | 1 |
| MCD | PhysMamba | 90 | 21.36 | 20.13 | 22.69 | 1 |
| MCD | CHROM, 8 regions (chrominance branch alone) | 90 | 11.24 | 10.63 | 11.88 | 1 |
| MCD | POS (toolbox) | 90 | 11.88 | 11.19 | 12.62 | 1 |
| MCD | CHROM (toolbox) | 90 | 10.21 | 9.66 | 10.77 | 1 |
| MCD | ICA (toolbox) | 90 | 12.38 | 11.60 | 13.18 | 1 |
| MCD | GREEN (toolbox) | 90 | 15.73 | 14.21 | 17.33 | 1 |
| MCD | LGI (toolbox) | 90 | 17.47 | 16.61 | 18.31 | 1 |
| MCD | PBV (toolbox) | 90 | 17.27 | 16.26 | 18.29 | 1 |
| MCD | OMIT (toolbox) | 90 | 17.47 | 16.57 | 18.29 | 1 |

## Ablation of ChromaPulse

One component changed at a time; window MAE in bpm. Source: [`results/tables/ablation.csv`](../results/tables/ablation.csv).

| dataset | variant | Baseline (original) | C1 low light | C4 320x240 | C5 10 fps 500 kbps | C6 aging | C7 mask | C1+C5 | C5+C7 | All together | Unfamiliar codecs (6-codec mix) | C5 with H.265 (not in mean) | mean of 10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UBFC | Full system | 1.50 | 2.82 | 1.50 | 2.64 | 1.53 | 1.80 | 15.37 | 6.50 | 17.17 | 5.22 | 2.86 | 5.61 |
| UBFC | Network branch only | 1.21 | 4.16 | 1.25 | 4.13 | 1.28 | 2.35 | 16.60 | 7.42 | 17.82 | 7.22 | 2.92 | 6.34 |
| UBFC | Chrominance branch only | 1.21 | 19.17 | 1.25 | 18.88 | 1.40 | 1.51 | 24.93 | 18.87 | 25.05 | 20.57 | 21.62 | 13.28 |
| UBFC | Kalman tracker instead of Viterbi decoder | 1.79 | 4.41 | 1.52 | 3.15 | 1.56 | 1.98 | 15.99 | 6.99 | 16.21 | 5.84 | 3.47 | 5.95 |
| UBFC | crop blur off | 1.50 | 2.76 | 1.48 | 2.70 | 1.54 | 1.79 | 13.82 | 5.99 | 15.78 | 4.61 | 2.50 | 5.20 |
| UBFC | crop blur off, networks alone | 1.23 | 4.00 | 1.24 | 3.91 | 1.27 | 2.31 | 15.30 | 7.08 | 17.52 | 6.71 | 2.82 | 6.06 |
| UBFC | mask rule off | 1.50 | 2.82 | 1.50 | 2.64 | 1.53 | 2.15 | 15.37 | 6.96 | 17.30 | 5.22 | 2.86 | 5.70 |
| UBFC | SNR-scaled evidence off | 1.50 | 2.95 | 1.49 | 2.62 | 1.51 | 1.84 | 15.21 | 5.78 | 16.93 | 6.55 | 2.31 | 5.64 |
| MCD | Full system | 1.43 | 2.90 | 1.39 | 2.44 | 1.65 | 1.92 | 12.69 | 3.26 | 13.81 | 3.59 | 3.20 | 4.51 |
| MCD | Network branch only | 1.22 | 4.86 | 1.20 | 2.93 | 1.59 | 2.34 | 15.24 | 5.18 | 15.70 | 4.79 | 4.57 | 5.50 |
| MCD | Chrominance branch only | 8.96 | 22.08 | 9.06 | 15.25 | 12.36 | 14.04 | 16.34 | 18.01 | 19.65 | 21.68 | 20.47 | 15.74 |
| MCD | Kalman tracker instead of Viterbi decoder | 1.63 | 3.95 | 1.40 | 3.21 | 1.83 | 2.43 | 14.19 | 4.80 | 14.57 | 4.44 | 4.26 | 5.24 |
| MCD | crop blur off | 1.42 | 3.22 | 1.37 | 2.39 | 1.59 | 1.93 | 14.42 | 3.28 | 13.92 | 3.42 | 2.80 | 4.70 |
| MCD | crop blur off, networks alone | 1.24 | 5.46 | 1.23 | 2.85 | 1.60 | 2.31 | 16.25 | 5.19 | 15.89 | 4.62 | 4.36 | 5.67 |
| MCD | mask rule off | 1.43 | 2.90 | 1.39 | 2.44 | 1.65 | 1.90 | 12.70 | 3.34 | 13.67 | 3.59 | 3.20 | 4.50 |
| MCD | SNR-scaled evidence off | 1.40 | 3.19 | 1.36 | 2.42 | 1.59 | 2.03 | 13.26 | 3.48 | 13.50 | 3.59 | 3.12 | 4.58 |

## Two-face composites (C3)

MAE against the reference of the target, share of windows within 5 bpm of the target, share of windows closer to the HR of the bystander, and coverage. Source: [`results/tables/two_faces.csv`](../results/tables/two_faces.csv).

| system | layout | dataset | videos | MAE_vs_target | within5_of_target_pct | closer_to_bystander_pct | coverage_pct |
|---|---|---|---:|---:|---:|---:|---:|
| ChromaPulse, designated target | side by side | UBFC | 42 | 2.15 | 87.39 | 1.63 | 95.06 |
| ChromaPulse, designated target | small target next to a large bystander | UBFC | 42 |  | 0 | 0 | 0 |
| ChromaPulse, designated target | side by side | MCD | 179 | 2.82 | 76.05 | 3.25 | 85.53 |
| ChromaPulse, designated target | small target next to a large bystander | MCD | 178 | 5.31 | 1.07 | 0.33 | 1.59 |
| Initial release, designated target | side by side | UBFC | 42 | 2.04 | 88.19 | 1.09 | 95.06 |
| Initial release, designated target | small target next to a large bystander | UBFC | 42 |  | 0 | 0 | 0 |
| Initial release, designated target | side by side | MCD | 179 | 2.77 | 75.93 | 3.41 | 85.53 |
| Initial release, designated target | small target next to a large bystander | MCD | 178 | 6.47 | 1.11 | 0.41 | 1.59 |
| ChromaPulse, largest central face | side by side | UBFC | 42 | 12.68 | 56.14 | 40.26 | 100 |
| ChromaPulse, largest central face | side by side | MCD | 179 | 12.38 | 44.47 | 42.31 | 100 |

## Online decoding

Window MAE of the fixed-lag decoder and of the forward filter; the output latency is the time from a moment to its HR output. Source: [`results/tables/online_decoding.csv`](../results/tables/online_decoding.csv).

| dataset | decoder | output_latency | Baseline (original) | C1 low light | C4 320x240 | C5 10 fps 500 kbps | C6 aging | C7 mask | C1+C5 | C5+C7 | All together | Unfamiliar codecs (6-codec mix) | C5 with H.265 (not in mean) | mean of 10 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UBFC | filter | 10 s (forward filter) | 1.41 | 3.34 | 1.43 | 3.06 | 1.46 | 1.94 | 15.55 | 7.18 | 16.89 | 6.38 | 2.76 | 5.86 |
| UBFC | lag0 | 10 s + 0 s | 1.41 | 3.36 | 1.42 | 3.05 | 1.43 | 1.96 | 15.74 | 7.71 | 17.82 | 6.33 | 2.81 | 6.02 |
| UBFC | lag1 | 10 s + 1 s | 1.34 | 3.26 | 1.35 | 2.95 | 1.38 | 1.89 | 15.69 | 7.61 | 17.91 | 6.28 | 2.72 | 5.97 |
| UBFC | lag10 | 10 s + 10 s | 1.35 | 2.93 | 1.34 | 2.68 | 1.38 | 1.71 | 14.98 | 6.73 | 17.76 | 5.99 | 2.42 | 5.69 |
| UBFC | lag2 | 10 s + 2 s | 1.32 | 3.21 | 1.33 | 2.86 | 1.36 | 1.84 | 15.60 | 7.47 | 17.94 | 6.25 | 2.67 | 5.92 |
| UBFC | lag20 | 10 s + 20 s | 1.36 | 2.86 | 1.35 | 2.65 | 1.39 | 1.71 | 15.10 | 6.54 | 17.29 | 5.61 | 2.51 | 5.59 |
| UBFC | lag5 | 10 s + 5 s | 1.36 | 3.07 | 1.37 | 2.77 | 1.40 | 1.75 | 15.16 | 7.13 | 17.95 | 6.16 | 2.56 | 5.81 |
| UBFC | offline | whole recording (offline) | 1.36 | 2.86 | 1.35 | 2.66 | 1.39 | 1.71 | 15.52 | 6.56 | 17.24 | 5.32 | 2.79 | 5.60 |
| MCD | filter | 10 s (forward filter) | 1.34 | 3.64 | 1.19 | 2.86 | 1.69 | 2.24 | 13.91 | 4.30 | 14.53 | 4.05 | 3.90 | 4.97 |
| MCD | lag0 | 10 s + 0 s | 1.40 | 3.55 | 1.22 | 2.89 | 1.70 | 2.28 | 14.06 | 4.32 | 14.90 | 4.16 | 3.88 | 5.05 |
| MCD | lag1 | 10 s + 1 s | 1.34 | 3.48 | 1.15 | 2.80 | 1.63 | 2.17 | 14.03 | 4.24 | 14.93 | 4.09 | 3.82 | 4.99 |
| MCD | lag10 | 10 s + 10 s | 1.20 | 3.04 | 1.14 | 2.51 | 1.47 | 1.89 | 13.29 | 3.61 | 14.35 | 3.74 | 3.35 | 4.62 |
| MCD | lag2 | 10 s + 2 s | 1.30 | 3.42 | 1.12 | 2.74 | 1.59 | 2.09 | 13.96 | 4.15 | 14.90 | 4.02 | 3.75 | 4.93 |
| MCD | lag20 | 10 s + 20 s | 1.15 | 2.96 | 1.13 | 2.44 | 1.44 | 1.85 | 13.01 | 3.42 | 14.06 | 3.67 | 3.22 | 4.51 |
| MCD | lag5 | 10 s + 5 s | 1.28 | 3.23 | 1.14 | 2.60 | 1.55 | 1.98 | 13.67 | 3.91 | 14.69 | 3.85 | 3.55 | 4.79 |
| MCD | offline | whole recording (offline) | 1.13 | 2.97 | 1.09 | 2.38 | 1.43 | 1.81 | 12.90 | 3.36 | 13.98 | 3.64 | 3.25 | 4.47 |

## End-to-end processing time on a CPU

Four threads, no GPU, fixed-lag decoding with a lag of 5 s. The real-time factor is the wall time divided by the video duration. Source: [`results/tables/realtime_cpu.csv`](../results/tables/realtime_cpu.csv).

| configuration | subject | video_s | wall_s | real_time_factor | cpu_s_per_video_s |
|---|---|---:|---:|---:|---:|
| ChromaPulse with 3 networks | subject1 | 52.86 | 48.07 | 0.91 | 2.24 |
| ChromaPulse with 3 networks | subject3 | 60.95 | 54.67 | 0.90 | 2.17 |
| ChromaPulse with 3 networks | subject5 | 52.26 | 48.52 | 0.93 | 2.26 |
| ChromaPulse with 6 networks | subject1 | 52.86 | 49.55 | 0.94 | 2.34 |
| ChromaPulse with 6 networks | subject3 | 60.95 | 56.76 | 0.93 | 2.28 |
| ChromaPulse with 6 networks | subject5 | 52.26 | 49.93 | 0.96 | 2.37 |
| Initial release (reference) | subject1 | 52.86 | 48.09 | 0.91 | 2.24 |
| Initial release (reference) | subject3 | 60.95 | 54.85 | 0.90 | 2.17 |
| Initial release (reference) | subject5 | 52.26 | 48.59 | 0.93 | 2.26 |

## Size and cost of the networks

Parameters, GFLOPs per forward pass and per second of video, time per forward pass on an NVIDIA H100 and on four threads of an Intel Xeon Platinum 8480+, and CPU seconds per second of video (batch size 1). Source: [`results/tables/compute.csv`](../results/tables/compute.csv).

| model | group | params | gflops_per_forward | gflops_per_s_video | gpu_ms_per_forward | cpu4_ms_per_forward | cpu4_rtf |
|---|---|---:|---:|---:|---:|---:|---:|
| PhysNet | published (toolbox, 30 fps, non-overlapping chunks) | 768577 | 35.12 | 8.23 | 3.03 | 181.72 | 0.04 |
| PhysFormer | published (toolbox, 30 fps, non-overlapping chunks) | 7380865 | 102.45 | 19.21 | 17.43 | 943.68 | 0.18 |
| EfficientPhys | published (toolbox, 30 fps, non-overlapping chunks) | 2163081 | 41.29 | 6.88 | 4.46 | 433.52 | 0.07 |
| TS-CAN | published (toolbox, 30 fps, non-overlapping chunks) | 2228643 | 81.74 | 13.62 | 7.39 | 731.89 | 0.12 |
| DeepPhys | published (toolbox, 30 fps, non-overlapping chunks) | 2228643 | 81.74 | 13.62 | 6.38 | 699.48 | 0.12 |
| RhythmFormer | published (toolbox, 30 fps, non-overlapping chunks) | 3326017 | 77.71 | 14.57 | 10.29 | 1057.61 | 0.20 |
| FactorizePhys | published (toolbox, 30 fps, non-overlapping chunks) | 52168 | 6.00 | 1.12 | 5.04 |  |  |
| iBVPNet | published (toolbox, 30 fps, non-overlapping chunks) | 1426865 | 86.35 | 16.19 | 8.10 | 452.85 | 0.08 |
| PhysMamba | published (toolbox, 30 fps, non-overlapping chunks) | 728769 | 99.24 | 23.26 | 19.67 |  |  |
| Initial-release network | Image networks as network branch (10 Hz, 100-frame chunks, hop 50) | 6217 | 0.46 | 0.09 | 1.83 | 40.39 | 0.01 |
| ChromaPulse network | Image networks as network branch (10 Hz, 100-frame chunks, hop 50) | 6217 | 0.46 | 0.09 | 1.83 | 40.81 | 0.01 |
| Multi-region 3D-CDC | Image networks as network branch (10 Hz, 100-frame chunks, hop 50) | 70154 | 2.80 | 0.56 | 2.51 | 27.00 | 0.01 |
| PhysNet | Image networks as network branch (10 Hz, 100-frame chunks, hop 50) | 768577 | 27.44 | 5.49 | 1.96 | 137.72 | 0.03 |
| PhysFormer | Image networks as network branch (10 Hz, 100-frame chunks, hop 50) | 7380865 | 81.66 | 16.33 | 15.02 | 708.53 | 0.14 |
| EfficientPhys | Image networks as network branch (10 Hz, 100-frame chunks, hop 50) | 2163081 | 22.94 | 4.59 | 2.16 | 224.75 | 0.04 |
| RhythmFormer | Image networks as network branch (10 Hz, 100-frame chunks, hop 50) | 3326017 | 18.43 | 3.69 | 10.04 | 233.82 | 0.05 |
| RegionTCN | colour traces (32 patches x 6 feats, 29.9 Hz, 256-frame windows, hop 128) | 114290 | 0.22 | 0.05 | 1.43 | 3.92 | 0.00 |
| BeatFormer adaptation | colour traces (32 patches x 6 feats, 29.9 Hz, 256-frame windows, hop 128) | 12221 | 0.33 | 0.08 | 21.39 | 263.16 | 0.06 |
| HR-regression CNN | colour traces (32 patches x 6 feats, 29.9 Hz, 256-frame windows, hop 128) | 142401 | 0.07 | 0.02 | 0.53 | 0.97 | 0.00 |

## Configuration choice on the validation subjects

MAE on the 90 MCD-rPPG validation subjects (one recording each, first 30 s) on the ten tests of the configuration rule. Source: [`results/tables/configuration_choice_validation.csv`](../results/tables/configuration_choice_validation.csv).

| configuration | output | Baseline (original) | C1 low light | C4 320x240 | C5 10 fps 500 kbps | C6 aging | C7 mask | C1+C5 | C5+C7 | All together | C5 with H.265 | mean of 10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ChromaPulse with 3 networks | full system | 2.30 | 4.97 | 2.30 | 4.57 | 2.47 | 2.96 | 12.37 | 5.18 | 13.80 | 6.77 | 5.77 |
| ChromaPulse with 3 networks | networks alone | 2.06 | 6.60 | 2.00 | 4.88 | 2.23 | 3.59 | 14.90 | 6.53 | 15.70 | 7.30 | 6.58 |
| ChromaPulse with 6 networks | full system | 2.30 | 4.91 | 2.29 | 4.11 | 2.43 | 2.74 | 13.55 | 5.05 | 13.51 | 6.07 | 5.70 |
| ChromaPulse with 6 networks | networks alone | 2.06 | 6.67 | 1.99 | 4.69 | 2.22 | 3.42 | 15.18 | 6.08 | 15.36 | 7.13 | 6.48 |
| Initial release (reference) | full system | 2.35 | 4.49 | 2.31 | 3.48 | 2.44 | 2.83 | 14.49 | 4.84 | 13.66 | 5.76 | 5.67 |
| Initial release (reference) | networks alone | 2.08 | 6.56 | 1.96 | 4.55 | 2.17 | 2.98 | 15.99 | 5.98 | 15.26 | 7.15 | 6.47 |

## Validation error and test error of the trained networks

Networks alone: mean MAE over the ten tests of the configuration rule on the validation subjects, on UBFC-rPPG and on the MCD-rPPG test subjects. Source: [`results/tables/validation_vs_test_networks.csv`](../results/tables/validation_vs_test_networks.csv).

| model | mcdval networks alone | ubfc networks alone | mcd networks alone |
|---|---:|---:|---:|
| ChromaPulse with 3 networks | 6.58 | 6.26 | 5.55 |
| ChromaPulse with 6 networks | 6.48 | 5.91 | 5.48 |
| Multi-region 3D-CDC | 7.25 | 9.97 | 6.16 |
| PhysNet | 6.86 | 11.93 | 5.81 |
| PhysFormer | 6.58 | 9.19 | 5.53 |
| EfficientPhys | 8.68 | 7.22 | 7.95 |
| RhythmFormer | 5.78 | 6.17 | 4.83 |
| RegionTCN | 9.19 | 8.73 | 7.79 |
| BeatFormer adaptation | 14.22 | 17.07 | 12.24 |
| HR-regression CNN | 12.38 | 21.56 | 12.50 |

## Rank correlation between validation and test error

Spearman correlation across network types with a 95 % bootstrap interval. Source: [`results/tables/validation_vs_test_rank_correlation.csv`](../results/tables/validation_vs_test_rank_correlation.csv).

| x | y | models | spearman | ci_lo | ci_hi |
|---|---|---:|---:|---:|---:|
| mcdval networks alone | ubfc networks alone | 10 | 0.75 | 0.17 | 0.96 |
| mcdval networks alone | mcd networks alone | 10 | 0.98 | 0.80 | 1 |
| mcd networks alone | ubfc networks alone | 10 | 0.75 | 0.07 | 0.98 |

## Error against coverage

Mean MAE over the ten tests when only the given share of windows with the highest signal quality is kept. Source: [`results/tables/error_vs_coverage.csv`](../results/tables/error_vs_coverage.csv).

| dataset | windows_kept_pct | mean of 10 |
|---|---:|---:|
| UBFC | 100 | 5.61 |
| UBFC | 95 | 5.23 |
| UBFC | 90 | 4.93 |
| UBFC | 80 | 4.47 |
| UBFC | 70 | 4.07 |
| UBFC | 60 | 3.82 |
| UBFC | 50 | 3.65 |
| MCD | 100 | 4.51 |
| MCD | 95 | 4.12 |
| MCD | 90 | 3.88 |
| MCD | 80 | 3.58 |
| MCD | 70 | 3.37 |
| MCD | 60 | 3.22 |
| MCD | 50 | 3.08 |

## Failure analysis on the three hardest tests

MAE, bias, share of windows within 5 bpm, share of windows locked to half or double the true rate, and bias by band of the true HR. Source: [`results/tables/failure_analysis.csv`](../results/tables/failure_analysis.csv).

| model | dataset | test | windows | MAE | bias | within5_pct | half_rate_pct | double_rate_pct | bias true HR 40-70 | bias true HR 70-85 | bias true HR 85-100 | bias true HR 100-200 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ChromaPulse | UBFC | All together | 2324 | 17.17 | -11.60 | 22.63 | 2.97 | 0 | 13.17 | -1.32 | -7.58 | -21.38 |
| ChromaPulse | UBFC | C1+C5 | 2386 | 15.37 | -8.52 | 33.49 | 0.92 | 0 | 22.19 | 6.19 | -1.35 | -22.50 |
| ChromaPulse | UBFC | C5+C7 | 2386 | 6.50 | -4.98 | 75.10 | 0 | 0 | 0.38 | 0.49 | -0.55 | -10.35 |
| ChromaPulse | MCD | All together | 9000 | 13.81 | 3.58 | 25.34 | 0.32 | 0.03 | 19.69 | 5.88 | -7.17 | -25.38 |
| ChromaPulse | MCD | C1+C5 | 9000 | 12.69 | 4.21 | 30.28 | 0.04 | 0.08 | 17.95 | 6.27 | -4.53 | -22.24 |
| ChromaPulse | MCD | C5+C7 | 9000 | 3.26 | -0.37 | 83.69 | 0.02 | 0.03 | 1.90 | 0.86 | -1.33 | -10.63 |
| ChromaPulse with 6 networks (chosen) | UBFC | All together | 2324 | 17.17 | -11.60 | 22.63 | 2.97 | 0 | 13.17 | -1.32 | -7.58 | -21.38 |
| ChromaPulse with 6 networks (chosen) | UBFC | C1+C5 | 2386 | 15.37 | -8.52 | 33.49 | 0.92 | 0 | 22.19 | 6.19 | -1.35 | -22.50 |
| ChromaPulse with 6 networks (chosen) | UBFC | C5+C7 | 2386 | 6.50 | -4.98 | 75.10 | 0 | 0 | 0.38 | 0.49 | -0.55 | -10.35 |
| ChromaPulse with 6 networks (chosen) | MCD | All together | 9000 | 13.81 | 3.58 | 25.34 | 0.32 | 0.03 | 19.69 | 5.88 | -7.17 | -25.38 |
| ChromaPulse with 6 networks (chosen) | MCD | C1+C5 | 9000 | 12.69 | 4.21 | 30.28 | 0.04 | 0.08 | 17.95 | 6.27 | -4.53 | -22.24 |
| ChromaPulse with 6 networks (chosen) | MCD | C5+C7 | 9000 | 3.26 | -0.37 | 83.69 | 0.02 | 0.03 | 1.90 | 0.86 | -1.33 | -10.63 |
| ChromaPulse with 3 networks | UBFC | All together | 2324 | 19.55 | -15.29 | 20.87 | 3.83 | 0 | 10.00 | -3.30 | -10.36 | -26.23 |
| ChromaPulse with 3 networks | UBFC | C1+C5 | 2386 | 16.57 | -11.99 | 30.93 | 0.71 | 0 | 9.72 | 5.86 | -2.51 | -26.83 |
| ChromaPulse with 3 networks | UBFC | C5+C7 | 2386 | 7.28 | -5.95 | 72.51 | 0 | 0 | -0.39 | -0.47 | -0.54 | -12.03 |
| ChromaPulse with 3 networks | MCD | All together | 9000 | 13.61 | 2.06 | 25.96 | 0.32 | 0.02 | 18.40 | 4.20 | -9.00 | -25.82 |
| ChromaPulse with 3 networks | MCD | C1+C5 | 9000 | 11.45 | 1.92 | 33.43 | 0.03 | 0.06 | 14.07 | 4.36 | -6.19 | -23.20 |
| ChromaPulse with 3 networks | MCD | C5+C7 | 9000 | 3.58 | -0.88 | 82.10 | 0.04 | 0.01 | 1.72 | 0.47 | -1.65 | -13.37 |
| Initial release (reference) | UBFC | All together | 2324 | 17.11 | -11.64 | 24.35 | 1.89 | 0 | 12.23 | -0.85 | -6.83 | -21.94 |
| Initial release (reference) | UBFC | C1+C5 | 2386 | 15.15 | -7.81 | 32.94 | 1.17 | 0 | 22.95 | 7.35 | -0.67 | -21.91 |
| Initial release (reference) | UBFC | C5+C7 | 2386 | 6.73 | -5.11 | 74.48 | 0 | 0 | 0.37 | 0.01 | -0.59 | -10.48 |
| Initial release (reference) | MCD | All together | 9000 | 13.27 | 4.35 | 27.79 | 0 | 0.04 | 19.95 | 6.79 | -6.60 | -22.89 |
| Initial release (reference) | MCD | C1+C5 | 9000 | 13.84 | 6.96 | 27.54 | 0.04 | 0.16 | 20.42 | 9.63 | -2.03 | -20.74 |
| Initial release (reference) | MCD | C5+C7 | 9000 | 3.33 | -1.17 | 84.03 | 0.04 | 0 | 1.18 | 0.39 | -2.01 | -13.68 |
| RegionTCN (3 seeds), Viterbi decoded | UBFC | All together | 2354 | 19.67 | -13.21 | 18.90 | 0.72 | 0 | 8.35 | 7.10 | -5.36 | -27.75 |
| RegionTCN (3 seeds), Viterbi decoded | UBFC | C1+C5 | 2384 | 20.51 | -16.36 | 14.81 | 2.10 | 0 | 12.55 | 3.58 | -11.18 | -30.04 |
| RegionTCN (3 seeds), Viterbi decoded | UBFC | C5+C7 | 2384 | 8.12 | -5.97 | 69.38 | 0.84 | 0 | 0.43 | 0.40 | -1.83 | -11.56 |
| RegionTCN (3 seeds), Viterbi decoded | MCD | All together | 9000 | 14.35 | 2.65 | 21.79 | 0.12 | 0.13 | 19.85 | 4.88 | -8.64 | -27.67 |
| RegionTCN (3 seeds), Viterbi decoded | MCD | C1+C5 | 8997 | 13.47 | -5.20 | 26.71 | 0.58 | 0 | 9.72 | -1.22 | -17.01 | -34.96 |
| RegionTCN (3 seeds), Viterbi decoded | MCD | C5+C7 | 8650 | 5.48 | -1.98 | 73.93 | 0.53 | 0.35 | 2.98 | -0.29 | -4.75 | -18.35 |
| RegionTCN (3 seeds), window peak | UBFC | All together | 2202 | 19.90 | -9.20 | 16.03 | 1.18 | 0.23 | 28.72 | 10.78 | -3.99 | -23.97 |
| RegionTCN (3 seeds), window peak | UBFC | C1+C5 | 2384 | 21.87 | -14.50 | 16.19 | 4.28 | 0.38 | 20.53 | 4.82 | -9.33 | -29.06 |
| RegionTCN (3 seeds), window peak | UBFC | C5+C7 | 2384 | 10.72 | -7.63 | 60.49 | 2.06 | 0 | 1.12 | 0.83 | -2.85 | -14.59 |
| RegionTCN (3 seeds), window peak | MCD | All together | 9000 | 16.48 | 5.26 | 20 | 0.31 | 0.49 | 20.99 | 8.06 | -6.10 | -22.85 |
| RegionTCN (3 seeds), window peak | MCD | C1+C5 | 8979 | 15.21 | -3.10 | 24.47 | 1.10 | 0.06 | 11.95 | 0.28 | -14.39 | -32.26 |
| RegionTCN (3 seeds), window peak | MCD | C5+C7 | 8624 | 7.36 | -1.47 | 66.94 | 0.38 | 0.17 | 4.78 | 0.39 | -5.47 | -18.98 |
| BeatFormer adaptation (3 seeds), Viterbi decoded | UBFC | All together | 2354 | 54.25 | -54.25 | 0 | 32.12 | 0 | -20.28 | -35.57 | -48.29 | -69.23 |
| BeatFormer adaptation (3 seeds), Viterbi decoded | UBFC | C1+C5 | 2384 | 54.62 | -54.62 | 0 | 31.88 | 0 | -19.58 | -35.48 | -48.57 | -69.74 |
| BeatFormer adaptation (3 seeds), Viterbi decoded | UBFC | C5+C7 | 2384 | 49.88 | -49.18 | 4.78 | 25.21 | 0 | -12.19 | -25.55 | -40.20 | -67.80 |
| BeatFormer adaptation (3 seeds), Viterbi decoded | MCD | All together | 9000 | 35.75 | -35.60 | 1.34 | 36.32 | 0 | -19.11 | -33.48 | -46.41 | -64.61 |
| BeatFormer adaptation (3 seeds), Viterbi decoded | MCD | C1+C5 | 8997 | 35.70 | -35.47 | 0.99 | 35.93 | 0 | -18.71 | -32.58 | -47.54 | -65.17 |
| BeatFormer adaptation (3 seeds), Viterbi decoded | MCD | C5+C7 | 8650 | 29.98 | -29.39 | 19.42 | 30.20 | 0 | -11.45 | -26.22 | -42.81 | -61.48 |
| BeatFormer adaptation (3 seeds), window peak | UBFC | All together | 2202 | 23.39 | -13.83 | 13.08 | 5.04 | 0.32 | 19.40 | 7.40 | -7.18 | -29.34 |
| BeatFormer adaptation (3 seeds), window peak | UBFC | C1+C5 | 2384 | 24.98 | -15.81 | 9.69 | 6.12 | 0.17 | 16.54 | 8.68 | -10.27 | -31.50 |
| BeatFormer adaptation (3 seeds), window peak | UBFC | C5+C7 | 2384 | 24.93 | -19.07 | 16.61 | 7.97 | 0.42 | 14.63 | 1.23 | -13.29 | -34.08 |
| BeatFormer adaptation (3 seeds), window peak | MCD | All together | 9000 | 18.76 | 1.99 | 18.14 | 1.56 | 0.88 | 18.94 | 4.68 | -9.78 | -28.23 |
| BeatFormer adaptation (3 seeds), window peak | MCD | C1+C5 | 8979 | 17.82 | -1.25 | 19.55 | 1.46 | 0.43 | 14.62 | 1.28 | -11.99 | -30.80 |
| BeatFormer adaptation (3 seeds), window peak | MCD | C5+C7 | 8624 | 13.88 | -1.34 | 38.94 | 1.08 | 0.34 | 10.00 | 1.41 | -9.74 | -25.88 |
| Multi-region 3D-CDC (3 seeds) | UBFC | All together | 2166 | 24.47 | -19.81 | 13.99 | 6.19 | 0 | 17.14 | -2.17 | -12.13 | -34.64 |
| Multi-region 3D-CDC (3 seeds) | UBFC | C1+C5 | 2386 | 23.69 | -20.94 | 23.26 | 8.63 | 0 | 7.71 | -3.03 | -12.22 | -36.45 |
| Multi-region 3D-CDC (3 seeds) | UBFC | C5+C7 | 2386 | 10.71 | -7.98 | 62.57 | 2.85 | 0.17 | 2.96 | 1.57 | -2.88 | -15.82 |
| Multi-region 3D-CDC (3 seeds) | MCD | All together | 8957 | 15.88 | 3.83 | 21.75 | 0.41 | 0.65 | 20.32 | 5.67 | -7.66 | -21.57 |
| Multi-region 3D-CDC (3 seeds) | MCD | C1+C5 | 9000 | 15.30 | 2.85 | 25 | 0.41 | 0.28 | 17.31 | 4.99 | -7.08 | -22.63 |
| Multi-region 3D-CDC (3 seeds) | MCD | C5+C7 | 8990 | 5.12 | 0.04 | 78.00 | 0.11 | 0.08 | 3.95 | 1.43 | -2.24 | -12.13 |
| Multi-region 3D-CDC (3 seeds) in ChromaPulse pipeline | UBFC | All together | 2324 | 36.44 | -33.89 | 9.25 | 10.50 | 0 | 4.99 | -9.63 | -29.66 | -49.98 |
| Multi-region 3D-CDC (3 seeds) in ChromaPulse pipeline | UBFC | C1+C5 | 2386 | 35.79 | -34.94 | 20.66 | 8.34 | 0 | -0.91 | -11.14 | -19.79 | -57.31 |
| Multi-region 3D-CDC (3 seeds) in ChromaPulse pipeline | UBFC | C5+C7 | 2386 | 14.36 | -12.68 | 65.34 | 4.36 | 0 | -3.07 | -3.67 | -5.20 | -21.78 |
| Multi-region 3D-CDC (3 seeds) in ChromaPulse pipeline | MCD | All together | 9000 | 19.98 | -6.61 | 17.70 | 8.61 | 0.36 | 9.25 | -3.81 | -17.51 | -36.61 |
| Multi-region 3D-CDC (3 seeds) in ChromaPulse pipeline | MCD | C1+C5 | 9000 | 19.14 | -8.56 | 24.49 | 11.17 | 0.11 | 8.57 | -8.56 | -17.13 | -36.67 |
| Multi-region 3D-CDC (3 seeds) in ChromaPulse pipeline | MCD | C5+C7 | 9000 | 4.32 | -2.17 | 84.06 | 0.73 | 0 | 1.18 | -0.10 | -2.77 | -21.13 |
| HR-regression CNN (3 seeds) | UBFC | All together | 2202 | 15.62 | -7.67 | 21.34 | 0 | 0 | 27.85 | 11.22 | -0.90 | -22.93 |
| HR-regression CNN (3 seeds) | UBFC | C1+C5 | 2384 | 21.71 | -18.01 | 10.99 | 0 | 0 | 17.34 | 1.61 | -11.50 | -33.62 |
| HR-regression CNN (3 seeds) | UBFC | C5+C7 | 2384 | 24.13 | -21.63 | 10.99 | 0.67 | 0 | 13.54 | -2.70 | -14.34 | -37.58 |
| HR-regression CNN (3 seeds) | MCD | All together | 9000 | 14.91 | 9.81 | 20.04 | 0 | 0 | 26.47 | 12.58 | -1.55 | -21.14 |
| HR-regression CNN (3 seeds) | MCD | C1+C5 | 8979 | 11.60 | -0.85 | 24.18 | 0 | 0 | 14.94 | 2.17 | -12.18 | -30.62 |
| HR-regression CNN (3 seeds) | MCD | C5+C7 | 8624 | 11.67 | -0.54 | 26.21 | 0.02 | 0 | 15.13 | 2.25 | -11.68 | -30.91 |
| ICA pipeline | UBFC | All together | 2202 | 27.30 | -16.62 | 9.81 | 9.08 | 0.23 | 14.00 | 2.09 | -8.96 | -31.78 |
| ICA pipeline | UBFC | C1+C5 | 2384 | 29.63 | -24.89 | 9.56 | 15.02 | 0.08 | 5.20 | -5.45 | -18.13 | -39.72 |
| ICA pipeline | UBFC | C5+C7 | 2384 | 28.26 | -23.68 | 17.74 | 14.35 | 0.13 | 5.45 | -3.89 | -18.12 | -37.62 |
| ICA pipeline | MCD | All together | 9000 | 20.95 | -1.64 | 16.53 | 2.07 | 1.60 | 15.57 | 0.30 | -12.35 | -32.56 |
| ICA pipeline | MCD | C1+C5 | 8979 | 19.02 | -10.63 | 17.79 | 2.91 | 0.46 | 4.23 | -7.35 | -20.97 | -41.79 |
| ICA pipeline | MCD | C5+C7 | 8624 | 17.18 | -7.29 | 31.19 | 2.55 | 0.83 | 4.88 | -3.86 | -16.48 | -35.54 |
| Hybrid region pipeline | UBFC | All together | 1958 | 23.46 | -9.33 | 15.73 | 3.83 | 0.36 | 23.18 | 11.56 | -3.64 | -24.99 |
| Hybrid region pipeline | UBFC | C1+C5 | 2386 | 24.75 | -13.75 | 11.53 | 3.94 | 0.63 | 23.86 | 5.29 | -5.22 | -30.97 |
| Hybrid region pipeline | UBFC | C5+C7 | 2386 | 18.73 | -9.37 | 34.16 | 3.27 | 0.13 | 7.82 | 5.12 | -1.29 | -21.59 |
| Hybrid region pipeline | MCD | All together | 8928 | 18.31 | 2.72 | 18.59 | 0.81 | 1.09 | 17.86 | 6.01 | -7.88 | -27.85 |
| Hybrid region pipeline | MCD | C1+C5 | 8955 | 16.41 | -1.30 | 21.27 | 0.85 | 0.69 | 13.55 | 1.86 | -12.02 | -31.36 |
| Hybrid region pipeline | MCD | C5+C7 | 9000 | 16.99 | 4.34 | 31.69 | 0.56 | 1.48 | 15.77 | 7.56 | -3.43 | -23.39 |

## MCD-rPPG test subjects by age band and sex

Window MAE per test for each group of subjects. Source: [`results/tables/mcd_age_sex.csv`](../results/tables/mcd_age_sex.csv).

| model | group | people | Baseline (original) | C1 low light | C4 320x240 | C5 10 fps 500 kbps | C6 aging | C7 mask | C1+C5 | C5+C7 | All together | Unfamiliar codecs (6-codec mix) | mean of 10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ChromaPulse | age 18-25 | 76 | 1.58 | 3.22 | 1.53 | 2.71 | 1.82 | 2.15 | 12.56 | 3.63 | 13.33 | 3.74 | 4.63 |
| ChromaPulse | age 26-35 | 3 | 0.94 | 1.61 | 0.89 | 1.49 | 1.21 | 1.07 | 18.06 | 1.40 | 10.22 | 1.70 | 3.86 |
| ChromaPulse | age 36-50 | 5 | 0.51 | 0.93 | 0.45 | 0.83 | 0.59 | 0.58 | 8.44 | 1.27 | 11.90 | 1.16 | 2.67 |
| ChromaPulse | age >60 | 6 | 0.58 | 1.13 | 0.54 | 0.78 | 0.66 | 0.63 | 15.11 | 1.12 | 23.23 | 4.75 | 4.85 |
| ChromaPulse | sex F | 58 | 1.66 | 3.56 | 1.58 | 2.68 | 1.94 | 2.29 | 12.47 | 3.31 | 14.11 | 4.00 | 4.76 |
| ChromaPulse | sex M | 32 | 1.01 | 1.71 | 1.04 | 2.01 | 1.12 | 1.26 | 13.07 | 3.16 | 13.25 | 2.85 | 4.05 |
| RegionTCN (3 seeds), Viterbi decoded | age 18-25 | 76 | 1.94 | 12.13 | 1.73 | 4.71 | 1.97 | 3.18 | 13.78 | 5.56 | 14.16 | 5.84 | 6.50 |
| RegionTCN (3 seeds), Viterbi decoded | age 26-35 | 3 | 0.79 | 10.89 | 0.84 | 4.96 | 0.76 | 1.24 | 10.89 | 3.79 | 8.67 | 3.12 | 4.60 |
| RegionTCN (3 seeds), Viterbi decoded | age 36-50 | 5 | 0.55 | 4.53 | 0.48 | 1.15 | 0.74 | 0.85 | 10.50 | 1.84 | 11.19 | 3.08 | 3.49 |
| RegionTCN (3 seeds), Viterbi decoded | age >60 | 6 | 0.63 | 15.75 | 0.62 | 2.15 | 0.73 | 0.86 | 13.36 | 8.46 | 22.27 | 2.32 | 6.71 |
| RegionTCN (3 seeds), Viterbi decoded | sex F | 58 | 2.20 | 12.54 | 1.96 | 4.69 | 2.20 | 3.62 | 13.79 | 5.81 | 14.72 | 6.15 | 6.77 |
| RegionTCN (3 seeds), Viterbi decoded | sex M | 32 | 0.91 | 10.78 | 0.83 | 3.73 | 1.03 | 1.46 | 12.90 | 4.90 | 13.69 | 3.94 | 5.42 |
| RegionTCN (3 seeds), window peak | age 18-25 | 76 | 2.17 | 15.54 | 2.18 | 5.98 | 2.85 | 4.10 | 15.41 | 7.46 | 16.25 | 8.46 | 8.04 |
| RegionTCN (3 seeds), window peak | age 26-35 | 3 | 0.84 | 14.48 | 0.96 | 4.74 | 2.16 | 1.93 | 12.13 | 6.37 | 13.60 | 6.14 | 6.34 |
| RegionTCN (3 seeds), window peak | age 36-50 | 5 | 0.90 | 11.97 | 0.64 | 2.23 | 1.06 | 2.33 | 12.55 | 4.11 | 14.10 | 5.36 | 5.52 |
| RegionTCN (3 seeds), window peak | age >60 | 6 | 0.92 | 22.56 | 1.11 | 4.22 | 2.45 | 2.30 | 16.36 | 9.23 | 22.88 | 6.76 | 8.88 |
| RegionTCN (3 seeds), window peak | sex F | 58 | 2.54 | 16.19 | 2.54 | 6.09 | 3.25 | 4.50 | 15.94 | 7.39 | 16.46 | 9.20 | 8.41 |
| RegionTCN (3 seeds), window peak | sex M | 32 | 0.94 | 15.03 | 0.97 | 4.75 | 1.71 | 2.63 | 13.88 | 7.30 | 16.52 | 6.11 | 6.98 |
| BeatFormer adaptation (3 seeds), Viterbi decoded | age 18-25 | 76 | 10.90 | 34.70 | 10.86 | 25.04 | 17.18 | 21.63 | 37.25 | 31.48 | 37.27 | 26.97 | 25.33 |
| BeatFormer adaptation (3 seeds), Viterbi decoded | age 26-35 | 3 | 2.04 | 24.42 | 1.93 | 16.64 | 1.70 | 10.89 | 31.63 | 27.35 | 30.21 | 20.85 | 16.77 |
| BeatFormer adaptation (3 seeds), Viterbi decoded | age 36-50 | 5 | 1.29 | 32.46 | 0.98 | 22.66 | 1.48 | 12.96 | 34.03 | 27.46 | 34.82 | 20.74 | 18.89 |
| BeatFormer adaptation (3 seeds), Viterbi decoded | age >60 | 6 | 1.09 | 18.12 | 1.13 | 5.16 | 1.14 | 6.43 | 19.42 | 12.69 | 20.04 | 12.87 | 9.81 |
| BeatFormer adaptation (3 seeds), Viterbi decoded | sex F | 58 | 11.96 | 34.06 | 13.08 | 25.31 | 16.97 | 23.23 | 36.76 | 30.94 | 36.43 | 27.63 | 25.64 |
| BeatFormer adaptation (3 seeds), Viterbi decoded | sex M | 32 | 4.81 | 31.43 | 2.63 | 19.65 | 10.65 | 13.96 | 33.77 | 28.26 | 34.53 | 21.60 | 20.13 |
| BeatFormer adaptation (3 seeds), window peak | age 18-25 | 76 | 6.71 | 17.19 | 5.92 | 11.61 | 8.03 | 10.41 | 17.99 | 14.15 | 18.75 | 12.77 | 12.35 |
| BeatFormer adaptation (3 seeds), window peak | age 26-35 | 3 | 3.53 | 12.85 | 3.27 | 9.86 | 3.82 | 7.18 | 14.91 | 11.89 | 17.62 | 8.36 | 9.33 |
| BeatFormer adaptation (3 seeds), window peak | age 36-50 | 5 | 3.52 | 14.47 | 2.99 | 8.80 | 4.33 | 6.43 | 16.00 | 12.92 | 14.67 | 9.47 | 9.36 |
| BeatFormer adaptation (3 seeds), window peak | age >60 | 6 | 5.28 | 18.76 | 4.73 | 8.25 | 5.50 | 8.89 | 18.64 | 12.05 | 22.76 | 12.06 | 11.69 |
| BeatFormer adaptation (3 seeds), window peak | sex F | 58 | 7.51 | 17.53 | 6.73 | 11.89 | 8.55 | 11.03 | 18.15 | 14.35 | 19.16 | 13.18 | 12.81 |
| BeatFormer adaptation (3 seeds), window peak | sex M | 32 | 4.19 | 16.05 | 3.51 | 9.89 | 5.63 | 8.15 | 17.23 | 13.04 | 18.02 | 10.97 | 10.67 |
| Multi-region 3D-CDC (3 seeds) | age 18-25 | 76 | 1.66 | 8.05 | 1.69 | 3.99 | 2.03 | 2.97 | 15.50 | 5.20 | 15.68 | 5.70 | 6.25 |
| Multi-region 3D-CDC (3 seeds) | age 26-35 | 3 | 1.35 | 7.36 | 0.86 | 3.18 | 1.46 | 1.80 | 13.65 | 3.88 | 11.45 | 3.12 | 4.81 |
| Multi-region 3D-CDC (3 seeds) | age 36-50 | 5 | 0.51 | 5.07 | 0.50 | 1.47 | 0.82 | 0.94 | 13.28 | 3.98 | 14.24 | 3.39 | 4.42 |
| Multi-region 3D-CDC (3 seeds) | age >60 | 6 | 2.27 | 9.83 | 3.17 | 4.67 | 3.60 | 2.51 | 15.30 | 5.62 | 21.90 | 8.80 | 7.77 |
| Multi-region 3D-CDC (3 seeds) | sex F | 58 | 1.97 | 8.49 | 2.07 | 4.33 | 2.42 | 3.17 | 15.19 | 5.42 | 15.97 | 6.29 | 6.53 |
| Multi-region 3D-CDC (3 seeds) | sex M | 32 | 0.99 | 7.06 | 1.02 | 3.03 | 1.37 | 2.09 | 15.50 | 4.57 | 15.71 | 4.61 | 5.60 |
| Multi-region 3D-CDC (3 seeds) in ChromaPulse pipeline | age 18-25 | 76 | 2.02 | 5.82 | 2.04 | 3.88 | 2.68 | 3.46 | 19.48 | 4.91 | 20.21 | 4.50 | 6.90 |
| Multi-region 3D-CDC (3 seeds) in ChromaPulse pipeline | age 26-35 | 3 | 1.29 | 6.15 | 0.90 | 1.49 | 1.18 | 1.00 | 26.67 | 1.77 | 6.87 | 1.77 | 4.91 |
| Multi-region 3D-CDC (3 seeds) in ChromaPulse pipeline | age 36-50 | 5 | 0.48 | 1.13 | 0.45 | 0.70 | 0.58 | 0.53 | 13.07 | 1.05 | 18.17 | 1.03 | 3.72 |
| Multi-region 3D-CDC (3 seeds) in ChromaPulse pipeline | age >60 | 6 | 0.58 | 4.34 | 0.61 | 3.49 | 0.68 | 0.69 | 16.17 | 0.83 | 25.13 | 4.20 | 5.67 |
| Multi-region 3D-CDC (3 seeds) in ChromaPulse pipeline | sex F | 58 | 2.22 | 6.53 | 2.23 | 4.43 | 2.89 | 3.38 | 18.79 | 4.24 | 20.87 | 4.35 | 6.99 |
| Multi-region 3D-CDC (3 seeds) in ChromaPulse pipeline | sex M | 32 | 1.08 | 3.54 | 1.07 | 2.10 | 1.45 | 2.38 | 19.77 | 4.45 | 18.37 | 3.92 | 5.81 |
| HR-regression CNN (3 seeds) | age 18-25 | 76 | 11.98 | 14.32 | 12.76 | 12.01 | 11.89 | 12.14 | 11.86 | 11.88 | 14.15 | 11.67 | 12.47 |
| HR-regression CNN (3 seeds) | age 26-35 | 3 | 7.31 | 16.39 | 7.79 | 5.17 | 7.27 | 10.22 | 5.62 | 7.44 | 15.86 | 7.19 | 9.03 |
| HR-regression CNN (3 seeds) | age 36-50 | 5 | 7.33 | 11.97 | 7.62 | 6.18 | 6.35 | 6.13 | 6.83 | 4.44 | 12.60 | 6.91 | 7.64 |
| HR-regression CNN (3 seeds) | age >60 | 6 | 19.29 | 27.25 | 19.70 | 11.60 | 16.70 | 20.63 | 15.36 | 17.07 | 26.01 | 14.75 | 18.84 |
| HR-regression CNN (3 seeds) | sex F | 58 | 11.89 | 14.78 | 12.62 | 11.35 | 11.55 | 11.72 | 11.58 | 11.34 | 14.64 | 11.17 | 12.26 |
| HR-regression CNN (3 seeds) | sex M | 32 | 12.34 | 15.74 | 13.04 | 11.57 | 12.12 | 13.23 | 11.65 | 12.25 | 15.39 | 11.98 | 12.93 |
| ICA pipeline | age 18-25 | 76 | 10.22 | 21.29 | 9.57 | 16.01 | 12.21 | 15.66 | 19.99 | 17.69 | 21.63 | 21.78 | 16.61 |
| ICA pipeline | age 26-35 | 3 | 5.51 | 18.06 | 4.52 | 13.58 | 7.32 | 11.00 | 14.21 | 15.19 | 15.01 | 19.04 | 12.34 |
| ICA pipeline | age 36-50 | 5 | 8.20 | 18.85 | 4.39 | 14.93 | 9.78 | 13.69 | 15.97 | 16.23 | 17.71 | 26.83 | 14.66 |
| ICA pipeline | age >60 | 6 | 3.96 | 20.72 | 4.50 | 8.94 | 8.19 | 10.94 | 11.78 | 12.03 | 17.98 | 18.76 | 11.78 |
| ICA pipeline | sex F | 58 | 11.08 | 21.65 | 10.27 | 16.32 | 12.75 | 15.98 | 19.55 | 17.60 | 21.30 | 23.11 | 16.96 |
| ICA pipeline | sex M | 32 | 6.74 | 19.85 | 6.06 | 13.74 | 9.64 | 13.58 | 18.07 | 16.44 | 20.30 | 19.33 | 14.37 |
| Hybrid region pipeline | age 18-25 | 76 | 16.62 | 22.58 | 14.12 | 16.06 | 12.94 | 14.86 | 16.95 | 17.26 | 18.50 | 23.89 | 17.38 |
| Hybrid region pipeline | age 26-35 | 3 | 29.39 | 22.54 | 16.09 | 14.60 | 10.09 | 12.35 | 14.09 | 16.69 | 16.88 | 31.94 | 18.47 |
| Hybrid region pipeline | age 36-50 | 5 | 9.70 | 20.34 | 9.64 | 12.29 | 9.39 | 10.32 | 11.48 | 12.71 | 15.31 | 21.36 | 13.25 |
| Hybrid region pipeline | age >60 | 6 | 18.48 | 33.91 | 17.99 | 17.19 | 17.55 | 20.41 | 14.87 | 17.18 | 19.17 | 18.77 | 19.55 |
| Hybrid region pipeline | sex F | 58 | 15.98 | 22.84 | 14.14 | 16.35 | 13.25 | 14.60 | 16.57 | 17.49 | 18.63 | 23.56 | 17.34 |
| Hybrid region pipeline | sex M | 32 | 18.23 | 23.88 | 14.28 | 15.04 | 12.43 | 15.44 | 16.12 | 16.07 | 17.75 | 23.88 | 17.31 |

## Video-level MAE (rPPG-Toolbox protocol)

One HR per video against the dominant frequency of the whole reference recording. For ChromaPulse and the initial release the video HR is the median of the HR track. Source: [`results/tables/video_level_mae.csv`](../results/tables/video_level_mae.csv).

| dataset | model | All together | Baseline (original) | C1 low light | C1+C5 | C4 320x240 | C5 10 fps 500 kbps | C5 with H.265 | C5+C7 | C6 aging | C7 mask | Unfamiliar codecs (6-codec mix) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MCD | CHROM | 17.02 | 6.03 | 13.13 | 15.66 | 6.04 | 26.43 | 35.29 | 30.37 | 5.87 | 11.81 | 20.95 |
| MCD | ChromaPulse (median of its HR track) | 13.19 | 1.66 | 2.71 | 11.97 | 1.74 | 2.27 | 2.93 | 2.94 | 1.89 | 2.10 | 3.30 |
| MCD | DeepPhys | 26.25 | 21.00 | 19.77 | 35.84 | 20.69 | 17.11 | 16.14 | 21.38 | 12.55 | 19.30 | 25.47 |
| MCD | EfficientPhys | 21.61 | 12.02 | 13.14 | 34.53 | 12.19 | 7.50 | 11.40 | 15.43 | 2.59 | 9.43 | 12.92 |
| MCD | FactorizePhys | 22.95 | 2.35 | 11.37 | 19.65 | 2.27 | 31.22 | 28.17 | 41.84 | 2.24 | 5.65 | 20.33 |
| MCD | GREEN | 46.50 | 12.08 | 20.28 | 25.62 | 12.39 | 19.90 | 20.12 | 22.27 | 15.59 | 20.80 | 22.31 |
| MCD | ICA | 23.75 | 10.54 | 15.39 | 16.56 | 9.24 | 25.25 | 32.68 | 36.20 | 10.54 | 19.11 | 22.66 |
| MCD | LGI | 28.27 | 6.25 | 16.44 | 19.02 | 8.03 | 47.47 | 33.75 | 51.77 | 12.07 | 21.02 | 34.56 |
| MCD | OMIT | 28.27 | 5.97 | 16.42 | 19.18 | 8.03 | 47.69 | 33.75 | 51.77 | 12.00 | 21.12 | 33.92 |
| MCD | PBV | 28.64 | 10.37 | 21.43 | 19.97 | 14.03 | 32.98 | 29.14 | 44.50 | 14.20 | 21.13 | 29.55 |
| MCD | POS | 19.76 | 3.41 | 14.52 | 16.82 | 3.51 | 31.79 | 33.41 | 43.50 | 5.86 | 15.67 | 26.45 |
| MCD | PhysFormer | 33.15 | 43.51 | 44.90 | 25.60 | 40.59 | 41.77 | 34.81 | 46.60 | 20.93 | 30.47 | 45.20 |
| MCD | PhysMamba | 37.42 | 32.45 | 35.62 | 24.58 | 34.96 | 43.21 | 34.77 | 52.39 | 11.70 | 26.20 | 38.92 |
| MCD | PhysNet | 30.09 | 13.01 | 17.00 | 36.13 | 13.13 | 46.28 | 31.81 | 51.88 | 8.85 | 14.33 | 32.20 |
| MCD | RhythmFormer | 49.33 | 24.21 | 34.77 | 34.12 | 24.97 | 44.18 | 37.43 | 51.39 | 22.12 | 28.58 | 35.08 |
| MCD | TS-CAN | 19.72 | 25.40 | 18.72 | 36.15 | 25.35 | 15.78 | 19.53 | 18.31 | 11.07 | 15.31 | 22.80 |
| MCD | Initial release (track median) | 12.77 | 1.65 | 2.80 | 12.85 | 1.74 | 2.37 | 2.89 | 3.05 | 1.98 | 2.17 | 3.46 |
| MCD | iBVPNet | 21.13 | 6.73 | 13.34 | 17.39 | 7.45 | 20.83 | 20.68 | 31.64 | 6.55 | 9.12 | 19.47 |
| UBFC | CHROM | 23.17 | 3.66 | 21.83 | 22.33 | 4.81 | 16.70 | 22.29 | 23.21 | 4.50 | 5.55 | 18.08 |
| UBFC | ChromaPulse (median of its HR track) | 17.27 | 2.33 | 3.38 | 15.84 | 2.37 | 3.02 | 3.57 | 6.74 | 2.29 | 2.46 | 5.00 |
| UBFC | DeepPhys | 35.09 | 1.81 | 20.33 | 49.20 | 1.63 | 13.77 | 10.22 | 28.97 | 2.18 | 8.10 | 24.30 |
| UBFC | EfficientPhys | 34.03 | 1.81 | 31.30 | 39.88 | 1.87 | 16.90 | 21.61 | 32.76 | 1.68 | 12.81 | 27.73 |
| UBFC | FactorizePhys | 22.77 | 1.90 | 12.69 | 19.60 | 1.83 | 15.19 | 14.22 | 23.47 | 2.19 | 4.85 | 17.95 |
| UBFC | GREEN | 28.77 | 17.43 | 29.67 | 29.16 | 19.13 | 41.42 | 35.95 | 43.25 | 25.60 | 33.29 | 37.51 |
| UBFC | ICA | 25.84 | 16.06 | 31.57 | 29.15 | 15.76 | 24.44 | 33.50 | 31.62 | 19.35 | 28.53 | 31.30 |
| UBFC | LGI | 36.95 | 15.64 | 27.98 | 31.89 | 15.51 | 33.66 | 34.94 | 38.61 | 18.61 | 25.65 | 28.06 |
| UBFC | OMIT | 36.95 | 15.71 | 27.98 | 32.75 | 16.07 | 33.66 | 35.44 | 38.13 | 18.61 | 25.65 | 28.06 |
| UBFC | PBV | 31.24 | 16.29 | 27.75 | 30.64 | 15.98 | 34.82 | 35.74 | 40.87 | 19.73 | 26.88 | 30.70 |
| UBFC | POS | 21.29 | 2.32 | 16.21 | 22.13 | 4.14 | 23.86 | 22.37 | 32.07 | 4.88 | 10.49 | 21.62 |
| UBFC | PhysFormer | 26.30 | 2.02 | 54.04 | 27.53 | 2.26 | 29.59 | 16.20 | 40.36 | 2.40 | 13.04 | 22.28 |
| UBFC | PhysMamba | 25.73 | 2.05 | 39.25 | 38.28 | 2.00 | 29.33 | 17.10 | 37.79 | 2.47 | 8.08 | 21.73 |
| UBFC | PhysNet | 32.95 | 1.96 | 36.86 | 32.10 | 4.02 | 40.85 | 29.84 | 38.27 | 7.77 | 11.53 | 31.64 |
| UBFC | RhythmFormer | 23.69 | 1.77 | 14.25 | 22.51 | 1.73 | 28.62 | 35.61 | 40.58 | 1.50 | 4.91 | 30.21 |
| UBFC | TS-CAN | 33.39 | 2.04 | 20.77 | 40.50 | 2.11 | 18.29 | 20.33 | 26.31 | 2.21 | 6.77 | 23.62 |
| UBFC | Initial release (track median) | 16.76 | 2.35 | 3.21 | 15.30 | 2.48 | 2.97 | 3.17 | 6.57 | 2.27 | 2.55 | 5.82 |
| UBFC | iBVPNet | 36.33 | 2.21 | 35.15 | 35.33 | 1.71 | 29.43 | 32.40 | 36.98 | 3.12 | 11.31 | 27.66 |
