"""ChromaPulse: remote heart-rate estimation from RGB facial video.

The package implements the system submitted to Round 1 of the IEEE Signal Processing Cup 2027
(FaceVitals). A face front end extracts eight skin-region colour traces and a 72 x 72 face crop
on a uniform 10 Hz grid. A chrominance branch (CHROM per region, pooled by signal quality) and a
network branch (an ensemble of separable FactorizePhys networks) each produce a power spectrum
and a signal-to-noise ratio for every 10-second window. The spectra are fused by signal quality
and a Viterbi decoder turns the sequence of fused spectra into one heart-rate value per second.

Package map:
    config           typed configuration loaded from YAML, with strict validation
    types            containers for signals, colour traces and heart-rate estimates
    io               video and camera readers with real frame timestamps, video writer
    resample         resampling of frames and signals onto a uniform time grid
    face             landmarks, target tracking, skin regions, skin and occlusion scoring
    signals          filters, spectra, chrominance projections, signal quality
    chrominance      chrominance branch: per-region pulse extraction and quality-weighted pooling
    network          network branch: model, losses, training data, training, inference, export
    fusion           quality-weighted fusion of the two branch spectra
    hr_tracker       heart-rate tracking: Viterbi decoder and Kalman tracker
    confidence_gate  optional withholding of low-confidence estimates
    reference        reference heart rate per analysis window
    pipeline         offline and streaming pipelines, Round 1 deliverables, command line
    degrade          simulation of the competition constraints on a video
    eval             agreement metrics, frozen test sets, evaluation runner, model comparison
    data             loaders for the UBFC-rPPG and MCD-rPPG datasets
"""

__version__ = "1.0.0"
