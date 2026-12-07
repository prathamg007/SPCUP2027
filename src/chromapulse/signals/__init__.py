"""Signal-processing primitives shared by both branches of ChromaPulse.

The subpackage provides Butterworth band-pass filtering and detrending (``filters``), the
classical rPPG projections POS, CHROM and GREEN (``rppg``), periodogram and Welch spectral
estimation with peak picking in the heart-rate band (``spectral``), the signal-to-noise ratio
and peak-sharpness quality indices (``sqi``), and the analysis-window geometry common to all
estimators and to the reference (``windows``).
"""
