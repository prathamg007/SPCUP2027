"""Skin tone of the subject, estimated from the front-end traces.

The skin tone is expressed as the individual typology angle (ITA),
ITA = atan((L* - 50) / b*) in degrees, computed from the CIELAB colour of the forehead and
glabella skin of the subject; ``eval/ita.py`` contains the colour conversion and the ITA
categories. The value is used to report the accuracy per skin-tone stratum (constraint C2,
skin tone).

The colour is the median, over frames and over the two regions, of the mean skin colour
recorded by the front end. Only frames in which the colour can be trusted are used: the face
is tracked and, when the front end has recorded the light level (``traces.aux``), the face is
bright enough and the image is not too noisy. Low light lowers L* and makes every subject
appear darker; dark or noisy frames are therefore left out, provided that at least
``min_frames`` well-lit frames remain. The result states the number of frames on which it
rests.

Limitations: the white balance of the camera and the light source shift the ITA. It is a
proxy for skin tone within one recording setup, not a dermatological measurement.
Depigmented patches (vitiligo) differ from the reference skin colour of the subject and are
excluded from the region means by the colour-based skin model, so that the ITA describes the
surrounding skin; with ``face.skin_detector = segmenter`` such patches are included.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..eval.ita import ita_category, ita_degrees, rgb_to_lab
from ..types import TraceSet

# regions whose skin colour defines the ITA
ITA_ROIS = ("glabella", "medial_forehead")


@dataclass
class SkinTone:
    """Skin-tone estimate of one subject."""

    ita: float               # individual typology angle in degrees
    category: str            # ITA category, "very light" to "dark" (eval/ita.py)
    fitzpatrick: str         # approximate Fitzpatrick type, "I" to "VI"
    L: float                 # CIELAB L* of the median skin colour
    b: float                 # CIELAB b* of the median skin colour
    n_frames: int            # number of frames used
    reliable: bool           # at least ``min_frames`` frames were used

    def as_dict(self) -> dict:
        """The fields as a dictionary."""
        return dict(self.__dict__)


def subject_skin_tone(traces: TraceSet, rois=ITA_ROIS, min_luma: float = 60.0,
                      max_rel_noise: float = 0.015, min_frames: int = 30) -> SkinTone:
    """Estimate the skin tone of the subject from the traces of one recording.

    Args:
        traces: front-end traces; ``rgb`` holds the mean skin colour (0-255) per frame and
            region.
        rois: names of the regions whose colour is used; regions absent from ``traces`` are
            ignored.
        min_luma: minimum face luma (0-255) of a frame that is used.
        max_rel_noise: maximum ratio of pixel noise to luma of a frame that is used.
        min_frames: number of frames required for a reliable estimate. The two light-level
            conditions are applied only if at least this many valid frames satisfy them;
            otherwise all valid frames are used.

    Returns:
        The ``SkinTone``. If none of the regions is present or no frame has a finite colour,
        the ITA is nan, the category is "unknown" and ``reliable`` is false.
    """
    idx = [traces.roi_names.index(n) for n in rois if n in traces.roi_names]
    keep = traces.valid.copy()
    lum, noise = traces.aux_frame("luma"), traces.aux_frame("noise")
    # the light-level cues exist only if the front end recorded them; they restrict the
    # frames only when enough well-lit frames remain
    if lum is not None and noise is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            good = (lum >= min_luma) & (noise / lum <= max_rel_noise)
        if good[keep].sum() >= min_frames:
            keep &= good
    if not idx:
        return SkinTone(float("nan"), "unknown", "?", float("nan"), float("nan"), 0, False)
    rgb = traces.rgb[:, idx, :][keep].reshape(-1, 3)
    rgb = rgb[np.all(np.isfinite(rgb), axis=1)]
    if not len(rgb):
        return SkinTone(float("nan"), "unknown", "?", float("nan"), float("nan"), 0, False)
    # median colour over the kept frames and the selected regions
    med = np.median(rgb, axis=0)
    ita = ita_degrees(med)
    L, _, b = rgb_to_lab(med)
    cat, fitz = ita_category(ita)
    n = int(keep.sum())
    return SkinTone(ita, cat, fitz, float(L), float(b), n, n >= min_frames)
