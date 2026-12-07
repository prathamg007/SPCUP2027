"""Landmark groups and region-of-interest polygons of the MediaPipe face mesh.

The face landmarker returns 478 points per face: 468 mesh points and 10 iris points. This
module names the index groups used by the face front end: the face oval, the outlines of the
non-skin parts (eyes, brows, lips, nostrils), the edges of the simulated face mask, a few
landmarks used for geometry, and the eight skin regions of interest (ROIs) from which the
colour traces are extracted. It also provides two scale measures of a face.

**Left and right.** "Left" and "right" always refer to the left and right of the subject,
which is the convention of MediaPipe itself: its right-eye group (indices 33..133) appears on
the left side of the image for an unmirrored frontal face. Every left ROI is the exact mirror
image of the corresponding right ROI, built from the symmetric index pairs of the mesh.

**Choice of regions.** The regions follow published assessments of facial regions for remote
photoplethysmography: the glabella, the forehead and the malar regions carry the strongest
pulse signal; the lower cheeks are weaker and are the first regions to be covered by a face
mask.

**Lateral forehead.** The lateral forehead polygons end one landmark row above the eyebrows.
A polygon bounded by the upper brow row itself would be moved onto the brows by a sub-pixel
landmark error on a small face, and head motion would then enter the colour trace.
"""

from __future__ import annotations

import numpy as np

N_LANDMARKS = 478  # 468 mesh points + 10 iris points

# closed outline of the face, ordered
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378,
             400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21,
             54, 103, 67, 109]

# closed outlines (ordered) used to cut non-skin parts out of the face
RIGHT_EYE = [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7]
LEFT_EYE = [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]
RIGHT_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
LEFT_BROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
LIPS_OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84,
              181, 91, 146]
NOSTRILS = [64, 240, 75, 79, 237, 44, 1, 274, 457, 309, 305, 460, 294, 358, 327, 2, 97, 98]
# eye areas extend beyond the lid outline, to include the lashes and the shadows under the
# eyes
RIGHT_EYE_AREA = [130, 247, 30, 29, 27, 28, 56, 190, 243, 112, 26, 22, 23, 24, 110, 25]
LEFT_EYE_AREA = [359, 467, 260, 259, 257, 258, 286, 414, 463, 341, 256, 252, 253, 254, 339, 255]

# Geometry of the simulated face mask (constraint C7, masks). MASK_TOP is the upper edge of a
# high-fitting mask, running under the eyes and crossing the nose bridge at landmark 197;
# lower-fitting masks are obtained by shifting this edge down along the vertical axis of the
# face (regions.face_mask_polygon). MASK_BOTTOM follows the face oval from landmark 323 to
# landmark 93, the two end points of MASK_TOP.
MASK_TOP = [93, 116, 117, 118, 119, 196, 197, 419, 348, 347, 346, 345, 323]
MASK_BOTTOM = [323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
               172, 58, 132, 93]

# landmarks used for geometry (eye corners: outer, inner)
RIGHT_EYE_CORNERS = (33, 133)
LEFT_EYE_CORNERS = (263, 362)
NOSE_TIP = 1
CHIN = 152
FOREHEAD_TOP = 10
NOSE_BRIDGE = 6

# The eight skin ROIs: region name -> ordered landmark indices of the closed polygon.
ROI_POLYGONS: dict[str, list[int]] = {
    "glabella": [107, 9, 336, 285, 8, 55],
    "medial_forehead": [109, 10, 338, 337, 336, 9, 107, 108],
    # The lateral forehead ends one landmark row above the brows (69/104 and 299/333). With
    # the upper brow row as its edge, a landmark error of 0.5 px on a 20 px face moves the
    # region onto the brows, and head motion enters the trace.
    "right_lateral_forehead": [103, 67, 109, 108, 69, 104],
    "left_lateral_forehead": [332, 297, 338, 337, 299, 333],
    "right_malar": [116, 117, 118, 119, 100, 101, 36, 50, 123],
    "left_malar": [345, 346, 347, 348, 329, 330, 266, 280, 352],
    "right_lower_cheek": [123, 50, 205, 207, 187, 147],
    "left_lower_cheek": [352, 280, 425, 427, 411, 376],
}

# ROIs that lie above a face mask and remain visible when the lower face is covered
UPPER_ROIS = ("glabella", "medial_forehead", "right_lateral_forehead", "left_lateral_forehead")


def inter_ocular_px(pts: np.ndarray) -> float:
    """Distance in pixels between the two eye centres, a scale reference for the face.

    ``pts`` is the (478, 2+) landmark array in pixels; each eye centre is the midpoint of
    the two eye corners.
    """
    r = pts[list(RIGHT_EYE_CORNERS)].mean(axis=0)
    l = pts[list(LEFT_EYE_CORNERS)].mean(axis=0)
    return float(np.hypot(*(l[:2] - r[:2])))


def face_width_px(pts: np.ndarray) -> float:
    """Face width in pixels: the extent of the face oval along the axis through the eyes.

    Measuring along the eye axis makes the width independent of in-plane rotation of the
    head. If the two eye centres coincide, the horizontal extent of the oval is returned.
    """
    oval = pts[FACE_OVAL, :2]
    r = pts[list(RIGHT_EYE_CORNERS), :2].mean(axis=0)
    l = pts[list(LEFT_EYE_CORNERS), :2].mean(axis=0)
    ax = l - r
    n = np.hypot(*ax)
    if n < 1e-6:
        return float(np.ptp(oval[:, 0]))
    ax = ax / n
    proj = oval @ ax
    return float(proj.max() - proj.min())
