"""Face front end of ChromaPulse.

The subpackage locates the target face and converts each video frame into the inputs of the
two estimation branches. It wraps the MediaPipe face landmarker and the BlazeFace detector
(``landmarker``), defines the landmark groups and the eight skin regions of interest
(``mesh``, ``regions``), tracks the target face among several faces (``face_tracker``),
extracts the colour trace of every region and the face crop (``roi_extractor``), measures
per-frame quality cues (``quality``), and estimates the skin tone of the subject
(``skin_tone``). An optional learned skin segmentation is provided by ``skin_segmenter``.
"""
