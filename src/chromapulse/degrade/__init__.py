"""Simulation of the competition constraints on a video.

The package renders a degraded copy of a recording. It is used to build the training data
of the network branch and the fixed evaluation set. One rendering is described by a
``DegradeSpec`` and produced by ``degrade`` or ``degrade_to_file`` (``degrade/apply.py``).
The steps are applied in the order in which they occur physically, from the scene to the
transmitted file:

1. frame selection to a low frame rate, with the true capture times kept (C5 low
   bandwidth; ``fps.py``);
2. a synthetic ageing texture on the skin (C6 ageing skin, supplementary only;
   ``aging.py``);
3. a mask drawn over the lower face from the landmark mesh (C7 masks; ``mask.py``);
4. camera distance, that is a smaller face in a frame of unchanged size (``spatial.py``);
5. down-scaling to a resolution limit (C4 low resolution; ``spatial.py``);
6. low light with sensor noise (C1 low light; ``lowlight.py``);
7. H.264 encoding at a bitrate cap (C5; ``codec.py``).

``disk_frames.py`` provides the disk-backed frame store used for long clips and ``cli.py``
the ``chromapulse-degrade`` command.
"""
