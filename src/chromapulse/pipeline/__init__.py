"""Pipelines that connect the stages of ChromaPulse.

- ``frontend``: face tracking and extraction of the region colour traces and face crops on
  the uniform 10 Hz grid;
- ``offline``: whole-recording pipeline (front end, chrominance branch, network branch,
  fusion, heart-rate tracking);
- ``online``: streaming pipeline that emits one heart-rate estimate per second;
- ``deliverables``: writers of the result files;
- ``cli``: the ``chromapulse-run`` command.
"""
