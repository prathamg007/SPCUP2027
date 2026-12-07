"""Evaluation tools of ChromaPulse.

The sub-package measures the accuracy of heart rate (HR) estimates against a contact
reference under the competition constraints:

- ``testset``  frozen test sets: every (recording, condition) pair is encoded once and
  recorded with its SHA-256 hash in a manifest;
- ``runner``   evaluation of the registered methods over a frozen test set, window by
  window, with a cache of the face front-end output;
- ``metrics``  agreement metrics (MAE, RMSE, MAPE, Pearson r, Bland-Altman);
- ``ita``      individual typology angle (ITA) for the skin-tone groups;
- ``compare``  paired bootstrap over subjects for the difference between runs;
- ``lag``      time lag between a video-derived pulse and the reference;
- ``cli``      the ``chromapulse-eval`` command.
"""
