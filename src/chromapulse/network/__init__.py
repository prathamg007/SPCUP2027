"""Network branch of ChromaPulse: a FactorizePhys-type 3-D convolutional network that maps
72x72 face crops on the 10 Hz grid to a blood volume pulse (BVP) signal.

Modules:

- ``model``: the network (standard and depthwise-separable convolutions) and checkpoint
  loading;
- ``inference``: chunked inference with overlap-add, ensembles, window spectra and ONNX
  export;
- ``losses``: the training losses;
- ``chunks`` and ``build_chunks``: generation of training chunks through the constraint
  simulation and the face front end;
- ``dataset``: the PyTorch dataset over the chunk directories and its augmentations;
- ``train``: the training program.

The package requires PyTorch for training; inference from an exported ONNX file requires
only ONNX Runtime.
"""
