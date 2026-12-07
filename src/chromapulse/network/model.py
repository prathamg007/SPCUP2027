"""FactorizePhys-type network of the network branch: face crops in, blood volume pulse out.

The architecture follows the published description of FactorizePhys (NeurIPS 2024). The
input is a tensor (B, 3, T, 72, 72) of raw frames in 0-255; the output is one blood volume
pulse (BVP) sample per frame, shape (B, T).

1. Temporal first difference followed by instance normalisation. This removes the mean
   level, the skin tone and the lighting level; the network sees the normalised
   frame-to-frame change.
2. Encoder: six blocks of convolution (3x3x3, no bias) -> tanh -> instance normalisation
   with 8, 12, 12, 12, 16 and 16 channels. Blocks 2 and 5 have a spatial stride of 2; there
   is no temporal stride. Only the first block pads spatially, so the spatial size shrinks
   from 72 to 13 pixels. Dropout follows blocks 3 and 6.
3. Head: three more blocks with 16 channels (13 -> 7 pixels), followed by dropout.
4. Factorised self-attention module (FSAM), training only: a 1x1x1 convolution to 8
   channels with ReLU; a rank-1 non-negative matrix factorisation (NMF) of the resulting
   (T, C x H x W) matrix by multiplicative updates, without gradient through the
   iterations; two 1x1x1 convolutions back to 16 channels. The result multiplies the head
   features as an attention map, followed by instance normalisation.
5. Output: two blocks with 12 and 8 channels and a final convolution to one channel at a
   spatial size of 1x1.

The network is fully convolutional in time, so any chunk length is accepted. At inference
the factorisation is skipped: the attention shapes the features during training and adds no
cost at inference.

Two convolution types are available through ``conv``:

- ``"standard"``: full 3x3x3 convolutions, 52,168 parameters. This is the published design.
- ``"separable"``: every 3x3x3 convolution is replaced by a depthwise 3x3x3 convolution
  followed by a pointwise 1x1x1 convolution with the same stride and padding, 6,217
  parameters. This is the network of ChromaPulse; it is trained from random initialisation.

Both counts include the 328 parameters of the attention module, which are not used at
inference.

``nmf_layout`` selects how the (T, C x H x W) matrix is formed. ``"time"`` (default) uses
the frames as rows, as the paper describes. ``"toolbox"`` reproduces the publicly released
implementation, which reinterprets the memory of the (C, T, H, W) tensor without permuting
it, so that its rows are not frames; this layout is intended for fine-tuning released
weights, whose attention convolutions were trained with it.

``load_released`` maps the publicly released FactorizePhys checkpoints of the standard design
(trained at 30 frames per second) onto this module, for baselines and for fine-tuning. The
released weights are for research use only.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# channel widths of the three stages of the network
CH = (8, 12, 16)


CONVS = ("standard", "separable")


def conv3(cin: int, cout: int, stride=(1, 1, 1), pad=(1, 0, 0), conv: str = "standard") -> nn.Module:
    """A 3x3x3 convolution without bias, standard or depthwise-separable.

    Args:
        cin, cout: input and output channels.
        stride, pad: (time, height, width) stride and zero padding. The default pads only in
            time, so each layer keeps the number of frames and removes two pixels per
            spatial axis.
        conv: ``"standard"`` for one full convolution, ``"separable"`` for a depthwise
            3x3x3 convolution (``groups=cin``) followed by a pointwise 1x1x1 convolution.
    """
    if conv == "standard":
        return nn.Conv3d(cin, cout, 3, stride, pad, bias=False)
    if conv == "separable":
        return nn.Sequential(nn.Conv3d(cin, cin, 3, stride, pad, groups=cin, bias=False),
                             nn.Conv3d(cin, cout, 1, bias=False))
    raise ValueError(f"conv must be one of {CONVS}")


class Block(nn.Module):
    """Convolution (``conv3``) -> tanh -> instance normalisation."""

    def __init__(self, cin: int, cout: int, stride=(1, 1, 1), pad=(1, 0, 0), conv: str = "standard"):
        super().__init__()
        self.conv = conv3(cin, cout, stride, pad, conv)
        self.norm = nn.InstanceNorm3d(cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(torch.tanh(self.conv(x)))


class NMFAttention(nn.Module):
    """Attention map from a low-rank non-negative factorisation of the feature tensor.

    The features are reduced to ``mid`` channels and rectified, each sample is arranged as a
    non-negative (T, C x H x W) matrix V and approximated by V ~ bases x coef^T of rank
    ``rank``. The reconstruction, passed through two 1x1x1 convolutions, is the attention
    map.

    Args:
        channels: channels of the input and of the returned attention map.
        mid: channels of the factorised tensor.
        rank: rank of the factorisation.
        steps: number of multiplicative-update iterations.
        layout: ``"time"`` (rows of V are frames) or ``"toolbox"`` (memory layout of the
            released implementation; see the module docstring).
    """

    def __init__(self, channels: int, mid: int = 8, rank: int = 1, steps: int = 4,
                 layout: str = "time"):
        super().__init__()
        if layout not in ("time", "toolbox"):
            raise ValueError("layout must be 'time' or 'toolbox'")
        self.layout = layout
        self.pre = nn.Conv3d(channels, mid, 1, bias=True)
        self.post1 = nn.Conv3d(mid, mid, 1, bias=False)
        self.post2 = nn.Conv3d(mid, channels, 1, bias=False)
        self.rank, self.steps = rank, steps

    @staticmethod
    @torch.no_grad()
    def _factorise(v: torch.Tensor, rank: int, steps: int, eps: float = 1e-6):
        """NMF of ``v`` (B, D, N), non-negative, by multiplicative updates without gradient.

        Returns ``bases`` (B, D, rank) and ``coef`` (B, N, rank) with v ~ bases x coef^T.
        The bases start as constant unit-norm columns and the coefficients as a softmax of
        v^T x bases; each iteration applies the multiplicative update rules for the squared
        error, first to the coefficients and then to the bases.
        """
        B, D, N = v.shape
        bases = F.normalize(torch.ones(B, D, rank, device=v.device, dtype=v.dtype), dim=1)
        coef = torch.softmax(torch.bmm(v.transpose(1, 2), bases), dim=-1)
        for _ in range(steps):
            coef = coef * torch.bmm(v.transpose(1, 2), bases) / (
                coef.bmm(bases.transpose(1, 2).bmm(bases)) + eps)
            bases = bases * torch.bmm(v, coef) / (bases.bmm(coef.transpose(1, 2).bmm(coef)) + eps)
        return bases, coef

    def forward(self, x: torch.Tensor):
        """Attention map for non-negative features ``x`` (B, channels, T, H, W).

        Returns ``(att, err)``: the attention map with the shape of ``x`` and the Frobenius
        norm of the approximation error V - bases x coef^T over the whole batch (scalar).
        """
        z = F.relu(self.pre(x))
        B, C, T, H, W = z.shape
        if self.layout == "time":       # rows are frames: (B, T, C x H x W), as the paper describes
            v = z.permute(0, 2, 1, 3, 4).reshape(B, T, C * H * W)
        else:                           # memory order of (C, T, H, W), as the released implementation
            v = z.reshape(B, T, C * H * W)
        # The multiplicative updates divide by small numbers, so the factorisation always
        # runs in float32, also when the caller uses reduced-precision autocast.
        with torch.autocast(v.device.type, enabled=False):
            v = v.float()
            bases, coef = self._factorise(v.detach(), self.rank, self.steps)
            # one differentiable coefficient update, so that gradients reach ``pre`` through v
            eps = 1e-6
            coef = coef * torch.bmm(v.transpose(1, 2), bases) / (
                coef.bmm(bases.transpose(1, 2).bmm(bases)) + eps)
            rec = torch.bmm(bases, coef.transpose(1, 2))                    # (B, T, N)
            err = torch.linalg.vector_norm(v - rec)
        if self.layout == "time":
            att = rec.reshape(B, T, C, H, W).permute(0, 2, 1, 3, 4)
        else:
            att = rec.reshape(B, C, T, H, W)
        att = self.post2(F.relu(self.post1(att)))
        return att, err


class FactorizePhysNet(nn.Module):
    """The network of the network branch (architecture in the module docstring).

    Args:
        dropout: probability of the channel dropout layers (``Dropout3d``).
        use_fsam: build the factorised self-attention module. Without it the network has no
            attention in training either.
        nmf_steps: multiplicative-update iterations of the factorisation.
        nmf_layout: ``"time"`` or ``"toolbox"`` (module docstring).
        conv: ``"standard"`` (52,168 parameters) or ``"separable"`` (6,217 parameters).
    """

    def __init__(self, dropout: float = 0.1, use_fsam: bool = True, nmf_steps: int = 4,
                 nmf_layout: str = "time", conv: str = "standard"):
        super().__init__()
        a, b, c = CH
        self.conv = conv
        k = {"conv": conv}
        self.in_norm = nn.InstanceNorm3d(3)
        self.encoder = nn.Sequential(
            Block(3, a, pad=(1, 1, 1), **k),
            Block(a, b, stride=(1, 2, 2), **k),
            Block(b, b, **k),
            nn.Dropout3d(dropout),
            Block(b, b, **k),
            Block(b, c, stride=(1, 2, 2), **k),
            Block(c, c, **k),
            nn.Dropout3d(dropout),
        )
        self.head = nn.Sequential(Block(c, c, **k), Block(c, c, **k), Block(c, c, **k),
                                  nn.Dropout3d(dropout))
        self.use_fsam = use_fsam
        self.fsam = NMFAttention(c, mid=c // 2, steps=nmf_steps, layout=nmf_layout) if use_fsam else None
        self.fsam_norm = nn.InstanceNorm3d(c)
        self.out = nn.Sequential(Block(c, b, **k), Block(b, a, **k), conv3(a, 1, conv=conv))

    def forward(self, frames: torch.Tensor, with_attention: bool | None = None):
        """Estimate the BVP of a batch of crop sequences.

        Args:
            frames: (B, 3, T, 72, 72), raw values in 0-255.
            with_attention: run the attention module. ``None`` (default) runs it in
                training mode only.

        Returns:
            ``bvp`` (B, T) when the attention module does not run; otherwise the tuple
            ``(bvp, err)``, where ``err`` is the NMF approximation error (scalar).
        """
        # The last frame is repeated so that T frames give T differences (the last one is
        # zero). Slicing is used instead of torch.diff so that the graph exports to ONNX.
        x = torch.cat([frames, frames[:, :, -1:]], dim=2)
        x = self.in_norm(x[:, :, 1:] - x[:, :, :-1])
        h = self.head(self.encoder(x))
        run_att = (self.training if with_attention is None else with_attention) and self.use_fsam
        err = None
        if run_att:
            # The attention module receives the features shifted to a minimum of zero (the
            # factorisation needs non-negative input); features and attention map are each
            # shifted to a minimum of one before they are multiplied.
            att, err = self.fsam(h - h.min())
            one = 1.0
            h = self.fsam_norm((h - h.min() + one) * (att - att.min() + one))
        y = self.out(h)                                         # (B, 1, T, 1, 1)
        bvp = y.reshape(y.shape[0], y.shape[2])
        return (bvp, err) if run_att else bvp


# ------------------------------------------------------------------ released checkpoints
def _released_key_map() -> dict[str, str]:
    """Parameter names of a released FactorizePhys checkpoint -> names in ``FactorizePhysNet``."""
    m = {}
    # indices inside the encoder ``nn.Sequential``; 3 and 7 are the dropout layers
    enc_idx = {0: 0, 1: 1, 2: 2, 4: 4, 5: 5, 6: 6}
    for src, dst in enc_idx.items():
        m[f"rppg_feature_extractor.FeatureExtractor.{src}.conv_block_3d.0.weight"] = f"encoder.{dst}.conv.weight"
    for i in range(3):
        m[f"rppg_head.conv_block.{i}.conv_block_3d.0.weight"] = f"head.{i}.conv.weight"
    m["rppg_head.fsam.pre_conv_block.0.weight"] = "fsam.pre.weight"
    m["rppg_head.fsam.pre_conv_block.0.bias"] = "fsam.pre.bias"
    m["rppg_head.fsam.post_conv_block.0.conv.weight"] = "fsam.post1.weight"
    m["rppg_head.fsam.post_conv_block.1.weight"] = "fsam.post2.weight"
    m["rppg_head.final_layer.0.conv_block_3d.0.weight"] = "out.0.conv.weight"
    m["rppg_head.final_layer.1.conv_block_3d.0.weight"] = "out.1.conv.weight"
    m["rppg_head.final_layer.2.weight"] = "out.2.weight"
    return m


def load_released(model: FactorizePhysNet, path: str) -> list[str]:
    """Load a publicly released FactorizePhys checkpoint (a plain state dict) into ``model``.

    The model must use the standard convolutions. A ``module.`` prefix of the keys (written
    by ``nn.DataParallel``) is removed. Every key of the checkpoint must be known and must
    match the shape of its target; otherwise an exception is raised.

    Returns:
        Sorted names of the model's state entries that the checkpoint does not set.
    """
    if model.conv != "standard":
        raise ValueError(f"released weights fit the standard convolutions, not conv={model.conv!r}")
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = {k.removeprefix("module."): v for k, v in sd.items()}
    kmap = _released_key_map()
    unknown = sorted(set(sd) - set(kmap))
    if unknown:
        raise KeyError(f"unexpected keys in {path}: {unknown[:5]}")
    mapped = {kmap[k]: v for k, v in sd.items()}
    own = model.state_dict()
    for k, v in mapped.items():
        if k not in own:
            raise KeyError(f"{k} not in model")
        if own[k].shape != v.shape:
            raise ValueError(f"{k}: checkpoint {tuple(v.shape)} vs model {tuple(own[k].shape)}")
    model.load_state_dict(mapped, strict=False)
    return sorted(set(own) - set(mapped))


def load_weights(model: FactorizePhysNet, path: str) -> None:
    """Load weights from either checkpoint format into ``model``.

    A checkpoint written by ``chromapulse-train`` is a dict with a ``"model"`` entry and is
    loaded strictly; any other file is treated as a released FactorizePhys state dict
    (``load_released``).
    """
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "model" in obj:
        model.load_state_dict(obj["model"])
    else:
        load_released(model, path)


def model_for_weights(path: str) -> FactorizePhysNet:
    """Build the network that matches a checkpoint and load its weights.

    The convolution type is read from the ``train_config`` stored in a ``chromapulse-train``
    checkpoint. A file with the extension ``.pth`` is taken to be a released checkpoint of
    the standard design.
    """
    conv = "standard"
    if not str(path).endswith(".pth"):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            conv = obj.get("train_config", {}).get("conv", "standard")
    model = FactorizePhysNet(conv=conv)
    load_weights(model, path)
    return model


def n_params(model: nn.Module) -> int:
    """Total number of parameters of ``model``."""
    return sum(p.numel() for p in model.parameters())
