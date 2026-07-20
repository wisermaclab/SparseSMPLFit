# SPDX-License-Identifier: GPL-3.0-only
# Copyright © 2026 Wireless System Research Group, McMaster University

"""Minimal local VPoser v1 and v2 decoder wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VPoserConfig:
    """Architecture parameters for the bundled VPoser v1 checkpoint."""

    num_neurons: int = 512
    latent_dim: int = 32
    num_joints: int = 21


def load_vposer_v1(checkpoint_path: str | Path, device: str = "cpu"):
    """Load a VPoser v1 checkpoint and return an eval-mode torch module."""
    import torch

    model = VPoserV1(VPoserConfig()).to(device)
    # weights_only avoids executing arbitrary pickle payloads from a checkpoint.
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(state_dict, dict):
        raise ValueError(f"unsupported VPoser checkpoint payload: {type(state_dict)!r}")
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def load_vposer(checkpoint_path: str | Path, device: str = "cpu"):
    """Load a supported local v1 or decoder-only v2 VPoser checkpoint."""
    path = Path(checkpoint_path)
    if path.suffix == ".pt":
        return load_vposer_v1(path, device=device)
    if path.suffix == ".ckpt":
        return load_vposer_v2(path, device=device)
    raise ValueError(
        f"unsupported VPoser checkpoint {path}; expected a v1 .pt or v2 .ckpt checkpoint"
    )


def load_vposer_v2(checkpoint_path: str | Path, device: str = "cpu"):
    """Load the decoder portion of a VPoser v2 Lightning checkpoint."""
    import torch

    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"unsupported VPoser v2 checkpoint payload: {type(payload)!r}")

    # Training checkpoints contain encoder and Lightning state. The local
    # decoder-only module needs only the namespaced decoder_net parameters.
    state_dict = {
        key.removeprefix("vp_model."): value
        for key, value in payload["state_dict"].items()
        if key.startswith("vp_model.decoder_net.")
    }
    model = VPoserV2(VPoserConfig()).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


class ContinuousRotReprDecoder:
    """Convert 6D continuous rotation representation to 3x3 matrices."""

    def __call__(self, module_input):
        import torch
        from torch.nn import functional as F

        # Gram-Schmidt converts the network's two unconstrained 3D columns into
        # an orthonormal, right-handed rotation representation.
        reshaped = module_input.view(-1, 3, 2)
        b1 = F.normalize(reshaped[:, :, 0], dim=1)
        dot_prod = torch.sum(b1 * reshaped[:, :, 1], dim=1, keepdim=True)
        b2 = F.normalize(reshaped[:, :, 1] - dot_prod * b1, dim=1)
        b3 = torch.cross(b1, b2, dim=1)
        return torch.stack([b1, b2, b3], dim=-1)


class VPoserV1Mixin:
    """Shared v1 decode behavior independent of the concrete torch base class."""

    def decode(self, z):
        """Decode latent vectors into 21 local 3x3 body-joint rotations."""

        from torch.nn import functional as F

        x = F.leaky_relu(self.bodyprior_dec_fc1(z), negative_slope=0.2)
        x = self.dropout(x)
        x = F.leaky_relu(self.bodyprior_dec_fc2(x), negative_slope=0.2)
        x = self.bodyprior_dec_out(x)
        x = self.rot_decoder(x)
        return x.view(-1, self.config.num_joints, 3, 3)


class VPoserV2Mixin:
    """Mixin for the v2 decoder-only checkpoint path."""

    def decode(self, z):
        """Decode latent vectors with the VPoser-v2 decoder-only network."""

        x = self.decoder_net(z)
        x = self.rot_decoder(x)
        return x.view(-1, self.config.num_joints, 3, 3)


def _build_vposer_class():
    # This module is imported only when pose fitting starts, so lightweight CLI
    # commands do not import the heavy optional torch dependency.
    import torch

    class VPoserV1(torch.nn.Module, VPoserV1Mixin):
        def __init__(self, config: VPoserConfig):
            super().__init__()
            self.config = config
            self.bodyprior_enc_bn1 = torch.nn.BatchNorm1d(config.num_joints * 3)
            self.bodyprior_enc_fc1 = torch.nn.Linear(config.num_joints * 3, config.num_neurons)
            self.bodyprior_enc_bn2 = torch.nn.BatchNorm1d(config.num_neurons)
            self.bodyprior_enc_fc2 = torch.nn.Linear(config.num_neurons, config.num_neurons)
            self.bodyprior_enc_mu = torch.nn.Linear(config.num_neurons, config.latent_dim)
            self.bodyprior_enc_logvar = torch.nn.Linear(config.num_neurons, config.latent_dim)
            self.dropout = torch.nn.Dropout(p=0.1, inplace=False)
            self.bodyprior_dec_fc1 = torch.nn.Linear(config.latent_dim, config.num_neurons)
            self.bodyprior_dec_fc2 = torch.nn.Linear(config.num_neurons, config.num_neurons)
            self.bodyprior_dec_out = torch.nn.Linear(config.num_neurons, config.num_joints * 6)
            self.rot_decoder = ContinuousRotReprDecoder()

    class VPoserV2(torch.nn.Module, VPoserV2Mixin):
        def __init__(self, config: VPoserConfig):
            super().__init__()
            self.config = config
            self.decoder_net = torch.nn.Sequential(
                torch.nn.Linear(config.latent_dim, config.num_neurons),
                torch.nn.LeakyReLU(negative_slope=0.2),
                torch.nn.Dropout(p=0.1, inplace=False),
                torch.nn.Linear(config.num_neurons, config.num_neurons),
                torch.nn.LeakyReLU(negative_slope=0.2),
                torch.nn.Linear(config.num_neurons, config.num_joints * 6),
            )
            self.rot_decoder = ContinuousRotReprDecoder()

    return VPoserV1, VPoserV2


# Keep conventional public class names while sharing the decoder mixins above.
VPoserV1, VPoserV2 = _build_vposer_class()
