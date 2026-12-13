"""Blend two rendered latents before decoding: the audible mashup.

Conditioning tricks are dominated by the music tokens, but two latents of the
same shape can be interpolated frame by frame. `blend` morphs timbre and
arrangement between the songs, the crossfades turn one song into the other
over its full length (equal-power keeps the level up in the middle).
"""
import math

import torch


def _align(a, b):
    if a.ndim != b.ndim or a.shape[:-1] != b.shape[:-1]:
        raise ValueError(f"Latent shapes must match except in time: {tuple(a.shape)} vs {tuple(b.shape)}")
    length = min(a.shape[-1], b.shape[-1])
    return a[..., :length], b[..., :length]


def mashup_latents(a, b, mode, weight):
    a, b = _align(a, b)
    if mode == "blend":
        return (1.0 - weight) * a + weight * b
    ramp = torch.linspace(0.0, 1.0, a.shape[-1], device=a.device, dtype=torch.float32)
    shape = [1] * (a.ndim - 1) + [-1]
    ramp = ramp.view(shape)
    if mode == "crossfade_a_to_b":
        return (1.0 - ramp) * a + ramp * b
    if mode == "crossfade_b_to_a":
        return ramp * a + (1.0 - ramp) * b
    if mode == "equal_power_a_to_b":
        ga = torch.cos(ramp * math.pi / 2)
        gb = torch.sin(ramp * math.pi / 2)
        return ga * a + gb * b
    raise ValueError(f"Unknown latent mashup mode {mode}")


class AceFlashLatentMashup:
    DESCRIPTION = "Blends or crossfades two rendered latents (KSampler outputs of two songs) before decoding \u2014 the audible mashup. blend interpolates timbre and arrangement by weight; crossfades morph one song into the other over their full length. Both latents are cropped to the shorter length."
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent_a": ("LATENT", {"tooltip": "First song\u0027s latent (KSampler output, not decoded). Must match latent_b in batch/channels."}),
            "latent_b": ("LATENT", {"tooltip": "Second song\u0027s latent (KSampler output, not decoded)."}),
            "mode": (["blend", "crossfade_a_to_b", "crossfade_b_to_a", "equal_power_a_to_b"], {"tooltip": "blend: constant interpolation by weight. crossfade_a_to_b / crossfade_b_to_a: linear morph over the whole song. equal_power_a_to_b: equal-power (cos/sin) morph, steadier level in the middle."}),
            "weight": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "blend mode only: 0 = pure A, 0.5 = halfway morph, 1 = pure B.",
                                 "tooltip": "blend only: 0 = A, 1 = B. Both latents are cropped to the shorter length."}),
        }}

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    OUTPUT_TOOLTIPS = ("Mixed latent ready for VAEDecodeAudio (other latent metadata copied from latent_a).",)
    FUNCTION = "run"
    CATEGORY = "model/conditioning/ace"

    def run(self, latent_a, latent_b, mode, weight):
        out = dict(latent_a)
        out["samples"] = mashup_latents(latent_a["samples"], latent_b["samples"], mode, weight)
        return (out,)
