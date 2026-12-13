"""Mix or crossfade two finished audio files directly, no model involved."""
import math

import torch

import comfy.audio


def _align_channels(waveform, channels):
    if waveform.shape[1] == channels:
        return waveform
    if waveform.shape[1] == 1:
        return waveform.repeat(1, channels, 1)
    return waveform[:, :channels]


def _prepare(audio_waveform, sample_rate, target_rate, channels):
    if sample_rate != target_rate:
        audio_waveform = comfy.audio.resample(audio_waveform, sample_rate, target_rate)
    return _align_channels(audio_waveform, channels)


def mix_waveforms(a_wave, a_rate, b_wave, b_rate, mode, gain_a_db, gain_b_db, normalize):
    channels = max(a_wave.shape[1], b_wave.shape[1])
    rate = a_rate
    a = _prepare(a_wave, a_rate, rate, channels) * (10 ** (gain_a_db / 20.0))
    b = _prepare(b_wave, b_rate, rate, channels) * (10 ** (gain_b_db / 20.0))
    if mode == "mix":
        length = max(a.shape[-1], b.shape[-1])
        out = torch.zeros(a.shape[0], channels, length, dtype=a.dtype, device=a.device)
        out[..., :a.shape[-1]] += a
        out[..., :b.shape[-1]] += b
    elif mode in ("crossfade_a_to_b", "crossfade_b_to_a"):
        length = min(a.shape[-1], b.shape[-1])
        ramp = torch.linspace(0.0, 1.0, length, device=a.device, dtype=torch.float32).view(1, 1, -1)
        if mode == "crossfade_a_to_b":
            head = torch.cos(ramp * math.pi / 2) * a[..., :length] + torch.sin(ramp * math.pi / 2) * b[..., :length]
        else:
            head = torch.sin(ramp * math.pi / 2) * a[..., :length] + torch.cos(ramp * math.pi / 2) * b[..., :length]
        # The crossfade spans the overlap; a longer input continues alone after it.
        parts = [head]
        if a.shape[-1] > length:
            parts.append(a[..., length:])
        if b.shape[-1] > length:
            parts.append(b[..., length:])
        out = torch.cat(parts, dim=-1) if len(parts) > 1 else head
    else:
        raise ValueError(f"Unknown audio mix mode {mode}")
    if normalize:
        peak = out.abs().max()
        if peak > 0.99:
            out = out * (0.99 / peak)
    return out.contiguous()


class AceFlashAudioMix:
    DESCRIPTION = "Mixes two finished audio files directly, with no model involved: sum them with per-input gains in decibels, or crossfade one into the other (equal-power). Sample rates and channel layouts are aligned automatically."
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio_a": ("AUDIO", {"tooltip": "First audio file (Load Audio). Its sample rate wins."}),
            "audio_b": ("AUDIO", {"tooltip": "Second audio file (Load Audio). Resampled to audio_a\u0027s rate if needed."}),
            "mode": (["mix", "crossfade_a_to_b", "crossfade_b_to_a"], {"tooltip": "mix: both play from time zero (output = longer file). crossfades: equal-power transition across the overlap; a longer input continues alone afterwards."}),
            "gain_a_db": ("FLOAT", {"default": 0.0, "min": -60.0, "max": 24.0, "step": 0.1, "tooltip": "Gain for audio_a in decibels (0 = unity, negative = quieter)."}),
            "gain_b_db": ("FLOAT", {"default": 0.0, "min": -60.0, "max": 24.0, "step": 0.1, "tooltip": "Gain for audio_b in decibels (0 = unity, negative = quieter)."}),
            "normalize": ("BOOLEAN", {"default": True, "tooltip": "Scale the mix down to 0.99 peak if the summed signal would clip."}),
        }}

    RETURN_TYPES = ("AUDIO", "FLOAT")
    RETURN_NAMES = ("audio", "seconds")
    OUTPUT_TOOLTIPS = ("Mixed/crossfaded AUDIO ready to save or preview.", "Output length in seconds.")
    FUNCTION = "run"
    CATEGORY = "audio/ace_music_flash"

    def run(self, audio_a, audio_b, mode, gain_a_db, gain_b_db, normalize):
        waveform = mix_waveforms(audio_a["waveform"], audio_a["sample_rate"],
                                 audio_b["waveform"], audio_b["sample_rate"],
                                 mode, gain_a_db, gain_b_db, normalize)
        return ({"waveform": waveform, "sample_rate": audio_a["sample_rate"]},
                waveform.shape[-1] / audio_a["sample_rate"])
