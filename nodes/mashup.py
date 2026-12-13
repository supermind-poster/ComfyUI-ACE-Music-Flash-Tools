"""Mashups between two songs: swap, blend, splice or alternate their conditioning.

The music tokens fix melody, rhythm and structure, so blending only the
prompt/lyrics embeddings usually still sounds like the codes' song. The modes
that actually change what is heard:

- codes_from_first/second: tokens of one song, style/text of the other.
- blend_prompts: interpolated prompt+lyrics conditioning, codes of the first.
- splice_at_fraction: first part tokens of A, rest tokens of B (weight = cut point).
- alternate_sections: blocks of `section_seconds` alternate between A and B.
For splice/alternate, `prompt_source` picks whose prompt/lyrics conditioning
the DiT sees (first, second, or a blend by `weight`).
"""
import torch

from comfy.text_encoders import ace_music_flash as flash


def _clone_entry(entry):
    tensor, values = entry
    out = {}
    for key, value in values.items():
        out[key] = value.clone() if torch.is_tensor(value) else value
    return [tensor.clone() if torch.is_tensor(tensor) else tensor, out]


def _codes(entry):
    if not isinstance(entry, (list, tuple)) or len(entry) < 2 or "audio_codes" not in entry[1]:
        raise ValueError("Connect ACE Music Flash conditioning (it must carry audio_codes)")
    return entry[1]["audio_codes"]


def _blend(a, b, weight):
    # Conditioning tensors are [1, seq, width] (batch may also be absent).
    # Truncate to the shorter sequence, keep every other dimension identical.
    if a.ndim != b.ndim or a.ndim < 2 or a.shape[:-2] != b.shape[:-2] or a.shape[-1] != b.shape[-1]:
        raise ValueError(f"Cannot blend tensors of shapes {tuple(a.shape)} and {tuple(b.shape)}")
    length = min(a.shape[-2], b.shape[-2])
    a = torch.narrow(a, -2, 0, length)
    b = torch.narrow(b, -2, 0, length)
    return ((1.0 - weight) * a.float() + weight * b.float()).to(a.dtype)


def _blend_entry(a, b, weight):
    a[0] = _blend(a[0], b[0], weight)
    if "lyrics" in a[1] and "lyrics" in b[1]:
        a[1]["lyrics"] = _blend(a[1]["lyrics"], b[1]["lyrics"], weight)
    return a


def _as_rows(codes):
    return codes.unsqueeze(0) if codes.ndim == 1 else codes


def _splice_codes(a_codes, b_codes, fraction):
    a, b = _as_rows(a_codes), _as_rows(b_codes)
    if a.shape[0] != b.shape[0]:
        raise ValueError("Both songs must have the same code batch size")
    cut = int(round(fraction * min(a.shape[-1], b.shape[-1])))
    codes = torch.cat([a[:, :cut], b[:, cut:]], dim=1)
    return codes.reshape(a_codes.shape) if a_codes.ndim == 1 else codes


def _alternate_codes(a_codes, b_codes, section_seconds):
    a, b = _as_rows(a_codes), _as_rows(b_codes)
    if a.shape[0] != b.shape[0]:
        raise ValueError("Both songs must have the same code batch size")
    block = max(1, int(round(section_seconds * flash.FRAMES_PER_SECOND)))
    total = min(a.shape[-1], b.shape[-1])
    parts = []
    for start in range(0, total, block):
        source = a if (start // block) % 2 == 0 else b
        parts.append(source[:, start:min(start + block, total)])
    codes = torch.cat(parts, dim=1) if parts else a[:, :0]
    return codes.reshape(a_codes.shape) if a_codes.ndim == 1 else codes


def mashup_conditioning(first, second, mode, weight, section_seconds=8.0, prompt_source="first"):
    if not first or not second:
        raise ValueError("Connect both conditionings")
    a, b = _clone_entry(first[0]), _clone_entry(second[0])
    if mode == "codes_from_first":
        b[1]["audio_codes"], out = a[1]["audio_codes"], b
    elif mode == "codes_from_second":
        a[1]["audio_codes"], out = b[1]["audio_codes"], a
    elif mode == "blend_prompts":
        out = _blend_entry(a, b, weight)
        out[1]["audio_codes"] = a[1]["audio_codes"]
    elif mode in ("splice_at_fraction", "alternate_sections"):
        if prompt_source == "second":
            out = b
        elif prompt_source == "blend":
            out = _blend_entry(_clone_entry(first[0]), _clone_entry(second[0]), weight)
        else:
            out = a
        if mode == "splice_at_fraction":
            out[1]["audio_codes"] = _splice_codes(first[0][1]["audio_codes"], second[0][1]["audio_codes"], weight)
        else:
            out[1]["audio_codes"] = _alternate_codes(first[0][1]["audio_codes"], second[0][1]["audio_codes"], section_seconds)
    else:
        raise ValueError(f"Unknown mashup mode {mode}")
    return out


class AceFlashMashup:
    DESCRIPTION = "Fuses two songs at conditioning level. Music tokens fix melody, rhythm and arrangement, so prompt blending alone barely changes the render; the audible modes are token swaps, splice_at_fraction (A then B) and alternate_sections (A/B blocks). prompt_source picks whose prompt+lyrics the DiT sees in splice/alternate modes."
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "first": ("CONDITIONING", {"tooltip": "Codes source in codes_from_first/blend_prompts; style source in codes_from_second."}),
            "second": ("CONDITIONING", {"tooltip": "Second song\u0027s conditioning, from its own Generate Music node."}),
            "mode": (["codes_from_first", "codes_from_second", "blend_prompts",
                      "splice_at_fraction", "alternate_sections"],
                     {"tooltip": "codes_from_*: one song's tokens with the other's style. blend_prompts: interpolated prompt/lyrics, first song's tokens. splice_at_fraction: A up to the weight cut, then B. alternate_sections: A/B blocks of section_seconds."}),
            "weight": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                                 "tooltip": "blend_prompts: 0 = first, 1 = second (truncated to shorter). splice_at_fraction: cut point as a fraction of the overlap."}),
            "section_seconds": ("FLOAT", {"default": 8.0, "min": 0.04, "max": 600.0, "step": 0.04,
                                          "tooltip": "alternate_sections only: length of each A/B block."}),
            "prompt_source": (["first", "second", "blend"],
                              {"tooltip": "Splice/alternate only: whose prompt+lyrics conditioning the DiT sees."}),
        }}

    RETURN_TYPES = ("CONDITIONING", "FLOAT")
    RETURN_NAMES = ("conditioning", "seconds")
    OUTPUT_TOOLTIPS = ("Hybrid conditioning for one KSampler pass.", "Length of the resulting token stream in seconds (use for Empty Latent Audio).")
    FUNCTION = "run"
    CATEGORY = "model/conditioning/ace"

    def run(self, first, second, mode, weight, section_seconds=8.0, prompt_source="first"):
        out = mashup_conditioning(first, second, mode, weight, section_seconds, prompt_source)
        seconds = _codes(out).shape[-1] / flash.FRAMES_PER_SECOND
        return ([out], seconds)
