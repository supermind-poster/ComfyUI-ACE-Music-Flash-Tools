"""Replace the sung words while keeping the song's music tokens untouched.

The conditioning carries the lyrics as a separate embedding next to the audio
codes, so new words can be encoded with the lyrics tower and swapped in. The
melody, rhythm and arrangement stay exactly as generated; only what the DiT
hears as text changes. The prompt conditioning and the codes are not touched.
"""
import re

import torch
import yaml

import comfy.model_management as mm
import comfy.ops
from comfy.text_encoders import ace_music_flash as flash
from node_helpers import conditioning_set_values

from .score import prepare_clip

_UNKNOWN = ("", "unknown", "und", "zxx", "none", "null", "n/a")


def lyric_language(lyrics, plan, override=""):
    words = re.sub(r"\[[^\]]*\]", " ", lyrics).strip()
    if not words:
        return "zxx"
    language = override.strip()
    if not language and plan:
        try:
            meta = yaml.safe_load(plan.removeprefix("<think>").removesuffix("</think>").strip()) or {}
        except yaml.YAMLError:
            meta = {}
        language = str(meta.get("language") or "").split(",")[0].strip()
    return language if language.lower() not in _UNKNOWN else "en"


class AceFlashReplaceLyrics:
    DESCRIPTION = "Replaces the sung words of an already-generated song without touching its music tokens: encodes the new lyrics with the lyrics tower and swaps only that embedding in the conditioning. Melody, rhythm and arrangement stay token-identical; only what the DiT hears as text changes."
    @classmethod
    def INPUT_TYPES(cls):
        text = {"multiline": True, "default": ""}
        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "ACE Music Flash CLIP from CheckpointLoaderSimple (its LM writes plan/score/music tokens). Its lyrics tower/tokenizer encodes the new words."}),
                "source": ("CONDITIONING", {"tooltip": "Conditioning from Generate Music whose lyrics embedding will be replaced. Prompt and audio codes stay untouched."}),
                "lyrics": ("STRING", {**text, "tooltip": "NEW lyrics with [Section] tags. Keep line lengths close to the originals or vocals may rush/drag."}),
            },
            "optional": {
                "plan": ("STRING", {**text, "tooltip": "Optional plan from Generate ABC / Plan Lock. Only its language line is read."}),
                "language": ("STRING", {"default": "", "tooltip": "Language code override, e.g. en, ru, ja. Empty means: plan language, else en (zxx for an instrumental)."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "FLOAT")
    RETURN_NAMES = ("conditioning", "seconds")
    OUTPUT_TOOLTIPS = ("Conditioning with replaced lyrics embedding (same prompt and audio codes).", "Song length in seconds from the unchanged audio codes.")
    FUNCTION = "run"
    CATEGORY = "model/conditioning/ace"

    def run(self, clip, source, lyrics, plan="", language=""):
        model = clip.cond_stage_model
        if not hasattr(model, "lyrics_encoder") or not source or "audio_codes" not in source[0][1]:
            raise ValueError("Connect the CLIP and conditioning of ACE Music Flash")
        tokens = clip.tokenize("", lyrics=lyrics, duration=1.0, seed=0, plan=plan)
        _model, device = prepare_clip(clip, tokens)
        device = torch.device(device)
        dtype = torch.bfloat16 if mm.should_use_bf16(device) else torch.float32
        lyric = f"# Languages\n{lyric_language(lyrics, plan, language)}\n\n# Lyric\n{lyrics}<|endoftext|>\n"
        ids = clip.tokenizer.dit.encode(lyric, add_special_tokens=False).ids[:2048]
        with torch.inference_mode(), mm.cuda_device_context(device), comfy.ops.use_quantized_matmul(model, device):
            embedding = model.lyrics_encoder(torch.tensor([ids], device=device), dtype=dtype)[0]
        conditioning = conditioning_set_values(source, {"lyrics": embedding})
        seconds = source[0][1]["audio_codes"].shape[-1] / flash.FRAMES_PER_SECOND
        return (conditioning, seconds)
