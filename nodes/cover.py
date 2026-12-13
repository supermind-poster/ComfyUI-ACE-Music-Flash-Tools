"""Prepare a transcribed score and a matching plan for a cover."""
import torch

import comfy.model_management as mm
import comfy.ops

from .score import fill_plan, plan_for_score, apply_plan_overrides, score_metas
from .score_tools import clean_abc, estimate_seconds


class AceFlashCoverPrep:
    DESCRIPTION = "Prepares a cover: cleans the reference score and builds a plan for the NEW song with tempo, key and metre locked to the reference score. Connect abc + plan to Generate Music in supplied-plan mode. Turn lock_metas off for a looser, approximate cover."
    @classmethod
    def INPUT_TYPES(cls):
        text = {"multiline": True, "default": ""}
        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "ACE Music Flash CLIP from CheckpointLoaderSimple (its LM writes plan/score/music tokens)."}),
                "abc": ("STRING", {**text, "tooltip": "Reference score (SheetSage2 output or hand-written). Cleaned before use."}),
                "caption": ("STRING", {**text, "tooltip": "NEW song description (style, voice, instruments) \u2014 this is what changes. Song description (genre, voice, instruments, mood) the LM plans from."}),
                "lyrics": ("STRING", {**text, "tooltip": "NEW lyrics to sing over the reference melody. Lyrics with [Section] tags, sung lines one per line."}),
                "duration": ("FLOAT", {"default": 180.0, "min": 0.08, "max": 600.0, "tooltip": "Target length in seconds. Ignored when auto_duration estimates it from the score."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Seed. Keep the same seed (and plan/abc/loop_depth) as the original generation for token-identical results."}),
            },
            "optional": {
                "plan": ("STRING", {**text, "tooltip": "Supplied plan. Empty means generate one from the new caption and lyrics."}),
                "loop_depth": ("INT", {"default": 2, "min": 1, "max": 20, "tooltip": "LM loop passes (passes through the shared core layers). Must match the Generate node for token-identical results."}),
                "lock_metas": ("BOOLEAN", {"default": True,
                                           "tooltip": "Overwrite tempo, key and metre in the plan with the reference score's values."}),
                "auto_duration": ("BOOLEAN", {"default": False,
                                              "tooltip": "Use the score length (bars x metre at its tempo) instead of the duration widget."}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "FLOAT")
    RETURN_NAMES = ("abc", "plan", "seconds")
    OUTPUT_TOOLTIPS = ("Cleaned reference score for Generate Music.", "Plan body (no <think> tags) with metas locked from the score.", "Estimated score length in seconds (bars x metre at score tempo).")
    FUNCTION = "run"
    CATEGORY = "model/conditioning/ace"

    def run(self, clip, abc, caption, lyrics, duration, seed,
            plan="", loop_depth=2, lock_metas=True, auto_duration=False):
        abc = clean_abc(abc)
        if not abc.strip():
            raise ValueError("The score is empty")
        estimated = estimate_seconds(abc)
        if auto_duration and estimated > 0:
            duration = min(max(estimated, 0.08), 600.0)
        model, tokens, device = plan_for_score(clip, abc, caption, lyrics, duration, seed,
                                               plan=plan, loop_depth=loop_depth)
        with torch.inference_mode(), mm.cuda_device_context(device), comfy.ops.use_quantized_matmul(model, device):
            if plan.strip():
                full, _meta = model._plan(tokens)
                body = full.removeprefix("<think>").removesuffix("</think>").strip()
                if lock_metas:
                    body = apply_plan_overrides(body, score_metas(abc))
            else:
                body = fill_plan(model, tokens, abc, lock_metas=lock_metas)
        return (abc, body, estimated)
