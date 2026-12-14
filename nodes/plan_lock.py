"""Build a plan with locked tempo, key, metre and duration.

Words in the caption only hint at tempo and key; the plan lines are what the
score and music stages actually follow. This node generates a plan (or accepts
a supplied one) and then overwrites the lines you lock, from explicit widgets
or from the reference score. That is the precision lever for covers, remixes
and any generation where the tempo or key must not drift.
"""
import re

import torch

import comfy.model_management as mm
import comfy.ops

from .score import apply_plan_overrides, prepare_clip, score_metas


class AceFlashPlanLock:
    DESCRIPTION = "Generates (or accepts) an LM plan and hard-locks its tempo, keyscale, timesignature and duration lines \u2014 from explicit widgets or from a reference score. The plan lines are what the score and music stages actually follow, so locking them is the precision lever for covers, remixes and any generation where tempo or key must not drift."
    @classmethod
    def INPUT_TYPES(cls):
        text = {"multiline": True, "default": ""}
        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "ACE Music Flash CLIP from CheckpointLoaderSimple (its LM writes plan/score/music tokens)."}),
                "caption": ("STRING", {**text, "tooltip": "Song description (genre, voice, instruments, mood) the LM plans from."}),
                "lyrics": ("STRING", {**text, "tooltip": "Lyrics with [Section] tags, sung lines one per line."}),
                "duration": ("FLOAT", {"default": 180.0, "min": 0.08, "max": 600.0, "step": 0.04, "tooltip": "Target length in seconds, written into the plan when lock_duration is on."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Seed. Keep the same seed (and plan/abc/loop_depth) as the original generation for token-identical results."}),
            },
            "optional": {
                "plan": ("STRING", {**text, "tooltip": "Supplied plan (without <think> tags). Empty means generate one from caption and lyrics."}),
                "abc": ("STRING", {**text, "tooltip": "Reference score. Its tempo, key and metre fill the locks you leave unset."}),
                "bpm": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 400.0, "step": 0.1,
                                  "tooltip": "Lock tempo. 0 = unset (score tempo if use_score_metas, else free)."}),
                "keyscale": ("STRING", {"default": "", "tooltip": "Lock key, spelled like B♭ minor or F# major. Empty = unset."}),
                "timesignature": ("INT", {"default": 0, "min": 0, "max": 12,
                                          "tooltip": "Lock beats per bar. 0 = unset."}),
                "use_score_metas": ("BOOLEAN", {"default": True,
                                                "tooltip": "Fill unset locks from the abc input (tempo, key, metre)."}),
                "lock_duration": ("BOOLEAN", {"default": True,
                                              "tooltip": "Write the duration widget into the plan. Off keeps a supplied plan's duration."}),
                "loop_depth": ("INT", {"default": 2, "min": 1, "max": 20,
                                       "tooltip": "LM loop passes. Must match the Generate node for token-identical plans."}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("plan",)
    OUTPUT_TOOLTIPS = ("Plan body without <think> tags. Connect to Generate Music / Generate ABC supplied-plan mode.",)
    FUNCTION = "run"
    CATEGORY = "model/conditioning/ace"

    def run(self, clip, caption, lyrics, duration, seed, plan="", abc="",
            bpm=0.0, keyscale="", timesignature=0, use_score_metas=True,
            lock_duration=True, loop_depth=2):
        tokens = clip.tokenize(caption, lyrics=lyrics, duration=duration, seed=seed, plan=plan,
                               loop_depth=loop_depth)
        model, device = prepare_clip(clip, tokens)
        # Core's _plan always writes tokens["duration"] into the plan, so to keep
        # the supplied plan's duration it has to be put there beforehand.
        if not lock_duration:
            own = re.search(r"(?m)^duration:\s*(\d+(?:\.\d+)?)\s*$", plan)
            if own:
                tokens["duration"] = float(own[1])
        with torch.inference_mode(), mm.cuda_device_context(device), comfy.ops.use_quantized_matmul(model, device):
            full, _meta = model._plan(tokens)
        body = full.removeprefix("<think>").removesuffix("</think>").strip()

        overrides = {}
        if use_score_metas and abc.strip():
            overrides.update(score_metas(abc))
        if bpm > 0:
            overrides["bpm"] = bpm
        if keyscale.strip():
            overrides["keyscale"] = keyscale.strip()
        if timesignature > 0:
            overrides["timesignature"] = timesignature
        body = apply_plan_overrides(body, overrides)
        return (body,)
