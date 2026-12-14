"""Continue an open ABC score, for example a transcribed hum."""
import torch

import comfy.model_management as mm
import comfy.ops
from .score import apply_plan_overrides, fill_plan, open_score, plan_for_score, score_metas
from .score_tools import clean_abc, trim_trailing_empty_bars


class AceFlashHumContinue:
    DESCRIPTION = "Continues an open ABC score \u2014 typically a SheetSage2 transcription of a hum \u2014 into a complete score, with a plan locked to the hum tempo, key and metre. The continuation is a fresh LM completion conditioned on your opening bars."
    @classmethod
    def INPUT_TYPES(cls):
        text = {"multiline": True, "default": ""}
        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "ACE Music Flash CLIP from CheckpointLoaderSimple (its LM writes plan/score/music tokens)."}),
                "hum_abc": ("STRING", {"multiline": True, "default": "", "tooltip": "Open score fragment: needs a K: line and at least one complete bar ending in |. Trailing empty bars are trimmed first when trim_silence_bars is on."}),
                "caption": ("STRING", {"multiline": True, "default": "", "tooltip": "Description of the full song you want around the hum. Song description (genre, voice, instruments, mood) the LM plans from."}),
                "lyrics": ("STRING", {"multiline": True, "default": "", "tooltip": "Full lyrics with [Section] tags. Lyrics with [Section] tags, sung lines one per line."}),
                "duration": ("FLOAT", {"default": 180.0, "min": 10.0, "max": 600.0, "tooltip": "Target total song length in seconds (should be well above the hum length)."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "Seed for plan generation and score continuation."}),
            },
            "optional": {
                "plan": ("STRING", {**text, "tooltip": "Supplied plan. Empty means generate one, then lock tempo/key/metre from the hum score."}),
                "loop_depth": ("INT", {"default": 2, "min": 1, "max": 20, "tooltip": "LM loop passes (passes through the shared core layers). Must match the Generate node for token-identical results."}),
                "max_abc_tokens": ("INT", {"default": 8192, "min": 1, "max": 8192,
                                           "tooltip": "Score continuation budget for the whole song."}),
                "trim_silence_bars": ("BOOLEAN", {"default": True,
                                                  "tooltip": "Drop trailing rest-only bars (from silence after the hum) before continuing."}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("abc", "plan")
    OUTPUT_TOOLTIPS = ("Completed ABC score (your head + LM continuation).", "Plan body (no <think> tags) with tempo/key/metre locked from the hum score.")
    FUNCTION = "run"
    CATEGORY = "model/conditioning/ace"

    def run(self, clip, hum_abc, caption, lyrics, duration, seed,
            plan="", loop_depth=2, max_abc_tokens=8192, trim_silence_bars=True):
        source = clean_abc(hum_abc)
        if trim_silence_bars:
            source = trim_trailing_empty_bars(source)
        head = open_score(source)
        model, tokens, device = plan_for_score(clip, head, caption, lyrics, duration, seed,
                                               plan=plan, loop_depth=loop_depth)

        with torch.inference_mode(), mm.cuda_device_context(device), comfy.ops.use_quantized_matmul(model, device):
            if plan.strip():
                body = plan.removeprefix("<think>").removesuffix("</think>").strip()
                body = apply_plan_overrides(body, {"duration": duration})
                body = apply_plan_overrides(body, score_metas(head))
            else:
                body = fill_plan(model, tokens, head)
            full_plan = f"<think>\n{body}\n</think>"

            prefix = tokens["chat"] + full_plan + "\n<abc>\n" + head
            ids = model._run_stage(tokens, prefix, "abc", max_abc_tokens, seed)
            tail = tokens["tokenizer"].lm.decode(ids, skip_special_tokens=False)

        score = head + tail.split("</abc>", 1)[0]
        if "</abc>" not in tail:
            score = score[:score.rfind("|") + 1] + "\n"
        return (score, body)
