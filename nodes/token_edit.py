"""Edit a song at the music-token level: retake the ending or replace a section.

The language model writes 25 music tokens per second. Forcing a known token
prefix and letting the model continue from it keeps everything before the
edit point token-identical: a retake from second X, or a section swapped
between two kept regions with the original suffix spliced back on.
"""
import torch

from comfy.text_encoders import ace_music_flash as flash
from comfy_extras.nodes_ace import flash_sampling

from .flash_music import generate_music_stage

MUSIC_DEFAULTS = {"music_temperature": 1.0, "music_top_k": 100, "music_top_p": 0.95,
                  "music_repetition_penalty": 1.2, "music_penalty_window": 50}


def edit_conditioning(clip, source, caption, lyrics, duration, original_seed, edit_seed,
                      start_seconds, end_seconds, use_abc, plan="", abc="",
                      loop_depth=2, sampling_widgets=None):
    model = clip.cond_stage_model
    if not hasattr(model, "_run_stage") or not source or "audio_codes" not in source[0][1]:
        raise ValueError("Connect the CLIP and conditioning of ACE Music Flash")

    fps = flash.FRAMES_PER_SECOND
    old = source[0][1]["audio_codes"][0].tolist()
    start = min(max(int(round(start_seconds * fps)), 0), len(old))
    kept = old[:start]
    if end_seconds <= start_seconds:
        end = len(old)
        segment = None
    else:
        end = min(max(int(round(end_seconds * fps)), start), len(old))
        segment = end - start
    suffix = old[end:]
    total = max(1, int(duration * fps))

    run_stage = model._run_stage

    def run_with_prefix(tokens, prefix, stage, limit, seed, sampling=None):
        # Plan, score and prompt/lyrics encoding stay with the original seed;
        # only the music continuation after the kept prefix is new.
        if stage != "music":
            return run_stage(tokens, prefix, stage, limit, seed, sampling)
        device = torch.device(model.execution_device)
        dtype = torch.bfloat16 if flash.mm.should_use_bf16(device) else torch.float32
        tokenizer = tokens["tokenizer"].lm
        ids = tokenizer.encode(prefix, add_special_tokens=False).ids
        ids += [flash.MUSIC_START + code for code in kept]
        want = segment if segment is not None else max(1, total - len(kept))
        # Fixed-length music stage: a stop token would otherwise shorten the
        # continuation and shift the spliced suffix earlier than requested.
        new = generate_music_stage(model.lm, ids, want, (edit_seed + 1) % (2 ** 64),
                                   device, dtype, tokenizer,
                                   tokens.get("sampling", {}).get("music"),
                                   tokens.get("loop_depth", loop_depth))
        if len(new) < want:
            new = list(new) + [new[-1] if new else 0] * (want - len(new))
        return kept + new + suffix

    widgets = dict(MUSIC_DEFAULTS)
    if sampling_widgets:
        widgets.update({key: value for key, value in sampling_widgets.items() if value is not None})
    tokens = clip.tokenize(caption, lyrics=lyrics, duration=duration, seed=original_seed, plan=plan,
                           use_abc=use_abc or bool(abc.strip()), abc=abc,
                           sampling=flash_sampling(widgets, "music", "plan", "abc"), loop_depth=loop_depth)

    had_own = "_run_stage" in vars(model)
    previous = vars(model).get("_run_stage")
    model._run_stage = run_with_prefix
    try:
        with torch.inference_mode():
            conditioning = clip.encode_from_tokens_scheduled(tokens)
    finally:
        if had_own:
            model._run_stage = previous
        else:
            del model._run_stage
    return (conditioning, conditioning[0][1]["audio_codes"].shape[-1] / fps)


class AceFlashTokenEdit:
    DESCRIPTION = "Edits a generated song at the music-token level (25 tokens per second): tokens before start_seconds are forced exactly from the source, then the LM continues with a new seed. With end_seconds greater than start it replaces only that span and splices the original suffix back; otherwise it rewrites to the end (retake)."
    @classmethod
    def INPUT_TYPES(cls):
        seed = {"default": 0, "min": 0, "max": 0xffffffffffffffff}
        text = {"multiline": True, "default": ""}
        advanced = lambda default, **kw: {"default": default, "advanced": True, **kw}
        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "ACE Music Flash CLIP from CheckpointLoaderSimple (its LM writes plan/score/music tokens)."}),
                "source": ("CONDITIONING", {"tooltip": "Conditioning of the song to edit (must carry audio_codes)."}),
                "caption": ("STRING", {**text, "tooltip": "Must match the source generation (plus intended changes). Song description (genre, voice, instruments, mood) the LM plans from."}),
                "lyrics": ("STRING", {**text, "tooltip": "Must match the source generation (plus intended changes). Lyrics with [Section] tags, sung lines one per line."}),
                "duration": ("FLOAT", {"default": 180.0, "min": 0.08, "max": 600.0, "step": 0.04, "tooltip": "Target total length in seconds."}),
                "original_seed": ("INT", {**seed, "tooltip": "Seed the source song was generated with."}),
                "edit_seed": ("INT", {**seed, "default": 1, "control_after_generate": True, "tooltip": "Seed for the new material only."}),
                "start_seconds": ("FLOAT", {"default": 30.0, "min": 0.0, "max": 600.0, "step": 0.04,
                                            "tooltip": "Keep the source tokens before this point exactly."}),
                "end_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 600.0, "step": 0.04,
                                          "tooltip": "Replace up to this point, then splice the original suffix back. 0 (or <= start) means replace to the end (retake)."}),
                "use_abc": ("BOOLEAN", {"default": False, "tooltip": "Whether the source song was generated with an ABC score. Turn on when plan/abc are wired from the original generation."}),
            },
            "optional": {
                "plan": ("STRING", {**text, "tooltip": "Original plan from Generate ABC / Plan Lock (strongly recommended for token-identical edits)."}),
                "abc": ("STRING", {**text, "tooltip": "Original ABC score if the source song used one (from Generate ABC)."}),
                "loop_depth": ("INT", {"default": 2, "min": 1, "max": 20, "tooltip": "LM loop passes (passes through the shared core layers). Must match the Generate node for token-identical results."}),
                "music_temperature": ("FLOAT", advanced(MUSIC_DEFAULTS["music_temperature"], min=0.05, max=2.0, step=0.05, tooltip="Music-token sampling temperature (1.0 = native default).")),
                "music_top_k": ("INT", advanced(MUSIC_DEFAULTS["music_top_k"], min=1, max=1000, tooltip="Music sampling: keep only the top-k candidate tokens (native default 100).")),
                "music_top_p": ("FLOAT", advanced(MUSIC_DEFAULTS["music_top_p"], min=0.01, max=1.0, step=0.01, tooltip="Music sampling: nucleus (top-p) threshold (native default 0.95).")),
                "music_repetition_penalty": ("FLOAT", advanced(MUSIC_DEFAULTS["music_repetition_penalty"], min=1.0, max=2.0, step=0.005, tooltip="Penalty for repeating recent music tokens (1.0 = off, native default 1.2).")),
                "music_penalty_window": ("INT", advanced(MUSIC_DEFAULTS["music_penalty_window"], min=0, max=100, tooltip="How many recent music tokens the repetition penalty looks at (0 = off, native default 50).")),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "FLOAT")
    RETURN_NAMES = ("conditioning", "seconds")
    OUTPUT_TOOLTIPS = ("Edited conditioning with token-exact prefix (and suffix in section mode).", "Resulting length in seconds \u2014 wire to Empty Latent Audio.")
    FUNCTION = "run"
    CATEGORY = "model/conditioning/ace"

    def run(self, clip, source, caption, lyrics, duration, original_seed, edit_seed,
            start_seconds, end_seconds, use_abc, plan="", abc="", loop_depth=2, **sampling_widgets):
        return edit_conditioning(clip, source, caption, lyrics, duration, original_seed, edit_seed,
                                 start_seconds, end_seconds, use_abc, plan, abc, loop_depth,
                                 sampling_widgets)
