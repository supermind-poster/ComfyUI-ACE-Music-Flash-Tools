"""Keep the first N seconds of a song and write the rest again."""
from .token_edit import edit_conditioning


class AceFlashRetake:
    DESCRIPTION = "Keeps the first keep_seconds of a generated song token-exact and writes the rest again with a new seed \u2014 the \u0027great intro, wrong ending\u0027 fix. Compatibility alias of Edit Tokens in to-the-end mode."
    @classmethod
    def INPUT_TYPES(cls):
        seed = {"default": 0, "min": 0, "max": 0xffffffffffffffff}
        text = {"multiline": True, "default": ""}
        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "ACE Music Flash CLIP from CheckpointLoaderSimple (its LM writes plan/score/music tokens)."}),
                "source": ("CONDITIONING", {"tooltip": "Song to retake (from Generate Music); must carry audio_codes."}),
                "caption": ("STRING", {**text, "tooltip": "Same as the source generation. Song description (genre, voice, instruments, mood) the LM plans from."}),
                "lyrics": ("STRING", {**text, "tooltip": "Same as the source generation. Lyrics with [Section] tags, sung lines one per line."}),
                "duration": ("FLOAT", {"default": 180.0, "min": 0.08, "max": 600.0, "tooltip": "Target total length in seconds."}),
                "original_seed": ("INT", {**seed, "tooltip": "Seed the source song was generated with. Do not change it between original and retake runs."}),
                "retake_seed": ("INT", {**seed, "default": 1, "control_after_generate": True, "tooltip": "Seed for the new ending. Change only this to try other endings."}),
                "keep_seconds": ("FLOAT", {"default": 30.0, "min": 0.0, "max": 600.0, "step": 0.08, "tooltip": "Seconds preserved token-exactly from the source song."}),
                "use_abc": ("BOOLEAN", {"default": False, "tooltip": "Whether the source song was generated with an ABC score."}),
            },
            "optional": {
                "plan": ("STRING", {**text, "tooltip": "Original plan from Generate ABC / Plan Lock (strongly recommended for token-identical edits)."}),
                "abc": ("STRING", {**text, "tooltip": "Original ABC score if the source song used one (from Generate ABC)."}),
                "loop_depth": ("INT", {"default": 2, "min": 1, "max": 20, "tooltip": "LM loop passes (passes through the shared core layers). Must match the Generate node for token-identical results."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "FLOAT")
    RETURN_NAMES = ("conditioning", "seconds")
    OUTPUT_TOOLTIPS = ("Retaken conditioning (kept prefix token-identical).", "Resulting length in seconds \u2014 wire to Empty Latent Audio.")
    FUNCTION = "run"
    CATEGORY = "model/conditioning/ace"

    def run(self, clip, source, caption, lyrics, duration, original_seed, retake_seed,
            keep_seconds, use_abc, plan="", abc="", loop_depth=2):
        return edit_conditioning(clip, source, caption, lyrics, duration, original_seed, retake_seed,
                                 keep_seconds, 0.0, use_abc, plan, abc, loop_depth)
