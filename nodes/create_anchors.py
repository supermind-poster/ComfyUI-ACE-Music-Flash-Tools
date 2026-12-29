"""Create Anchors: segments in -> anchor text out.

Every segment boundary (and the track end) needs a short transition anchor in the
'### N' notation the Accompaniment node's seamless mode consumes: '### 2' opens
segment 2, '### end' closes the track, each with 'V: Vocal' / 'V: Ins' bars.
Key and tempo come from the segment lines themselves. Each anchor takes one of
two sources:

  1. a recorded/loaded fragment — the tile UI's Record (microphone) / Load (file)
     button uploads the clip and the hidden `supplied` widget maps it per anchor
     ("2:ace_anchors/x.webm;end:..."); SheetSage2 (`audio_encoder`) transcribes it
     to ABC and it is trimmed to exactly `bars` bars (excess cut, shortfall rests);
  2. auto — the LM writes a transition bridge at every anchor without a fragment
     (the same bridges as seamless `auto_anchors`; needs `clip`).

The output is one STRING in '### N' notation, wireable straight into
AceFlashAccompaniment's `anchors` input (seamless mode). Deterministic: same
segments/fragments/seed -> same text.

The node is deliberately NOT an output node: it is never launched on its own, so a launch
never triggers SheetSage2 or the LM. The tile UI's "⟳ Segments" button parses the node's
standard multiline `segments_text` widget (or a wired `segments` input, including text
primitives and stored planner outputs) and rebuilds the anchor tiles client-side without
running the node or any model. When the node does execute (as a dependency of a generator),
it returns the resolved `segments` and `anchors` as UI output, which syncs a wired
planner's text back into the tile UI. The node builds the real anchors only when a
workflow runs and a generator consumes its `anchors` output, so SheetSage2 runs only there
and in the tile UI's Listen button (mechanical preview of one fragment). The internal
`mode` widget ('auto' default) still lets an executed node skip model work and emit rest
anchors when no generator is connected.
"""
import os

import folder_paths
import torch

import comfy.model_management as mm
import comfy.ops

from comfy_extras.nodes_ace import flash_sampling
from comfy_extras.nodes_audio import load as load_audio_file

from .accompaniment import _abc_key, _chunk_plan, parse_segments
from .score import prepare_clip
from .seamless import BRIDGE_BARS, VOICES, block, generate_anchors, parse_anchors, parse_bars

# Same scene-arc segments the Accompaniment node ships with, so the node is
# launchable out of the box and the tile UI shows anchors immediately; replace
# with your own lines (or link them from the Segment Planner).
SEGMENTS_DEFAULT = "\n".join([
    "36.1;96;C minor;Tense cinematic underscore, low pulsing strings and deep drone on C, ticking percussion like a countdown clock, steadily rising suspense, instrumental only, no vocals, no singing",
    "84.9;96;C minor;Same pulsing strings, C drone and ticking percussion as before, denser ostinato into urgent crisis, heavy taiko hits and brass stabs, ends on an Eb major chord, instrumental only, no vocals, no singing",
    "130.2;96;Eb major;Same string body pivoting through the Eb major chord into the relative major, dramatic tension turning to fragile hope, solo piano over the dark drone, hesitant then determined swell, instrumental only, no vocals, no singing",
    "184.6;96;Eb major;Same piano and drone easing back, suspense and dread, sparse piano notes and tremolo strings like a storm front, distant pulsing rhythm, ends on a Bb major dominant chord, instrumental only, no vocals, no singing",
    "239.4;96;Eb major;Same strings and piano opening out through the Bb dominant back to Eb major, triumphant resolution, warm heroic brass and soaring strings, calm confident landing mood, emotional release, instrumental only, no vocals, no singing",
])


def trim_bars(bars, count):
    """Exactly `count` bars per voice: excess cut, shortfall padded with rests."""
    out = {}
    for voice in VOICES:
        seq = list(bars.get(voice, []))[:count]
        out[voice] = seq + ["Z"] * (count - len(seq))
    return out


def parse_supplied(text):
    """'2:ace_anchors/x.webm;end:ace_anchors/y.webm' -> {2: '...', 'end': '...'}."""
    supplied = {}
    for line in (text or "").replace(";", "\n").split("\n"):
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, _, name = line.partition(":")
        key, name = key.strip(), name.strip()
        if not name:
            continue
        supplied["end" if key == "end" else int(key)] = name
    return supplied


def anchors_text(anchors):
    """{key: bars} -> '### N' notation (round-trips through parse_anchors)."""
    keys = sorted(k for k in anchors if k != "end")
    if "end" in anchors:
        keys.append("end")
    return "\n".join(f"### {k}\n" + block(anchors[k]) for k in keys) + "\n"


def _input_path(name):
    """Resolve a supplied file name inside ComfyUI/input (no escaping)."""
    input_dir = os.path.normpath(folder_paths.get_input_directory())
    path = os.path.normpath(os.path.join(input_dir, name))
    if not path.startswith(input_dir + os.sep):
        raise ValueError(f"Supplied fragment '{name}' escapes the ComfyUI input directory.")
    if not os.path.isfile(path):
        raise ValueError(f"Supplied fragment '{name}' not found in ComfyUI/input.")
    return path


def abc_text(value):
    """SheetSage2's generate_abc returns a list of ABC strings (one per batch);
    accept both that and a plain string."""
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    return value if isinstance(value, str) else str(value or "")


def _is_sole_output_target():
    """True when this node is the ONLY queued output node — i.e. the user pressed its own
    run/queue button (ComfyUI then sends partial_execution_targets=[this node], so nothing
    downstream executes). False when it runs as part of a larger prompt or as a dependency
    of another output (real generation). None when the execution context is unavailable
    (API queue, unit tests) — callers then fall back to 'generate'."""
    try:
        from comfy_execution.utils import get_executing_context
        from server import PromptServer
        ctx = get_executing_context()
        if ctx is None or PromptServer is None or getattr(PromptServer, "instance", None) is None:
            return None
        running, _queued = PromptServer.instance.prompt_queue.get_current_queue_volatile()
        targets = None
        for item in running:
            # queue item = (number, prompt_id, prompt, extra_data, outputs_to_execute, sensitive)
            if len(item) >= 5 and item[1] == ctx.prompt_id:
                targets = item[4]
                break
        if targets is None:
            return None
        return set(targets) == {ctx.node_id}
    except Exception:
        return None


def _resolve_mode(mode):
    """'load' -> parse the segments only (no SheetSage, no LM); 'generate' -> build the real
    anchors. 'auto' decides from the execution context: the node's own run button (sole output
    target) is a load; anything else — a wired generator, the API, tests — is a generate."""
    if mode == "generate":
        return "generate"
    if mode == "load":
        return "load"
    return "load" if _is_sole_output_target() is True else "generate"


class AceFlashCreateAnchors:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # A standard ComfyUI multiline text widget (not an HTML field): edit it
                # directly in the node, or connect the optional `segments` input below.
                "segments_text": ("STRING", {"multiline": True, "default": SEGMENTS_DEFAULT,
                    "tooltip": "The same segment lines as AceFlashAccompaniment ('end_seconds;bpm;[keyscale;]caption', last end = track length). Key and tempo are read from these lines. One anchor is produced at every segment boundary ('### 2'.. '### N') plus the closing '### end'. Edit this multiline field directly, or connect the optional segments input (it overrides this field when connected)."}),
            },
            "optional": {
                "segments": ("STRING", {"forceInput": True,
                    "tooltip": "Optional segment lines input, e.g. from AceFlashSegmentPlanner. When connected it overrides the segments_text field."}),
                "clip": ("CLIP", {"tooltip": "Text LLM (Qwen3.5-9B CLIP) that auto-writes a transition bridge at every anchor without a recorded fragment — the same bridges as seamless auto_anchors, conditioned on the segment each anchor opens (caption/plan + key/tempo changes). Connect it whenever some anchors have no fragment; if every anchor has a fragment, it is not needed."}),
                "audio_encoder": ("AUDIO_ENCODER", {"tooltip": "SheetSage2 encoder (AudioEncoderLoader with sheetsage2.safetensors) that transcribes the recorded/loaded fragments to ABC. Required whenever any anchor has a fragment (the tile UI's Record/Load)."}),
                "supplied": ("STRING", {"default": "",
                    "tooltip": "Per-anchor fragment files in ComfyUI/input, written by the tile UI: '2:ace_anchors/x.webm;end:ace_anchors/y.webm'. Transcribed by SheetSage2 and trimmed to `bars` bars."}),
                "bars": ("INT", {"default": BRIDGE_BARS, "min": 1, "max": 8,
                    "tooltip": "Bars per anchor (BRIDGE_BARS = 2). Recorded fragments are trimmed to exactly this many bars (excess cut, shortfall rests); auto bridges are this long too."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True,
                    "tooltip": "Seed for the auto-generated bridges (deterministic: same seed -> same anchors)."}),
                "mode": ("STRING", {"default": "auto",
                    "tooltip": "Internal. 'load' = parse the segments only (the node's run button with the anchors output disconnected: no SheetSage2, no LM — the anchors are rests). 'generate' = build the real anchors (SheetSage2 transcribes the fragments, the LM writes the bridges). The tile UI sets this automatically from whether the anchors output is wired into a generator; 'auto' decides from the execution context."}),
            },
        }

    DESCRIPTION = ("Builds the seam anchors for AceFlashAccompaniment (seamless mode) from the segment plan: "
                   "one '### N' transition per boundary plus '### end'. Key and tempo come from the segment lines. "
                   "Each anchor takes either a fragment recorded/loaded per anchor in the tile UI (transcribed by "
                   "SheetSage2 and trimmed to exactly `bars` bars) or an LM-written bridge (needs `clip`). Outputs "
                   "the whole anchor text as one STRING, wireable straight into the generation node.")
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("anchors", "segments")
    OUTPUT_TOOLTIPS = (
        "Anchor text in '### N' notation ('### 2' / '### end' + V: Vocal / V: Ins bars), ready to wire into AceFlashAccompaniment's anchors input (seamless mode).",
        "Resolved segment lines the node parsed (end_seconds;bpm;[keyscale;]caption) — pass them on or reuse them in other nodes.")
    FUNCTION = "run"
    CATEGORY = "audio/ace_music_flash"
    # Deliberately NOT an output node: the node is never launched on its own (no run button,
    # so no ABC/model work is triggered by a launch). The tile UI's "⟳ Segments" button loads
    # and parses the segments client-side; the node builds the anchors only when a workflow
    # runs and a generator consumes its output.

    def _transcribe(self, audio_encoder, audio, bars, label):
        """SheetSage2 ABC -> exactly `bars` bars per voice (excess cut, rests pad)."""
        if audio_encoder is None:
            raise ValueError(f"Anchor '{label}': the recorded fragment needs SheetSage2 — connect an "
                             "AudioEncoderLoader (sheetsage2.safetensors) to the audio_encoder input.")
        wave = audio["waveform"]
        if wave.ndim == 1:
            wave = wave[None, None]
        elif wave.ndim == 2:
            wave = wave[None]
        abc = audio_encoder.generate_abc(wave, audio["sample_rate"], melody_only=False)
        got = parse_bars(abc_text(abc))
        if not any(got.get(v) for v in VOICES):
            raise ValueError(f"Anchor '{label}': SheetSage2 found no melody in the recorded fragment.")
        return trim_bars(got, bars)

    def run(self, segments_text=SEGMENTS_DEFAULT, clip=None, audio_encoder=None,
            supplied="", bars=BRIDGE_BARS, seed=42, mode="auto", segments=None):
        # A wired `segments` input overrides the native multiline `segments_text` field.
        wired = segments if isinstance(segments, str) else ""
        field = segments_text if isinstance(segments_text, str) else str(segments_text or "")
        segments = wired if wired.strip() else field
        # A huge total disables the clamp (there is no voice track here); the real
        # total is the last segment's end, as the planner writes it.
        chunks = parse_segments(segments, 1e9)
        n = len(chunks)
        keys = list(range(2, n + 1)) + ["end"]

        # LOAD mode — the node's own run/queue button (segments in -> tiles out): only parse
        # the segments. No SheetSage2, no LM, no fragment decoding — nothing is generated. The
        # anchors are rests so the output stays valid '### N' text. The real anchors are built
        # in generate mode, when the anchors output is wired into a generator (the tile UI sets
        # `mode` from the connection, and 'auto' detects the node's own run button).
        if _resolve_mode(mode) == "load":
            anchors = {k: trim_bars({}, bars) for k in keys}
            print(f"[ACE CreateAnchors] load mode: {n} segments -> {len(keys)} anchors (rests, no models). "
                  "Wire the anchors output into a generator to build the real anchors.")
            text = anchors_text(anchors)
            return {"ui": {"segments": [segments], "anchors": [text]}, "result": (text, segments)}

        # GENERATE mode — build the real anchors: recorded fragments (SheetSage2) + LM bridges.
        total = chunks[-1]["end"]
        anchors, sources = {}, {}
        for key, name in parse_supplied(supplied).items():
            if key != "end" and key not in keys:
                raise ValueError(f"Supplied fragment for anchor '{key}': segments define anchors {keys[:-1]}.")
            wave, rate = load_audio_file(_input_path(name))
            anchors[key] = self._transcribe(audio_encoder, {"waveform": wave, "sample_rate": rate}, bars, key)
            sources[key] = f"recording:{name}"

        # Auto-fill every anchor without a fragment (the LM bridges).
        missing = [k for k in keys if k not in anchors]
        if missing:
            if clip is None:
                raise ValueError(f"Anchors {missing} have no fragment: record/load them in the tile UI, or "
                                 "connect `clip` to auto-write the missing bridges.")
            sampling = flash_sampling({}, "plan", "abc", "music")
            base_key = next((c["keyscale"] for c in chunks if c.get("keyscale")), "C major")
            seg_keys = [c.get("keyscale") or base_key for c in chunks]

            def tokenize(i, abc):
                return clip.tokenize(chunks[i]["caption"], lyrics="[Instrumental]", duration=total,
                                     seed=seed + i, plan=_chunk_plan(chunks[i], seg_keys[i], duration=total),
                                     use_abc=True, abc=abc, sampling=sampling, loop_depth=2)

            score = ("X:1\nT:\nM:4/4\nL:1/16\n"
                     f"Q:1/4={chunks[0]['bpm']:g}\n"
                     'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n'
                     'V: Ins clef=treble name="Ins Melody" snm="Inst."\n'
                     f"K:{_abc_key(seg_keys[0])}\n")

            def boundary_changes(i):
                # Compare with the initial header (not the previous segment):
                # bridges are conditioned on the bare header, so a segment that
                # kept an earlier modulation still needs its K:/Q: line.
                changes = []
                if i and seg_keys[i] != seg_keys[0]:
                    changes.append(f"K:{_abc_key(seg_keys[i])}")
                if i and chunks[i]["bpm"] != chunks[0]["bpm"]:
                    changes.append(f"Q:1/4={chunks[i]['bpm']:g}")
                return changes

            lm, device = prepare_clip(clip, tokenize(0, ""))
            with torch.inference_mode(), mm.cuda_device_context(device), comfy.ops.use_quantized_matmul(lm, device):
                anchors.update(generate_anchors(lm, tokenize, score, boundary_changes, n, seed,
                                                only=set(missing), bars=bars))
            sources.update({k: "auto" for k in missing})

        for key in keys:
            print(f"[ACE CreateAnchors] anchor {key}: {sources.get(key, 'rests')} ({bars} bars)")
        text = anchors_text(anchors)
        # Emit the resolved segments + anchors as UI output: when `segments` is
        # wired from a planner, this sends the actual text back to the tile UI
        # after the workflow runs (so the visible field and tiles stay in sync).
        return {"ui": {"segments": [segments], "anchors": [text]}, "result": (text, segments)}