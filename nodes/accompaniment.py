"""Generate epic/scored backing music under an existing voice track, in semantic chunks.

The voice audio itself is never regenerated: for each chunk the LM writes
instrumental music tokens from that chunk's mood caption, the DiT renders
them, and the pieces are laid on the voice timeline (equal-power crossfades
at the joins) and duck-mixed underneath. Alignment is therefore chunk-level
(duration, tempo and mood per chunk), not word-level: the model has no audio
input channel, so it cannot follow the exact timing of syllables.
"""
import contextlib
import json

import torch

import comfy.model_management as mm
import comfy.sample
import comfy.samplers
from comfy.text_encoders import ace_music_flash as flash

from .duck_mix import duck_waveforms


def parse_segments(text, total_seconds):
    """Parse 'end_seconds;bpm;caption' lines into [{start,end,bpm,caption}]."""
    segments = []
    start = 0.0
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(";", 2)]
        if len(parts) != 3:
            raise ValueError(f"Segment line {lineno}: expected 'end_seconds;bpm;caption', got: {line!r}")
        try:
            end, bpm = float(parts[0]), float(parts[1])
        except ValueError:
            raise ValueError(f"Segment line {lineno}: end_seconds and bpm must be numbers: {line!r}")
        if end <= start:
            raise ValueError(f"Segment line {lineno}: end {end}s must be after previous end {start}s")
        if not parts[2]:
            raise ValueError(f"Segment line {lineno}: caption is empty")
        segments.append({"start": start, "end": end, "bpm": bpm, "caption": parts[2]})
        start = end
    if not segments:
        raise ValueError("No segments: enter at least one 'end_seconds;bpm;caption' line")
    if segments[-1]["end"] > total_seconds + 2.0:
        raise ValueError(f"Last segment ends at {segments[-1]['end']}s but the audio is only {total_seconds:.1f}s")
    return segments


@contextlib.contextmanager
def _contiguous_int8_attention():
    """Make comfy_kitchen int8 attention accept ACE DiT refiner tensors.

    In linear-attention refiner layers the DiT builds q via reshape of a
    transposed conv output, leaving stride(-1) = seq_len. The int8 backend
    (e.g. under --use-ck-attention) validates stride(-1) == 1 and raises.
    Copying to contiguous here is a no-op for already-contiguous tensors.
    Scoped to the sampling call; the original function is restored after.
    """
    try:
        import comfy_kitchen
    except Exception:
        yield
        return
    original = getattr(comfy_kitchen, "prequantize_int8_attention", None)
    if original is None:
        yield
        return

    def patched(q, k, v, *args, **kwargs):
        return original(q.contiguous(), k.contiguous(), v.contiguous(), *args, **kwargs)

    comfy_kitchen.prequantize_int8_attention = patched
    try:
        yield
    finally:
        comfy_kitchen.prequantize_int8_attention = original


def chunk_bounds(start, end, rate, timeline_samples):
    """Sample indices for a chunk, clamped to the timeline.

    Segment ends come as decimal seconds (e.g. planner output rounded to
    0.1 s), so the last end can overshoot the actual audio length by a few
    hundredths of a second; unclamped, i1 slicing past the timeline end
    makes the backing piece longer than the target slice.
    """
    i0 = min(max(int(round(start * rate)), 0), timeline_samples)
    i1 = min(max(int(round(end * rate)), i0), timeline_samples)
    return i0, i1


def _unify_caption(segments, override):
    """Whole-scene caption for the unify pass: override, or the segment arc joined."""
    if override and override.strip():
        caption = override.strip()
    else:
        parts = []
        for segment in segments:
            cap = segment["caption"].replace(", instrumental only, no vocals, no singing", "").strip().rstrip(".")
            if cap:
                parts.append(cap)
        caption = "Cinematic instrumental score arc: " + "; then ".join(parts)
    if "no vocals" not in caption.lower():
        caption += ", instrumental only, no vocals, no singing"
    return caption


def _weighted_bpm(segments):
    total = sum(segment["end"] - segment["start"] for segment in segments)
    if total <= 0:
        return segments[0]["bpm"] if segments else 100.0
    return sum(segment["bpm"] * (segment["end"] - segment["start"]) for segment in segments) / total


def _sdedit_sigmas(model_sampling, steps, strength):
    """Sigma schedule for a partial-denoise pass, mirroring KSampler's denoise handling."""
    steps = max(1, int(steps))
    strength = min(max(float(strength), 0.05), 1.0)
    if strength >= 0.999:
        return comfy.samplers.calculate_sigmas(model_sampling, "simple", steps)
    new_steps = max(steps, int(steps / strength))
    return comfy.samplers.calculate_sigmas(model_sampling, "simple", new_steps)[-(steps + 1):]


FRAMES_PER_SECOND = 25  # ACE latent/code frames per second (comfy.text_encoders.ace_music_flash)


def _concat_conditioning_pass(latents, conds, fps, overlap_seconds):
    """Assemble one whole latent + conditioning from pass-1 chunks.

    Latents are overlap-added with an equal-power (sin^2) crossfade over the
    joins; audio codes are placed at the same offsets (later chunk wins in
    the overlap), so codes stay frame-aligned with the latent timeline;
    prompt/lyrics embeddings are concatenated along the sequence dim, so
    the DiT context carries every chunk's caption. Returns (whole, cond).
    """
    frames = [lat.shape[-1] for lat in latents]
    overlap = int(round(overlap_seconds * fps))
    overlap = max(0, min(overlap, min(frames) - 1)) if len(frames) > 1 else 0
    offsets, pos = [], 0
    for i, length in enumerate(frames):
        offsets.append(pos)
        pos += length - (overlap if i < len(frames) - 1 else 0)
    whole_len = offsets[-1] + frames[-1]
    device, dtype = latents[0].device, latents[0].dtype
    whole = torch.zeros(1, latents[0].shape[1], whole_len, device=device, dtype=torch.float32)
    weights = torch.zeros(whole_len, device=device, dtype=torch.float32)
    if overlap:
        ramp = torch.linspace(0, 1, overlap, device=device, dtype=torch.float32)
        fade_in = torch.sin(ramp * torch.pi / 2) ** 2
        fade_out = 1.0 - fade_in
    for i, (lat, off) in enumerate(zip(latents, offsets)):
        w = torch.ones(frames[i], device=device, dtype=torch.float32)
        if overlap and i > 0:
            w[:overlap] *= fade_in
        if overlap and i < len(latents) - 1:
            w[-overlap:] *= fade_out
        whole[:, :, off:off + frames[i]] += lat.float() * w
        weights[off:off + frames[i]] += w
    whole = (whole / weights.clamp(min=1e-6)).to(dtype)

    code_list = [c[0][1]["audio_codes"] for c in conds]
    codes = torch.zeros(1, whole_len, dtype=code_list[0].dtype, device=code_list[0].device)
    for i, (code, off) in enumerate(zip(code_list, offsets)):
        if code.ndim == 1:
            code = code[None]
        # Switch codes at the overlap midpoint, where the latent blend is 50/50,
        # instead of at the overlap start (latent still mostly the previous chunk).
        src_start = (overlap - overlap // 2) if (overlap and i > 0) else 0
        dst_start = off + src_start
        if overlap and i < len(code_list) - 1:
            n = max(0, off + frames[i] - overlap // 2 - dst_start)
        else:
            n = min(code.shape[-1] - src_start, whole_len - dst_start)
        if n > 0:
            codes[:, dst_start:dst_start + n] = code[:, src_start:src_start + n]

    def cat_seq(tensors):
        was_2d = tensors[0].ndim == 2
        out = torch.cat([t.unsqueeze(0) if t.ndim == 2 else t for t in tensors], dim=1)
        return out[0] if was_2d else out

    prompt = cat_seq([c[0][0] for c in conds])
    lyrics = cat_seq([c[0][1]["lyrics"] for c in conds])
    return whole, [[prompt, {"lyrics": lyrics, "audio_codes": codes}]]


def _rms(tensor):
    return float(tensor.float().pow(2).mean().sqrt()) if tensor.numel() else 0.0


def _decode_waveform(audio):
    waveform = audio["waveform"] if isinstance(audio, dict) else audio
    if waveform.ndim == 3 and waveform.shape[-1] in (1, 2) and waveform.shape[1] > 2:
        waveform = waveform.transpose(1, 2)  # [B, T, C] -> [B, C, T]
    return waveform


class AceFlashAccompaniment:
    @classmethod
    def INPUT_TYPES(cls):
        segments_default = "\n".join([
            "36.1;90;Tense cinematic underscore, low pulsing strings and deep drone, ticking percussion like a countdown clock, steadily rising suspense, instrumental only, no vocals, no singing",
            "84.9;120;Urgent crisis music, driving ostinato strings, heavy taiko hits, brass stabs, fast-building panic tension, instrumental only, no vocals, no singing",
            "130.2;95;Dramatic tension turning to fragile hope, solo piano and strings over a dark drone, hesitant then determined swell, instrumental only, no vocals, no singing",
            "184.6;80;Suspense and dread, sparse piano notes, tremolo strings like a storm front, distant pulsing rhythm, instrumental only, no vocals, no singing",
            "239.4;100;Triumphant resolution, warm heroic brass and choir pads, soaring strings, calm confident landing mood, emotional release, instrumental only, no vocals, no singing",
        ])
        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "ACE Music Flash CLIP from CheckpointLoaderSimple. Its LM writes each chunk's music tokens from the chunk caption."}),
                "model": ("MODEL", {"tooltip": "ACE Music Flash diffusion model from the same checkpoint (CheckpointLoaderSimple MODEL output)."}),
                "vae": ("VAE", {"tooltip": "ACE Music Flash VAE (audio decoder) from the same checkpoint. Decode-only: the voice audio is never encoded/regenerated."}),
                "audio": ("AUDIO", {"tooltip": "Voice/premix track to score. It is kept byte-for-byte in the mix; only the backing is generated."}),
                "segments": ("STRING", {"multiline": True, "default": segments_default,
                                        "tooltip": "One chunk per line: 'end_seconds;bpm;mood caption'. Ends are cumulative seconds on the voice timeline (last end = audio length). Defaults are the test clip's scene chunks (alert -> crisis -> hope -> blackout -> triumph); replace with your own boundaries/captions. Read the transcript first (e.g. Qwen3-ASR nodes) to place mood changes."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True,
                                 "tooltip": "Base seed. Chunk i uses seed+i for its music tokens, noise and sampler."}),
            },
            "optional": {
                "steps": ("INT", {"default": 15, "min": 1, "max": 100,
                                  "tooltip": "DiT sampling steps per chunk. 15 is the native template value; lower is faster for previews."}),
                "keyscale": ("STRING", {"default": "D minor",
                                        "tooltip": "Musical key for every chunk's plan, keeping the score coherent across chunks (e.g. D minor, C# minor, E minor)."}),
                "crossfade_seconds": ("FLOAT", {"default": 1.5, "min": 0.0, "max": 10.0, "step": 0.1,
                                                "tooltip": "Equal-power crossfade at chunk joins on the backing timeline."}),
                "music_gain_db": ("FLOAT", {"default": -12.0, "min": -60.0, "max": 24.0, "step": 0.1,
                                            "tooltip": "Static backing gain in decibels before ducking. -12 dB suits narration."}),
                "duck_depth": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 0.95, "step": 0.01,
                                         "tooltip": "Sidechain ducking: 0 = static mix, 0.65 = backing drops to 35% under loud voice, 0.95 = almost silent under speech."}),
                "voice_gain_db": ("FLOAT", {"default": 0.0, "min": -60.0, "max": 24.0, "step": 0.1,
                                            "tooltip": "Voice gain in decibels (0 = unity, untouched)."}),
                "unify_second_pass": ("BOOLEAN", {"default": False,
                                                  "tooltip": "Second whole-file unify pass: pass-1 chunk latents are assembled into one timeline and re-rendered in a single SDEdit-style pass (see unify_mode). Smooths chunk joins and unifies timbre/quality; slower. Only the backing is re-rendered \\u2014 the voice stays untouched and is duck-mixed again afterwards."}),
                "unify_strength": ("FLOAT", {"default": 0.45, "min": 0.05, "max": 1.0, "step": 0.05,
                                             "tooltip": "Unify pass strength (like KSampler denoise): ~0.3 stays close to pass 1, 0.45 balances join smoothing against fidelity, 0.7+ mostly follows the whole-scene caption."}),
                "unify_caption": ("STRING", {"default": "", "multiline": True,
                                             "tooltip": "Whole-scene caption for the whole_plan unify mode. Empty = auto-built from your segment captions as one mood arc. Unused in concat_conditioning mode."}),
                "unify_mode": (["concat_conditioning", "whole_plan"], {"default": "concat_conditioning",
                                                                      "tooltip": "How pass-2 conditioning is built. concat_conditioning: pass-1 chunk latents+codes+caption embeddings glued into one timeline (latent joins crossfaded over crossfade_seconds), preserving every chunk's mood codes. whole_plan: regenerate one whole-scene plan/codes from unify_caption."}),
            },
        }

    DESCRIPTION = "Scores an existing voice/premix track with generated instrumental backing, chunk by chunk. You describe the mood arc as timestamped segments ('end;bpm;caption' per line, e.g. from a Qwen3-ASR transcript); each chunk's backing is generated with its own caption/tempo, laid on the voice timeline with crossfades, and duck-mixed under the untouched voice. Optional unify second pass re-renders the whole backing in one SDEdit-style pass (whole-scene plan, or concatenated per-chunk conditioning with crossfaded latent joins) to smooth joins and unify quality. Alignment is chunk-level (duration/tempo/mood), not word-level."
    RETURN_TYPES = ("AUDIO", "FLOAT", "AUDIO")
    RETURN_NAMES = ("audio", "seconds", "backing")
    OUTPUT_TOOLTIPS = ("Voice with generated backing ducked underneath, ready to save.", "Audio length in seconds (the voice track length).",
                       "Generated backing only (no voice), 48 kHz stereo, before duck mixing \\u2014 unify pass applied if enabled.")
    FUNCTION = "run"
    CATEGORY = "audio/ace_music_flash"

    def run(self, clip, model, vae, audio, segments, seed,
            steps=15, keyscale="D minor", crossfade_seconds=1.5,
            music_gain_db=-12.0, duck_depth=0.65, voice_gain_db=0.0,
            unify_second_pass=False, unify_strength=0.45, unify_caption="",
            unify_mode="concat_conditioning"):
        voice_wave = audio["waveform"]
        rate = audio["sample_rate"]
        if voice_wave.ndim == 2:
            voice_wave = voice_wave[None]
        total = voice_wave.shape[-1] / rate
        chunks = parse_segments(segments, total)

        device = mm.get_torch_device()
        gen_rate = 48000
        # Timeline stays on CPU: vae.decode returns CPU audio and the voice track is CPU.
        timeline = torch.zeros(1, 2, int(round(total * gen_rate)), dtype=torch.float32)
        xf = int(round(crossfade_seconds * gen_rate))
        latents = []
        conds = []
        for ci, chunk in enumerate(chunks):
            duration = chunk["end"] - chunk["start"]
            plan = "\n".join([
                f"bpm: {chunk['bpm']:.15g}",
                f"caption: {json.dumps(chunk['caption'])}",
                f"duration: {duration:.15g}",
                f"keyscale: {keyscale}",
                "language: en",
                "timesignature: 4",
            ])
            tokens = clip.tokenize(chunk["caption"], lyrics="[Instrumental]", duration=duration,
                                   seed=seed + ci, plan=plan, use_abc=False, abc="")
            with torch.inference_mode():
                cond = clip.encode_from_tokens_scheduled(tokens)
                frames = cond[0][1]["audio_codes"].shape[-1]
                latent = torch.zeros((1, 128, frames), device=device, dtype=torch.float32)
                noise = comfy.sample.prepare_noise(latent, seed + ci)
                sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", steps)
                with _contiguous_int8_attention():
                    samples = comfy.sample.sample_custom(model, noise, 1.0, comfy.samplers.sampler_object("ab3"), sigmas,
                                                         cond, [], latent, seed=seed + ci)
                latents.append(samples.detach())
                conds.append(cond)
                decoded = _decode_waveform(vae.decode(samples))
            seg = decoded[0].detach().float().cpu()
            if seg.shape[0] == 1:
                seg = seg.repeat(2, 1)
            i0, i1 = chunk_bounds(chunk["start"], chunk["end"], gen_rate, timeline.shape[-1])
            piece = seg[:, :i1 - i0]
            if piece.shape[1] < i1 - i0:
                piece = torch.nn.functional.pad(piece, (0, i1 - i0 - piece.shape[1]))
            if ci == 0 or xf <= 0:
                timeline[:, :, i0:i1] = piece
            else:
                end_xf = min(i0 + xf, i1)
                ramp = torch.linspace(0, 1, end_xf - i0, dtype=torch.float32)
                w_in = (torch.sin(ramp * torch.pi / 2) ** 2).view(1, 1, -1)
                timeline[:, :, i0:end_xf] = timeline[:, :, i0:end_xf] * (1 - w_in) + piece[:, :end_xf - i0] * w_in
                timeline[:, :, end_xf:i1] = piece[:, end_xf - i0:]

        print(f"[ACE Accompaniment] {len(chunks)} segment(s), pass-1 backing rms={_rms(timeline):.4f}")

        if unify_second_pass and latents:
            # Re-render pass-1 latents as one continuous timeline (SDEdit-style
            # partial denoise). Conditioning: concatenated per-chunk codes +
            # caption embeddings, or one freshly generated whole-scene plan.
            if unify_mode == "concat_conditioning":
                whole, cond2 = _concat_conditioning_pass(latents, conds, FRAMES_PER_SECOND, crossfade_seconds)
            else:
                whole = torch.cat(latents, dim=2)
                caption2 = _unify_caption(chunks, unify_caption)
                plan2 = "\n".join([
                    f"bpm: {_weighted_bpm(chunks):.15g}",
                    f"caption: {json.dumps(caption2)}",
                    f"duration: {total:.15g}",
                    f"keyscale: {keyscale}",
                    "language: en",
                    "timesignature: 4",
                ])
                tokens2 = clip.tokenize(caption2, lyrics="[Instrumental]", duration=total,
                                        seed=seed + 1000, plan=plan2, use_abc=False, abc="")
                with torch.inference_mode():
                    cond2 = clip.encode_from_tokens_scheduled(tokens2)
            with torch.inference_mode():
                sigmas2 = _sdedit_sigmas(model.get_model_object("model_sampling"), steps, unify_strength)
                noise2 = comfy.sample.prepare_noise(whole, seed + 1000)
                with _contiguous_int8_attention():
                    samples2 = comfy.sample.sample_custom(model, noise2, 1.0, comfy.samplers.sampler_object("ab3"), sigmas2,
                                                          cond2, [], whole, seed=seed + 1000)
                decoded2 = _decode_waveform(vae.decode(samples2))
            seg = decoded2[0].detach().float().cpu()
            if seg.shape[0] == 1:
                seg = seg.repeat(2, 1)
            elif seg.shape[0] > 2:
                seg = seg[:2]
            pass1_rms, stage2_rms = _rms(timeline), _rms(seg)
            print(f"[ACE Accompaniment] pass1 backing rms={pass1_rms:.4f}, unify pass rms={stage2_rms:.4f} "
                  f"(mode={unify_mode}, strength={unify_strength})")
            if pass1_rms > 1e-4 and stage2_rms < 0.15 * pass1_rms:
                # A broken unify render must never erase the backing: keep pass 1.
                print("[ACE Accompaniment] WARNING: unify pass is near-silent vs pass 1; keeping pass-1 backing")
            else:
                unified = torch.zeros_like(timeline)
                piece = seg[:, :timeline.shape[-1]]
                if piece.shape[1] < timeline.shape[-1]:
                    piece = torch.nn.functional.pad(piece, (0, timeline.shape[-1] - piece.shape[1]))
                unified[:, :, :piece.shape[1]] = piece
                timeline = unified

        mix = duck_waveforms(voice_wave, rate, timeline, gen_rate,
                             music_gain_db, voice_gain_db, duck_depth, normalize=True)
        backing = {"waveform": timeline.contiguous().float(), "sample_rate": gen_rate}
        return ({"waveform": mix.float(), "sample_rate": rate}, mix.shape[-1] / rate, backing)
