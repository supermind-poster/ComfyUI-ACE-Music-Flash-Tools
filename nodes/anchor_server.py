"""Server routes for the Create Anchors tile UI.

`anchor_upload` stores a recorded (microphone) or loaded clip in
ComfyUI/input/ace_anchors so it persists across restarts and the node can
transcribe it with SheetSage2; `anchor_preview` serves the clip back as bytes for
the tile's Listen button. Recordings are keyed by anchor ("2", "end", ...) in the
node's hidden `supplied` widget ("2:ace_anchors/x.webm;end:ace_anchors/y.webm"),
which travels with the workflow; the tile UI also mirrors it to localStorage.

The aiohttp/server imports are guarded so the package also imports in a bare test
context (no running PromptServer); the routes only register when the server is up.
"""
import os

import folder_paths

ANCHOR_FOLDER = "ace_anchors"
_CONTENT_TYPES = {".wav": "audio/wav", ".webm": "audio/webm", ".ogg": "audio/ogg",
                  ".mp3": "audio/mpeg", ".flac": "audio/flac", ".m4a": "audio/mp4",
                  ".opus": "audio/opus", ".aac": "audio/aac"}


def anchor_dir():
    path = os.path.join(folder_paths.get_input_directory(), ANCHOR_FOLDER)
    os.makedirs(path, exist_ok=True)
    return path


def _safe_input_path(name):
    """Resolve `name` inside the input directory, refusing escapes."""
    root = os.path.normpath(folder_paths.get_input_directory())
    path = os.path.normpath(os.path.join(root, name))
    if not path.startswith(root + os.sep):
        return None
    return path


try:
    from aiohttp import web
    from server import PromptServer
except Exception:  # no server / bare test context
    web = None
    PromptServer = None

_encoder = None


def _get_encoder():
    """Lazily load SheetSage2 once (shared across anchor_synth calls)."""
    global _encoder
    if _encoder is None:
        import comfy.utils
        import comfy.audio_encoders.audio_encoders as audio_encoders
        path = folder_paths.get_full_path_or_raise("audio_encoders", "sheetsage2.safetensors")
        sd = comfy.utils.load_torch_file(path, safe_load=True)
        _encoder = audio_encoders.load_audio_encoder_from_sd(sd)
        if _encoder is None:
            raise RuntimeError("sheetsage2.safetensors did not load as an audio encoder")
    return _encoder


if PromptServer is not None and getattr(PromptServer, "instance", None) is not None:
    @PromptServer.instance.routes.post("/ace_music_flash/anchor_upload")
    async def anchor_upload(request):
        """Store the request body as an anchor clip; returns its input-relative name."""
        name = os.path.basename(request.query.get("name") or "")
        if not name:
            name = "anchor.webm"
        stem, ext = os.path.splitext(name)
        if ext.lower() not in _CONTENT_TYPES:
            ext = ".webm"
        name = stem + ext
        data = await request.read()
        if not data:
            return web.json_response({"error": "empty upload"}, status=400)
        path = os.path.join(anchor_dir(), name)
        if os.path.exists(path):  # never clobber an existing take
            stem, ext = os.path.splitext(name)
            name = f"{stem}_{os.urandom(3).hex()}{ext}"
            path = os.path.join(anchor_dir(), name)
        with open(path, "wb") as file:
            file.write(data)
        return web.json_response({"name": f"{ANCHOR_FOLDER}/{name}"})

    @PromptServer.instance.routes.post("/ace_music_flash/anchor_preview")
    async def anchor_preview(request):
        """Serve an anchor clip's bytes for the Listen button."""
        try:
            body = await request.json()
        except Exception:
            body = {}
        name = body.get("name") or request.query.get("name") or ""
        path = _safe_input_path(name)
        if not path or not os.path.isfile(path):
            return web.json_response({"error": f"unknown clip: {name}"}, status=404)
        with open(path, "rb") as file:
            data = file.read()
        ext = os.path.splitext(path)[1].lower()
        return web.Response(body=data, content_type=_CONTENT_TYPES.get(ext, "application/octet-stream"))

    @PromptServer.instance.routes.post("/ace_music_flash/anchor_synth")
    async def anchor_synth(request):
        """Turn one recorded fragment into its anchor and play it mechanically: SheetSage2
        transcribes it to ABC, it is trimmed to `bars` bars, and the notation is synthesized
        to wav — no ACE-Flash model generation involved."""
        try:
            body = await request.json()
        except Exception:
            body = {}
        name = body.get("name") or ""
        bpm = float(body.get("bpm") or 96)
        bars = max(1, min(8, int(body.get("bars") or 2)))
        path = _safe_input_path(name)
        if not path or not os.path.isfile(path):
            return web.json_response({"error": f"unknown clip: {name}"}, status=404)
        try:
            import io
            import wave as wavemod
            import torch
            from comfy_extras.nodes_audio import load as load_audio_file
            from .create_anchors import abc_text, trim_bars
            from .seamless import _abc_metre_length, parse_bars
            from .abc_preview import render_anchor_clip
            wave, sr = load_audio_file(path)
            if wave.ndim == 1:
                wave = wave[None, None]
            elif wave.ndim == 2:
                wave = wave[None]
            abc = abc_text(_get_encoder().generate_abc(wave, sr, melody_only=False))
            got = parse_bars(abc)
            if not any(got.get(v) for v in ("Vocal", "Ins")):
                return web.json_response({"error": "SheetSage2 found no melody in the fragment"}, status=422)
            metre_token, length_token = _abc_metre_length(abc)
            metre, unit_den = (4, 4), 16
            if "/" in metre_token:
                try:
                    metre = (max(1, int(metre_token.split("/")[0])), max(1, int(metre_token.split("/")[1])))
                except ValueError:
                    pass
            elif metre_token == "C":
                metre = (4, 4)
            if "/" in length_token:
                try:
                    unit_den = max(1, int(length_token.split("/")[1]))
                except ValueError:
                    pass
            clip = render_anchor_clip(trim_bars(got, bars), bpm, metre, unit_den)
            peak = clip.abs().max().item()
            if peak > 1e-6:
                clip = clip * (0.85 / peak)
            buffer = io.BytesIO()
            with wavemod.open(buffer, "wb") as file:
                file.setnchannels(2)
                file.setsampwidth(2)
                file.setframerate(48000)
                file.writeframes(clip.clamp(-1, 1).t().mul(32767).round().to(torch.int16).numpy().tobytes())
            return web.Response(body=buffer.getvalue(), content_type="audio/wav")
        except Exception as err:
            return web.json_response({"error": str(err)}, status=500)