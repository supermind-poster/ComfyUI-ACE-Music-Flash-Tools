"""Score and plan helpers."""
import re

from comfy_extras.nodes_ace import flash_sampling


def score_metas(abc):
    """Key, metre and tempo from the ABC header, spelled the way the plan spells them."""
    metas = {}
    key = re.search(r"^K:\s*([A-G])([#b]?)(m|min|minor|maj|major)?\s*$", abc, re.M)
    if key:
        mode = "minor" if key[3] in ("m", "min", "minor") else "major"
        metas["keyscale"] = f"{key[1]}{key[2].replace('b', '♭')} {mode}"
    metre = re.search(r"^M:\s*(\d+)/(\d+)\s*$", abc, re.M)
    if metre:
        metas["timesignature"] = metre[1]
    tempo = re.search(r"^Q:\s*(\d+)/(\d+)\s*=\s*(\d+(?:\.\d+)?)\s*$", abc, re.M)
    if tempo:
        bpm = float(tempo[3]) * 4 * int(tempo[1]) / int(tempo[2])
        metas["bpm"] = int(bpm) if bpm.is_integer() else round(bpm, 1)
    return metas


def open_score(abc):
    """Drop code fences and </abc>, cut after the last bar line so the model can go on."""
    abc = abc.replace("\r\n", "\n").replace("```", "").replace("<abc>", "").replace("</abc>", "").strip()
    header = re.search(r"(?m)^K:[^\n]*\n", abc)
    bar = abc.rfind("|")
    if not header or bar < header.end():
        raise ValueError("The score needs a K: line and at least one complete bar ending in |")
    return abc[:bar + 1] + "\n"


def _format_value(value):
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def apply_plan_overrides(body, overrides):
    """Set plan lines (bpm, keyscale, timesignature, duration) that are present in overrides."""
    for name, value in overrides.items():
        if value is None or value == "":
            continue
        line = f"{name}: {_format_value(value)}"
        body, found = re.subn(rf"(?m)^{name}:.*$", lambda _: line, body)
        if not found:
            body += "\n" + line
    return body


def prepare_clip(clip, tokens):
    """Load the Flash text encoder and point it at its execution device."""
    model = clip.cond_stage_model
    if not hasattr(model, "_run_stage"):
        raise ValueError("Connect the CLIP of an ACE Music Flash checkpoint")
    model.reset_clip_options()
    clip.load_model(tokens)
    device = clip.patcher.load_device
    model.set_clip_options({"execution_device": device})
    return model, device


def plan_for_score(clip, abc, caption, lyrics, duration, seed, plan="", loop_depth=2):
    """Tokenize for a score, optionally starting from a supplied plan instead of generating one."""
    tokens = clip.tokenize(caption, lyrics=lyrics, duration=duration, seed=seed, plan=plan,
                           sampling=flash_sampling({}, "plan", "abc"), loop_depth=loop_depth)
    model, device = prepare_clip(clip, tokens)
    return model, tokens, device


def fill_plan(model, tokens, abc, lock_metas=True):
    plan, _ = model._plan(tokens)
    body = plan.removeprefix("<think>").removesuffix("</think>").strip()
    if lock_metas:
        body = apply_plan_overrides(body, score_metas(abc))
    return body
