#!/usr/bin/env python3
"""Merge the original ACE Music v1 Flash weights into one ComfyUI checkpoint, no quantization.

pip install torch safetensors
python convert_ace_flash_to_comfy.py --models ./models --output ace_music_v1_flash_bf16.safetensors \
    [--reference ace_music_v1_flash_int8_convrot.safetensors]

--models is the folder with lm/, dit/ and decoder/ from ACE-Music/ACE-Music-V1-Flash.
"""
import argparse
import json
import math
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

DIT = "model.diffusion_model."
TE = "text_encoders."
VAE = "vae."
KEEP_FLOAT32 = ("silence_latents", "refiner_scale")


def bf16(name, tensor):
    if tensor.is_floating_point() and not name.endswith(KEEP_FLOAT32):
        return tensor.to(torch.bfloat16)
    return tensor


def read(folder):
    files = sorted(Path(folder).glob("*.safetensors"))
    files = [f for f in files if f.name != "initial_state.safetensors"]
    if not files:
        raise SystemExit(f"No .safetensors files in {folder}")
    state = {}
    for file in files:
        state.update(load_file(str(file)))
    quantized = [k for k, v in state.items() if v.dtype in (torch.int8, torch.uint8) or k.endswith("weight_scale")]
    if quantized:
        raise SystemExit(f"{folder} holds quantized weights ({quantized[0]}). Use lm/, dit/ and decoder/.")
    return state


def convert_lm(source):
    prefix = "model.language_model."
    out = {}
    for key, value in source.items():
        if not key.startswith(prefix):
            raise SystemExit(f"Unexpected language model tensor: {key}")
        name = TE + "lm." + key[len(prefix):]
        out[name] = bf16(name, value)
    return out


def convert_loop(folder, reference):
    loop = load_file(str(folder / "loop" / "weights.safetensors"))
    config_file = folder / "loop" / "config.json"
    config = json.loads(config_file.read_text()) if config_file.is_file() else {}
    if config.get("injection") != "orthoinj" or float(config.get("ortho_eps", 0)) != 1e-6:
        print(f"WARNING: loop config {config} differs from what ComfyUI assumes (orthoinj, 1e-6)")

    step = F.softplus(loop["dt_bias"].float())
    width = step.shape[0]
    out = {
        TE + "lm.projection.weight": loop["projection.weight"],
        TE + "lm.scale": step,
        TE + "lm.decay": torch.exp(-step * loop["log_a"].float().exp()),
    }

    key = TE + "lm.initial_state.weight"
    table_file = folder / "loop" / "initial_state.safetensors"
    if reference is not None and key in reference.keys():
        table = reference.get_tensor(key)
        print("initial_state: copied from the reference checkpoint")
    elif table_file.is_file():
        table = load_file(str(table_file))["initial_state"]
        print("initial_state: loaded from lm/loop/initial_state.safetensors")
    else:
        generator = torch.Generator(device="cpu").manual_seed(42)
        table = torch.randn(24576, width, generator=generator) / math.sqrt(width)
        print("initial_state: generated on the CPU with seed 42 (pass --reference to copy ComfyUI's table)")
    out[key] = table
    return {k: bf16(k, v) for k, v in out.items()}


def convert_dit(source):
    out = {}
    for key, value in source.items():
        if key in ("prompt_null_emb", "lyrics_null_emb"):
            continue  # only used with classifier-free guidance, which Flash does not use
        tower = re.match(r"(prompt_encoder|lyrics_encoder)\.(?:transformer\.)?(.+)$", key)
        if tower:
            name = f"{TE}{tower[1]}.{tower[2]}"
        else:
            name = key.removeprefix("model.").removeprefix("transformer.")
            name = name.replace("ace_music_token_embed", "hk_music_token_embed")
            name = name.replace("ace_music_token_proj", "hk_music_token_pair_proj")
            # The release stores these two 1x1 convolutions, ComfyUI uses Linear layers.
            if name == "proj_in.weight" and value.ndim == 3:
                value = value[:, :, 0]
            if name == "proj_out.weight" and value.ndim == 3:
                value = value[:, :, 0].T
            name = DIT + name
        out[name] = bf16(name, value.contiguous())
    return out


def convert_decoder(source):
    out = {}
    for key, value in source.items():
        # Convolution weights are stored channels-last in the release.
        if key.endswith(".weight") and value.ndim == 4:
            if "transposed_conv" in key:
                value = value.permute(3, 0, 1, 2)
            else:
                value = value.permute(0, 3, 1, 2)
        elif key.endswith(".projection.weight"):
            # 1x1 Conv2d projections: stored 2D [out, in] in this release
            # (a [out, in, 1] spelling would mean the same), ComfyUI and the
            # reference checkpoint use 4D [out, in, 1, 1].
            value = value.reshape(value.shape[0], value.shape[1], 1, 1)
        elif key.endswith(".weight") and value.ndim == 2:
            # Bottleneck 1x1 Conv1d weights stored 2D [out, in] -> [out, in, 1]
            value = value.unsqueeze(-1)
        out[VAE + key] = value.contiguous()
    return out

def tokenizer_tensor(path):
    return torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.uint8)


def compare(out, reference):
    """Check names, shapes and the tensors the INT8 file keeps unquantized."""
    extra = ("weight_scale", "comfy_quant", "input_scale")
    theirs = {k for k in reference.keys() if not k.endswith(extra)}
    missing, unknown = sorted(theirs - set(out)), sorted(set(out) - theirs)
    shapes, values = [], []
    for key in sorted(theirs & set(out)):
        shape = list(reference.get_slice(key).get_shape())
        if shape != list(out[key].shape):
            shapes.append((key, shape, list(out[key].shape)))
            continue
        if key.endswith("norm.weight") or key.endswith(("lm.scale", "lm.decay", "refiner_key")):
            a, b = reference.get_tensor(key).float(), out[key].float()
            if not torch.allclose(a, b, rtol=2e-2, atol=2e-2):
                values.append(key)
    for title, items in (("missing", missing), ("not in reference", unknown),
                         ("shape differs", shapes), ("values differ", values)):
        if items:
            print(f"  {title}: {len(items)}, for example {items[:5]}")
    if missing or shapes or values:
        raise SystemExit("The result does not match the reference, nothing was saved")
    print("Reference check passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="ComfyUI INT8 checkpoint, used only for checks")
    args = parser.parse_args()
    reference = safe_open(str(args.reference), framework="pt") if args.reference else None

    out = {}
    out.update(convert_lm(read(args.models / "lm")))
    out.update(convert_loop(args.models / "lm", reference))
    out.update(convert_dit(read(args.models / "dit")))
    out.update(convert_decoder(read(args.models / "decoder")))
    out[TE + "ace_lm_tokenizer_json"] = tokenizer_tensor(args.models / "lm" / "tokenizer.json")
    out[TE + "ace_dit_tokenizer_json"] = tokenizer_tensor(args.models / "dit" / "tokenizer" / "tokenizer.json")

    if reference is not None:
        compare(out, reference)
    save_file(out, str(args.output), metadata={
        "format": "pt",
        "modelspec.title": "ACE Music v1 Flash - BF16",
        "modelspec.description": "Converted from ACE Music v1 Flash by TimeDomain, Inc. (https://acemusic.ai). Unquantized BF16 weights for ComfyUI.",
    })
    print(f"Saved {len(out)} tensors, {args.output.stat().st_size / 1e9:.2f} GB: {args.output}")


if __name__ == "__main__":
    main()
