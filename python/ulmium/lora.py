"""LoRAs: files that change matrices of a model by the product of two thin ones each.

They are added to the weights while a model loads, so a step takes as long as without them.
"""

import json
import re
import sys
from math import isfinite, sqrt
from pathlib import Path

import numpy as np

from .engine import EngineError

# The first matrix (A or down) takes the inputs, the second one (B or up) makes the outputs.
ENDING = re.compile(r"\.lora[_.](A|B|down|up)(\.(?!weight$)\w+)?(\.weight)?$")
ROOTS = re.compile(
    r"^((base_model\.model|model|diffusion_model|transformer|connector)\.|(lora_(unet|transformer)|lycoris)_)+"
)
OTHERS = re.compile(
    r"\.(dora_scale|lora_magnitude_vector|lokr_\w+|hada_\w+|lora_mid|diff|diff_b)(\.|$)"
)

# Other names for matrices, with _ for every dot. Several matrices share the outputs of one.
FLUX2 = [
    (r"(.*_attn_to_out)_0", r"\1"),
    (r"double_blocks_(\d+)_img_attn_qkv", *(rf"transformer_blocks_\1_attn_to_{x}" for x in "qkv")),
    (
        r"double_blocks_(\d+)_txt_attn_qkv",
        *(rf"transformer_blocks_\1_attn_add_{x}_proj" for x in "qkv"),
    ),
    (r"double_blocks_(\d+)_img_attn_proj", r"transformer_blocks_\1_attn_to_out"),
    (r"double_blocks_(\d+)_txt_attn_proj", r"transformer_blocks_\1_attn_to_add_out"),
    (r"double_blocks_(\d+)_img_mlp_0", r"transformer_blocks_\1_ff_linear_in"),
    (r"double_blocks_(\d+)_img_mlp_2", r"transformer_blocks_\1_ff_linear_out"),
    (r"double_blocks_(\d+)_txt_mlp_0", r"transformer_blocks_\1_ff_context_linear_in"),
    (r"double_blocks_(\d+)_txt_mlp_2", r"transformer_blocks_\1_ff_context_linear_out"),
    (r"single_blocks_(\d+)_linear1", r"single_transformer_blocks_\1_attn_to_qkv_mlp_proj"),
    (r"single_blocks_(\d+)_linear2", r"single_transformer_blocks_\1_attn_to_out"),
    (r"img_in", "x_embedder"),
    (r"txt_in", "context_embedder"),
    (r"time_in_in_layer", "time_guidance_embed_linear_1"),
    (r"time_in_out_layer", "time_guidance_embed_linear_2"),
    (r"(.*_modulation(?:_img|_txt)?)_lin", r"\1_linear"),
    (r"final_layer_linear", "proj_out"),
]
ZIMAGE = [
    (r"(.*_attention)_qkv", *(rf"\1_to_{x}" for x in "qkv")),
    (r"(.*_attention)_(?:out|to_out)", r"\1_to_out_0"),
    (r"(x_embedder|final_layer)(.*)", r"all_\1_2-1\2"),
]
LTX = [
    (r"(.*attn\d?)_to_out_0", r"\1_to_out"),
    (r"(.*ff)_net_0_proj", r"\1_proj_in"),
    (r"(.*ff)_net_2", r"\1_proj_out"),
    (r"(.*_embedder_linear)_([12])", r"\1\2"),
]


def parse(text: str):
    """FILE or FILE:STRENGTH, as the command line takes it."""
    file, colon, strength = text.rpartition(":")
    try:
        return (file, float(strength)) if colon else (text, 1.0)
    except ValueError:
        return text, 1.0


def _find(file) -> Path:
    path = Path(file).expanduser()
    if path.is_file():
        return path
    parts = str(file).split("/")
    if path.exists() or len(parts) < 3 or not parts[-1].endswith(".safetensors"):
        raise EngineError(
            f"there is no LoRA file {file}. It can also be on Hugging Face, as "
            "owner/repository/file.safetensors"
        )
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download("/".join(parts[:2]), "/".join(parts[2:])))


def _flat(name):
    return ROOTS.sub("", name).replace(".", "_")


def _some(names):
    names = sorted(names)
    return ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")


class Part:
    """What one file adds to one matrix. The numbers stay in the file until they are needed."""

    def __init__(self, file, down, up, scale, rows):
        self.file, self.down, self.up, self.scale, self.rows = file, down, up, scale, rows

    def read(self):
        up, down = self.file.read(self.up), self.file.read(self.down)
        return up[self.rows] * np.float32(self.scale), down


def _metadata(path):
    with open(path, "rb") as f:
        return json.loads(f.read(int.from_bytes(f.read(8), "little"))).get("__metadata__") or {}


def _strengths(about):
    """What the matrices of a file are multiplied by, given a name and a rank, if it says that."""
    try:
        raw = json.loads(about.get("lora_adapter_metadata") or "{}")
    except ValueError:
        raw = {}
    # The names may start with a part of the pipeline, as in transformer.lora_alpha.
    config = {key.rpartition(".")[2]: value for key, value in raw.items()}

    def strength(name, rank):
        alpha = config.get("lora_alpha")
        for pattern, value in (config.get("alpha_pattern") or {}).items():
            if re.match(rf"(.*\.)?({pattern})$", name):
                alpha = value
                break
        if alpha is None:
            return 1.0
        return float(alpha) / (sqrt(rank) if config.get("use_rslora") else rank)

    return strength


def add(loras, checkpoints, names):
    """Adds LoRAs to what the checkpoints will read. Checks all of them first.

    loras has files or pairs of a file and a strength, and names is one of the lists above.
    """
    from .diffusion import Checkpoint

    places = {}
    for checkpoint in checkpoints:
        for tensor in checkpoint.tensors:
            name = tensor.removesuffix(".weight")
            if name != tensor and len(checkpoint.shape(tensor)) == 2:
                places[_flat(name)] = checkpoint, name

    def targets(name):
        flat = _flat(name)
        if flat in places:
            return [places[flat]]
        for pattern, *to in names:
            found = re.fullmatch(pattern, flat)
            if found and all(found.expand(x) in places for x in to):
                return [places[found.expand(x)] for x in to]
        return None

    added, guided = [], []
    for lora in loras:
        given, strength = (lora, 1.0) if isinstance(lora, (str, Path)) else lora
        if not isfinite(strength):
            raise EngineError(f"the strength of {given} must be a finite number")
        path = _find(given)
        with open(path, "rb") as f:
            size, start = path.stat().st_size, f.read(9)
        if len(start) < 9 or start[8:] != b"{" or int.from_bytes(start[:8], "little") > size:
            raise EngineError(f"{given} is not a safetensors file")
        file = Checkpoint(path)
        pairs, alphas, unknown = {}, {}, []
        for key in file.tensors:
            ending = ENDING.search(key)
            if OTHERS.search(key):
                raise EngineError(
                    f"{given} is not a plain LoRA: it has {key}, and Ulmium only knows pairs of "
                    "lora_A and lora_B, or lora_down and lora_up"
                )
            if ending:
                side = "down" if ending[1] in ("A", "down") else "up"
                if pairs.setdefault(key[: ending.start()], {}).setdefault(side, key) != key:
                    raise EngineError(f"{given} has {key} twice")
            elif key.endswith(".alpha"):
                alphas[key.removesuffix(".alpha")] = key
            else:
                unknown.append(key)
        if unknown:
            raise EngineError(f"{given} has tensors that are no part of a LoRA: {_some(unknown)}")
        if not pairs:
            raise EngineError(f"{given} has no LoRA in it")
        lost = [name for name in {**pairs, **alphas} if targets(name) is None or name not in pairs]
        if lost:
            raise EngineError(
                f"{given} does not fit this model. {len(lost)} of its {len({**pairs, **alphas})} "
                f"parts match nothing: {_some(lost)}"
            )
        about = _metadata(path)
        if "reference_downscale_factor" in about:
            guided.append(given)
        scale_of, seen = _strengths(about), {}
        for name, pair in pairs.items():
            if len(pair) < 2:
                raise EngineError(f"{given} has only one of the two matrices of {name}")
            if seen.setdefault(_flat(name), name) != name:
                raise EngineError(f"{given} changes the same matrix as {seen[_flat(name)]}, {name}")
            found = targets(name)
            shapes = [checkpoint.matrix(x) for checkpoint, x in found]
            outputs, inputs = sum(o for o, _ in shapes), shapes[0][1]
            down, up = file.shape(pair["down"]), file.shape(pair["up"])
            if len(down) != 2 or len(up) != 2 or down[0] != up[1]:
                raise EngineError(f"the matrices of {name} in {given} do not fit together")
            if (up[0], down[1]) != (outputs, inputs):
                raise EngineError(
                    f"{given} was made for another model: its {name} is {up[0]} x {down[1]}, and "
                    f"here it is {outputs} x {inputs}"
                )
            rank = down[0]
            if name in alphas:
                scale = float(file.read(alphas[name]).reshape(-1)[0]) / rank
            else:
                scale = scale_of(name, rank)
            first = 0
            for (checkpoint, x), (count, _) in zip(found, shapes, strict=True):
                part = Part(file, pair["down"], pair["up"], strength * scale,
                            slice(first, first + count))  # fmt: skip
                first += count
                if part.scale:
                    added.append((checkpoint, x, part))
    for checkpoint, name, part in added:
        checkpoint.added.setdefault(name, []).append(part)
    for given in guided:
        print(
            f"ulmium: {given} was made to follow a reference video, which Ulmium cannot take yet, "
            "so the result will not follow one",
            file=sys.stderr,
        )
