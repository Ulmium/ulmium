"""Checks which matrices LoRAs change and by how much. Only the last tests need a GPU."""

import json

import numpy as np
import pytest

from test_diffusion import (  # noqa: F401
    DIM,
    HIDDEN,
    Files,
    flux2_files,
    kernels,
    off,
    rng,
    same_numbers,
    zimage_files,
)
from ulmium import lora
from ulmium.diffusion import PLAIN, Checkpoint, padded
from ulmium.engine import EngineError
from ulmium.gpu import Program

RANK = 4


class Lora:
    """Writes a LoRA, whose numbers may have any type."""

    def __init__(self, a="lora_A.weight", b="lora_B.weight"):
        self.endings, self.raw = (a, b), {}

    def add(self, name, outputs, inputs, alpha=None, size=0.03):
        down = rng.normal(size=(RANK, inputs)).astype(np.float32)
        up = rng.normal(size=(outputs, RANK)).astype(np.float32) * size / inputs**0.5
        for ending, x in zip(self.endings, (down, up), strict=True):
            self.raw[f"{name}.{ending}"] = x
        if alpha is not None:
            self.raw[name + ".alpha"] = np.array(alpha, np.float32)
        return up @ down

    def write(self, path, **about):
        header, at = {"__metadata__": about} if about else {}, 0
        for name, a in self.raw.items():
            header[name] = {"dtype": "F32", "shape": a.shape, "data_offsets": [at, at + a.nbytes]}
            at += a.nbytes
        head = json.dumps(header).encode()
        path.write_bytes(
            len(head).to_bytes(8, "little")
            + head
            + b"".join(a.tobytes() for a in self.raw.values())
        )
        return path


@pytest.fixture
def flux(tmp_path):
    f = flux2_files()
    f.write(tmp_path / "0.safetensors")
    return Checkpoint(tmp_path / "0.safetensors")


def product(checkpoint, name):
    up, down = checkpoint.change(name)
    return up @ down


Q = "transformer_blocks.1.attn.to_q"


@pytest.mark.parametrize("name", [
    "transformer." + Q, "diffusion_model." + Q, "base_model.model." + Q, Q,
    "lora_unet_" + Q.replace(".", "_"), "lycoris_" + Q.replace(".", "_"),
])  # fmt: skip
@pytest.mark.parametrize("ends", [
    ("lora_A.weight", "lora_B.weight"), ("lora_A.default.weight", "lora_B.default.weight"),
    ("lora_down.weight", "lora_up.weight"), ("lora.down.weight", "lora.up.weight"),
])  # fmt: skip
def test_names(flux, tmp_path, name, ends):
    file = Lora(*ends)
    want = file.add(name, DIM, DIM)
    lora.add([file.write(tmp_path / "l.safetensors")], [flux], lora.FLUX2)
    assert list(flux.added) == [Q] and off(product(flux, Q), want) < 1e-6


def test_strength_alpha_and_several(flux, tmp_path):
    one, two, three = Lora(), Lora(), Lora()
    a, b = one.add(Q, DIM, DIM, alpha=2), two.add(Q, DIM, DIM)
    three.add(Q, DIM, DIM)
    files = [(x.write(tmp_path / f"{i}.safetensors"), s)
             for i, (x, s) in enumerate(((one, 0.5), (two, -1.5), (three, 0)))]  # fmt: skip
    lora.add(files, [flux], lora.FLUX2)
    assert off(product(flux, Q), a * 0.5 * 2 / RANK - 1.5 * b) < 1e-6


def test_alpha_in_metadata(flux, tmp_path):
    file = Lora()
    a, b = file.add("transformer." + Q, DIM, DIM), file.add("transformer.proj_out", 128, DIM)
    config = {"transformer.lora_alpha": 8, "transformer.alpha_pattern": {"proj_out": 6},
              "transformer.use_rslora": True}  # fmt: skip
    path = file.write(tmp_path / "l.safetensors", lora_adapter_metadata=json.dumps(config))
    lora.add([path], [flux], lora.FLUX2)
    assert off(product(flux, Q), a * 4) < 1e-6 and off(product(flux, "proj_out"), b * 3) < 1e-6


def test_warns_about_reference_videos(flux, tmp_path, capsys):
    file = Lora()
    change = file.add(Q, DIM, DIM)
    lora.add([file.write(tmp_path / "plain.safetensors")], [flux], lora.FLUX2)
    assert not capsys.readouterr().err
    path = file.write(tmp_path / "guided.safetensors", reference_downscale_factor="2")
    lora.add([path], [flux], lora.FLUX2)
    err = capsys.readouterr().err
    assert err.count("reference video") == 1 and str(path) in err
    # It is added all the same.
    assert len(flux.added[Q]) == 2 and off(product(flux, Q), change * 2) < 1e-6


def test_other_names_of_flux2(flux, tmp_path):
    file = Lora("lora_down.weight", "lora_up.weight")
    qkv = file.add("diffusion_model.double_blocks.0.txt_attn.qkv", 3 * DIM, DIM)
    mlp = file.add("diffusion_model.double_blocks.1.img_mlp.2", DIM, HIDDEN)
    one = file.add("diffusion_model.single_blocks.1.linear1", 3 * DIM + 2 * HIDDEN, DIM)
    out = file.add("transformer.transformer_blocks.0.attn.to_out.0", DIM, DIM)
    lora.add([file.write(tmp_path / "l.safetensors")], [flux], lora.FLUX2)
    want = {f"transformer_blocks.0.attn.add_{x}_proj": part
            for x, part in zip("qkv", np.split(qkv, 3), strict=True)}  # fmt: skip
    want |= {
        "transformer_blocks.1.ff.linear_out": mlp,
        "single_transformer_blocks.1.attn.to_qkv_mlp_proj": one,
        "transformer_blocks.0.attn.to_out": out,
    }
    assert set(flux.added) == set(want)
    assert all(off(product(flux, name), x) < 1e-6 for name, x in want.items())


def test_other_names_of_zimage(tmp_path):
    f, file = zimage_files(), Lora()
    f.write(tmp_path / "0.safetensors")
    model = Checkpoint(tmp_path / "0.safetensors")
    qkv = file.add("diffusion_model.layers.1.attention.qkv", 3 * DIM, DIM)
    out = file.add("diffusion_model.layers.1.attention.out", DIM, DIM)
    last = file.add("diffusion_model.final_layer.linear", 64, DIM)
    time = file.add("diffusion_model.t_embedder.mlp.0", 512, 256)
    lora.add([file.write(tmp_path / "l.safetensors")], [model], lora.ZIMAGE)
    at = "layers.1.attention.to_"
    want = {at + x: part for x, part in zip("qkv", np.split(qkv, 3), strict=True)}
    want |= {at + "out.0": out, "all_final_layer.2-1.linear": last, "t_embedder.mlp.0": time}
    assert set(model.added) == set(want)
    assert all(off(product(model, name), x) < 1e-6 for name, x in want.items())
    # What is read as numbers changes too.
    assert off(model.read("t_embedder.mlp.0.weight"), f.real["t_embedder.mlp.0"] + time) < 1e-6


def test_other_names_of_ltx(tmp_path):
    f, file = Files(), Lora()
    want, block = {}, "transformer.transformer_blocks.0."
    for name, other, outputs, inputs in (
        (block + "attn1.to_out", "transformer_blocks.0.attn1.to_out.0", 128, 64),
        (block + "audio_to_video_attn.to_out", "transformer_blocks.0.audio_to_video_attn.to_out.0",
         64, 128),
        (block + "audio_ff.proj_in", "transformer_blocks.0.audio_ff.net.0.proj", 256, 64),
        (block + "ff.proj_out", "transformer_blocks.0.ff.net.2", 64, 256),
        ("transformer.adaln_single.emb.timestep_embedder.linear1",
         "adaln_single.emb.timestep_embedder.linear_1", 64, 64),
    ):  # fmt: skip
        f.linear(name, outputs, inputs)
        want[name] = file.add("diffusion_model." + other, outputs, inputs)
    f.write(tmp_path / "t.safetensors")
    g, name = Files(), "video_embeddings_connector.transformer_1d_blocks.0.attn1.to_q"
    g.linear("connector." + name, 64, 128)
    g.write(tmp_path / "c.safetensors")
    text = file.add("diffusion_model." + name, 64, 128)
    parts = [Checkpoint(tmp_path / f"{x}.safetensors") for x in "tc"]
    lora.add([file.write(tmp_path / "l.safetensors")], parts, lora.LTX)
    assert set(parts[0].added) == set(want)
    assert all(off(product(parts[0], name), x) < 1e-6 for name, x in want.items())
    assert off(product(parts[1], "connector." + name), text) < 1e-6
    some = np.array([3, 1])
    name = block + "attn1.to_out"
    assert off(parts[0].rows(name, some), (f.real[name] + want[name])[some]) < 1e-6


def test_what_does_not_fit(flux, tmp_path):
    def error(file, **about):
        with pytest.raises(EngineError) as e:
            lora.add([file.write(tmp_path / "bad.safetensors", **about)], [flux], lora.FLUX2)
        assert not flux.added
        return str(e.value)

    file = Lora()
    file.add(Q, DIM, DIM)
    file.add("transformer.blocks.7.attn.to_q", DIM, DIM)
    assert "1 of its 2 parts match nothing: transformer.blocks.7.attn.to_q" in error(file)
    file = Lora()
    file.add(Q, 2 * DIM, DIM)
    assert "made for another model" in error(file)
    file = Lora()
    file.add(Q, DIM, DIM)
    file.raw.pop(Q + ".lora_B.weight")
    assert "only one of the two" in error(file)
    file = Lora()
    file.add(Q, DIM, DIM)
    file.raw[Q + ".lora_B.weight"] = np.zeros((DIM, RANK + 1), np.float32)
    assert "do not fit together" in error(file)
    file = Lora()
    file.add(Q, DIM, DIM)
    file.add("transformer." + Q, DIM, DIM)
    assert "changes the same matrix" in error(file)
    for name in (Q + ".dora_scale", Q + ".lokr_w1", Q + ".hada_w1_a", Q + ".diff_b"):
        file = Lora()
        file.add(Q, DIM, DIM)
        file.raw[name] = np.ones((DIM, 1), np.float32)
        assert "not a plain LoRA" in error(file)
    file = Lora()
    file.raw["something"] = np.ones(4, np.float32)
    assert "no part of a LoRA" in error(file)
    file = Lora()
    file.raw[Q + ".alpha"] = np.ones((), np.float32)
    assert "no LoRA in it" in error(file)
    (tmp_path / "text.safetensors").write_text("<html>not found</html>")
    for path, words in (("text.safetensors", "not a safetensors file"), ("no.txt", "no LoRA file")):
        with pytest.raises(EngineError, match=words):
            lora.add([tmp_path / path], [flux], lora.FLUX2)
    with pytest.raises(EngineError, match="finite"):
        lora.add([("x", float("nan"))], [flux], lora.FLUX2)


def test_command_line():
    assert lora.parse("a/b.safetensors") == ("a/b.safetensors", 1.0)
    assert lora.parse("a/b.safetensors:-0.5") == ("a/b.safetensors", -0.5)
    assert lora.parse("odd:name.safetensors") == ("odd:name.safetensors", 1.0)


@pytest.mark.parametrize("quantized", [True, False])
def test_weights_change(kernels, tmp_path, quantized):  # noqa: F811
    f, file, name = Files(), Lora(), "transformer_blocks.0.attn.to_q"
    f.linear(name, DIM, HIDDEN)
    if not quantized:
        f.raw = {name + ".weight": ("F32", f.real[name].astype(np.float32))}
    f.write(tmp_path / "0.safetensors")
    file.add(name, DIM, HIDDEN, size=0.002)
    # One group of inputs does not change, and must not be rounded again.
    down = file.raw[name + ".lora_A.weight"]
    down[:, 64:128] = 0
    changes = file.raw[name + ".lora_B.weight"] @ down
    path = file.write(tmp_path / "l.safetensors")
    x = rng.normal(size=(40, HIDDEN)).astype(np.float32)

    def run(*loras):
        c = Checkpoint(tmp_path / "0.safetensors")
        lora.add(loras, [c], lora.FLUX2)
        linear, made = kernels.load(c, name), kernels.gpu.memory(padded(40) * DIM * 4)
        p = Program()
        kernels.product(p, kernels.exact, linear, 40, kernels.rounded(x), made, PLAIN)
        kernels.gpu.run(p)
        weights = linear.weights.array(np.uint8, DIM // 64, HIDDEN // 64, 64 * 64)[:, 1].copy()
        return made.array(np.float32, padded(40), DIM)[:40].copy(), weights

    plain, weights = run()
    changed, new = run(path)
    assert off(changed, x @ (f.real[name] + changes).T) < 0.01
    assert np.array_equal(weights, new)
    # Rounding loses none of it, though it is smaller than the steps of the weights.
    share = np.vdot(changed - plain, x @ changes.T) / np.vdot(x @ changes.T, x @ changes.T)
    print("share", share)
    assert abs(share - 1) < 0.05
    assert np.array_equal(run((path, 0))[0], plain)
