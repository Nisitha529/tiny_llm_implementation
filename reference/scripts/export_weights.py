"""Write every checkpoint tensor to weights/npy/<tensor name>.npy.

The C++ loader (cpp/src/model/weights.cpp) reads these files. Bytes are copied
unchanged, so nothing is rounded or re-quantized:
  U32  (packed 4-bit codes)                      -> "<u4"
  BF16 (4-bit scales/biases, RMSNorm weights)    -> "<u2" holding the raw bits

Also writes weights/npy/manifest.json listing every tensor's dtype and shape,
and checks that the tensor set matches docs/model.md.

Run from the repo root:
    reference/.venv/bin/python reference/scripts/export_weights.py
"""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

QUANTIZED = [
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
]
NORMS = [
    "input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm",
]


def to_numpy(name, a):
    if a.dtype == mx.bfloat16:
        return np.array(a.view(mx.uint16)).astype("<u2", copy=False)
    if a.dtype == mx.uint32:
        return np.array(a).astype("<u4", copy=False)
    raise ValueError(f"{name}: unexpected dtype {a.dtype}")


def expected_names(layers):
    names = ["model.norm.weight"]
    for suffix in ("weight", "scales", "biases"):
        names.append(f"model.embed_tokens.{suffix}")
    for n in range(layers):
        for q in QUANTIZED:
            for suffix in ("weight", "scales", "biases"):
                names.append(f"model.layers.{n}.{q}.{suffix}")
        for norm in NORMS:
            names.append(f"model.layers.{n}.{norm}.weight")
    return set(names)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "weights" / "Qwen3-0.6B-MLX-4bit")
    ap.add_argument("--out", type=Path, default=ROOT / "weights" / "npy")
    args = ap.parse_args()

    config = json.loads((args.checkpoint / "config.json").read_text())
    quant = config.get("quantization", {})
    print(f"config: {config['num_hidden_layers']} layers, hidden {config['hidden_size']}, "
          f"quantization {quant}")
    if quant.get("bits") != 4 or quant.get("group_size") != 128:
        raise SystemExit("expected 4-bit weights in groups of 128 (docs/number_formats.md)")

    files = sorted(args.checkpoint.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"no .safetensors files in {args.checkpoint}")

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    total_bytes = 0
    for f in files:
        for name, a in mx.load(str(f)).items():
            arr = to_numpy(name, a)
            np.save(args.out / f"{name}.npy", arr)
            manifest[name] = {"dtype": arr.dtype.str, "shape": list(arr.shape)}
            total_bytes += arr.nbytes

    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")

    want = expected_names(config["num_hidden_layers"])
    missing = sorted(want - manifest.keys())
    extra = sorted(manifest.keys() - want)
    print(f"wrote {len(manifest)} tensors, {total_bytes / 1e6:.1f} MB, to {args.out}")
    if extra:
        print(f"note: {len(extra)} tensors not in docs/model.md: {extra[:5]}")
    if missing:
        raise SystemExit(f"missing {len(missing)} expected tensors, e.g. {missing[:5]}")
    print("tensor set matches docs/model.md")


if __name__ == "__main__":
    main()
