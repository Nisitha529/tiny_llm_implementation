"""Run a prompt through mlx-lm one token at a time and save every tap point.

This is the L0 reference in docs/verification.md. The decode step below calls
mlx-lm's own modules (embed_tokens, the RMSNorms, the quantized projections,
RoPE, SDPA, the KV cache) in the same order as mlx_lm/models/qwen3.py, but
stops to save each intermediate value. At every position it also runs mlx-lm's
real model(...) call on a separate cache and requires the logits to be
bit-identical, so the taps are known to come from the real model.

Every token, prompt included, goes through the single-token decode path, as on
the FPGA. The next token is the argmax of the logits (greedy).

--dtype float32 (the default) is the golden reference for cpp/src/fp: the same
4-bit weights (their bf16 scales and biases convert to float32 exactly), with
float32 activations and arithmetic. --dtype bfloat16 is how mlx-lm runs the
checkpoint by default. On the CPU that path is imprecise: its quantized matmul
keeps a bf16 running sum (docs/number_formats.md), so a single projection
output can be several percent off. Keep a bf16 run for comparison only.

Output, in reference/data/<run>/:
  meta.json                   prompt, token counts, versions, tap list
  tokens.npy                  int32: prompt ids, then the greedy output ids
  pos{P}/embed.npy            float32, see docs/verification.md for the rest
  pos{P}/L{NN}_<tap>.npy
  pos{P}/final_norm.npy, pos{P}/logits.npy

Every tap is saved as float32. In a bfloat16 run each value is an exact bf16
value (bf16 -> float32 loses nothing).

Run from the repo root:
    reference/.venv/bin/python reference/scripts/dump_reference.py
    reference/.venv/bin/python reference/scripts/dump_reference.py --dtype bfloat16 --run bf16
    reference/.venv/bin/python reference/scripts/dump_reference.py \
        --prompt "Hello" --max-new-tokens 4 --run hello
"""
import argparse
import json
import shutil
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import make_prompt_cache

ROOT = Path(__file__).resolve().parents[2]

# Per-layer taps, in computation order. Keep docs/verification.md in step.
LAYER_TAPS = [
    "attn_norm",          # input_layernorm(x)                          [1024]
    "q", "k", "v",        # projections                                 [2048] [1024] [1024]
    "q_norm", "k_norm",   # after QK-norm (per head), before RoPE        [2048] [1024]
    "q_rope", "k_rope",   # after RoPE; k_rope and v go into the KV cache [2048] [1024]
    "attn",               # attention output, before o_proj             [2048]
    "o",                  # o_proj output                               [1024]
    "resid1",             # x + o                                       [1024]
    "mlp_norm",           # post_attention_layernorm                    [1024]
    "gate", "up",         # MLP projections                             [3072] [3072]
    "act",                # swiglu(gate, up) = silu(gate) * up          [3072]
    "down",               # down_proj output                            [1024]
    "out",                # resid1 + down = layer output                [1024]
]


def decode_step(model, token, cache):
    """One token through the model, mirroring mlx_lm/models/qwen3.py.

    Returns (taps, logits). taps maps file stem -> mx.array.
    """
    m = model.model
    taps = {}
    x = m.embed_tokens(mx.array([[token]]))
    taps["embed"] = x
    mask = create_attention_mask(x, cache[0])

    for n, (layer, c) in enumerate(zip(m.layers, cache)):
        a = layer.self_attn
        B, L, _ = x.shape
        t = {}

        # Attention block: Attention.__call__
        h = layer.input_layernorm(x)
        q, k, v = a.q_proj(h), a.k_proj(h), a.v_proj(h)
        qn = a.q_norm(q.reshape(B, L, a.n_heads, -1)).transpose(0, 2, 1, 3)
        kn = a.k_norm(k.reshape(B, L, a.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        vv = v.reshape(B, L, a.n_kv_heads, -1).transpose(0, 2, 1, 3)
        qr = a.rope(qn, offset=c.offset)
        kr = a.rope(kn, offset=c.offset)
        keys, values = c.update_and_fetch(kr, vv)
        att = scaled_dot_product_attention(qr, keys, values, cache=c, scale=a.scale, mask=mask)
        att = att.transpose(0, 2, 1, 3).reshape(B, L, -1)
        o = a.o_proj(att)

        # TransformerBlock.__call__
        r1 = x + o
        hm = layer.post_attention_layernorm(r1)
        g, u = layer.mlp.gate_proj(hm), layer.mlp.up_proj(hm)
        act = swiglu(g, u)
        d = layer.mlp.down_proj(act)
        x = r1 + d

        t.update(attn_norm=h, q=q, k=k, v=v, q_norm=qn, k_norm=kn, q_rope=qr, k_rope=kr,
                 attn=att, o=o, resid1=r1, mlp_norm=hm, gate=g, up=u, act=act, down=d, out=x)
        for name in LAYER_TAPS:
            taps[f"L{n:02d}_{name}"] = t[name]

    fn = m.norm(x)
    logits = m.embed_tokens.as_linear(fn)  # tied embeddings
    taps["final_norm"] = fn
    taps["logits"] = logits
    return taps, logits


def to_f32(a):
    # [1, heads, 1, 128] and [1, 1, n] both flatten to the C++ layout:
    # head-major, 128 values per head.
    return np.array(a.astype(mx.float32)).reshape(-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "weights" / "Qwen3-0.6B-MLX-4bit")
    ap.add_argument("--prompt", default="def fibonacci(n):")
    ap.add_argument("--max-new-tokens", type=int, default=8)
    ap.add_argument("--run", default="default", help="output folder name under reference/data/")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32",
                    help="activation type (default float32, the golden reference)")
    ap.add_argument("--taps-positions", type=int, default=None,
                    help="save full taps only for the first N positions (default: all); "
                         "logits and tokens are always saved")
    args = ap.parse_args()

    model, tokenizer = load(str(args.checkpoint))
    if args.dtype == "float32":
        model.set_dtype(mx.float32)  # floating parameters only; 4-bit codes untouched
    prompt_ids = tokenizer.encode(args.prompt)
    if not prompt_ids:
        raise SystemExit("prompt encodes to zero tokens")

    out_dir = ROOT / "reference" / "data" / args.run
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    cache = make_prompt_cache(model)
    check_cache = make_prompt_cache(model)  # for the real model(...) call
    tokens = list(prompt_ids)
    n_prompt = len(prompt_ids)
    n_positions = n_prompt + args.max_new_tokens - 1  # the last output is never fed back
    act_dtype = None

    for pos in range(n_positions):
        token = tokens[pos]
        taps, logits = decode_step(model, token, cache)
        want = model(mx.array([[token]]), cache=check_cache)
        mx.eval(taps, want)
        act_dtype = act_dtype or str(taps["embed"].dtype)
        if not mx.array_equal(logits, want).item():
            diff = mx.abs(logits.astype(mx.float32) - want.astype(mx.float32)).max().item()
            raise SystemExit(f"pos {pos}: tapped logits differ from model(...) by {diff}")

        if args.taps_positions is None or pos < args.taps_positions:
            pdir = out_dir / f"pos{pos}"
            pdir.mkdir()
            for name, a in taps.items():
                np.save(pdir / f"{name}.npy", to_f32(a))
        else:
            pdir = out_dir / f"pos{pos}"
            pdir.mkdir()
            np.save(pdir / "logits.npy", to_f32(taps["logits"]))

        nxt = int(mx.argmax(logits.reshape(-1)).item())
        if pos >= n_prompt - 1:
            tokens.append(nxt)
        shown = tokenizer.decode([token])
        print(f"pos {pos:3d}  in {token:6d} {shown!r:16s}"
              + (f"  -> next {nxt:6d} {tokenizer.decode([nxt])!r}" if pos >= n_prompt - 1 else ""))

    np.save(out_dir / "tokens.npy", np.array(tokens, dtype="<i4"))
    meta = {
        "prompt": args.prompt,
        "checkpoint": args.checkpoint.name,
        "n_prompt": n_prompt,
        "n_generated": len(tokens) - n_prompt,
        "n_positions": n_positions,
        "taps_positions": args.taps_positions if args.taps_positions is not None else n_positions,
        "dtype": args.dtype,
        "activation_dtype": act_dtype,
        "tap_dtype": "float32" if args.dtype == "float32" else "float32 holding exact bf16 values",
        "layer_taps": LAYER_TAPS,
        "versions": {p: version(p) for p in ("mlx", "mlx-lm", "numpy")},
        "output_text": tokenizer.decode(tokens[n_prompt:]),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"\nprompt {args.prompt!r} -> {meta['output_text']!r}")
    print(f"tokens: {tokens}")
    print(f"logits matched model(...) bit for bit at all {n_positions} positions")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
