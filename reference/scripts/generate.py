"""Plain greedy generation with mlx-lm's own stream_generate.

An independent check on dump_reference.py: mlx-lm processes the prompt in one
batch here (not one token at a time), so this path shares no decode code with
the dump. With --run, the output tokens are compared against that run's
tokens.npy.

Run from the repo root:
    reference/.venv/bin/python reference/scripts/generate.py --run default
    reference/.venv/bin/python reference/scripts/generate.py --prompt "Hello" -n 20
    reference/.venv/bin/python reference/scripts/generate.py --chat --prompt "What is 2+2?"
"""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load, stream_generate

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, default=ROOT / "weights" / "Qwen3-0.6B-MLX-4bit")
    ap.add_argument("--prompt", default=None, help="default: the --run's prompt")
    ap.add_argument("-n", "--max-new-tokens", type=int, default=None)
    ap.add_argument("--run", default=None, help="compare with reference/data/<run>/tokens.npy")
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default=None,
                    help="activation type (default: the --run's, else float32)")
    ap.add_argument("--chat", action="store_true",
                    help="wrap the prompt in the model's chat template (not used by the dumps)")
    args = ap.parse_args()

    want = None
    if args.run:
        run_dir = ROOT / "reference" / "data" / args.run
        meta = json.loads((run_dir / "meta.json").read_text())
        want = np.load(run_dir / "tokens.npy").tolist()
        args.prompt = args.prompt or meta["prompt"]
        args.max_new_tokens = args.max_new_tokens or meta["n_generated"]
        args.dtype = args.dtype or meta.get("dtype", "bfloat16")
    args.dtype = args.dtype or "float32"
    args.prompt = args.prompt or "def fibonacci(n):"
    args.max_new_tokens = args.max_new_tokens or 32

    model, tokenizer = load(str(args.checkpoint))
    if args.dtype == "float32":
        model.set_dtype(mx.float32)
    if args.chat:
        msgs = [{"role": "user", "content": args.prompt}]
        prompt_ids = tokenizer.apply_chat_template(msgs, add_generation_prompt=True,
                                                   enable_thinking=False)
    else:
        prompt_ids = tokenizer.encode(args.prompt)

    out = []
    for r in stream_generate(model, tokenizer, prompt_ids, max_tokens=args.max_new_tokens):
        out.append(int(r.token))  # default sampler is argmax (greedy)

    tokens = list(prompt_ids) + out
    print(f"[{args.dtype}] prompt {args.prompt!r} -> {tokenizer.decode(out)!r}")
    print(f"tokens: {tokens}")

    if want is not None:
        if tokens == want:
            print(f"MATCH: same {len(out)} greedy tokens as reference/data/{args.run}/tokens.npy")
        else:
            first = next(i for i in range(min(len(tokens), len(want)))
                         if tokens[i] != want[i]) if tokens[:len(want)] != want[:len(tokens)] \
                else min(len(tokens), len(want))
            print(f"MISMATCH at index {first}: generate {tokens[first:first + 4]}, "
                  f"dump {want[first:first + 4]}")
            raise SystemExit(1)


if __name__ == "__main__":
    main()
