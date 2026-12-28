# reference/ — Phase 0: golden data

This folder produces the reference (L0 in
[../docs/verification.md](../docs/verification.md)). It runs the official
mlx-lm library on the CPU and saves the values every later phase is checked
against.

## Setup

```bash
python3 -m venv reference/.venv
reference/.venv/bin/pip install -r reference/requirements.txt
```

The pinned versions install and run on this machine's Linux CPU (Python 3.10).
MLX's Linux build is CPU-only, which is enough here, but slow: about 3.5 s per
token.

## Checkpoint

Download `Qwen/Qwen3-0.6B-MLX-4bit` (about 317 MB) into `weights/`:

```bash
reference/.venv/bin/python -c "from huggingface_hub import snapshot_download; \
snapshot_download('Qwen/Qwen3-0.6B-MLX-4bit', local_dir='weights/Qwen3-0.6B-MLX-4bit')"
```

`huggingface_hub` is installed as a dependency of mlx-lm. Re-running the
command resumes an interrupted download.

## Scripts

Run each from the repo root, in this order. Add `-h` for options.

| Script | Purpose | Time |
|---|---|---|
| `scripts/export_weights.py` | Writes each checkpoint tensor to `weights/npy/<tensor name>.npy` (U32 codes as `<u4`, BF16 as `<u2` raw bits) plus `manifest.json`, and checks the tensor set against `docs/model.md` | seconds |
| `scripts/check_format.py` | Confirms the 4-bit packing order and the BF16 rounding rule against MLX | seconds |
| `scripts/dump_reference.py` | Feeds a prompt one token at a time through mlx-lm's own modules and saves every tap point to `reference/data/<run>/`. Requires bit-identical logits to mlx-lm's `model(...)` at every position. `--dtype float32` (default) is the golden reference; `--dtype bfloat16` is mlx-lm's default type. | about 7 s per position |
| `scripts/generate.py` | Plain greedy generation with mlx-lm's `stream_generate` (batched prompt). With `--run <run>`, requires the same tokens as that run's `tokens.npy`. `--chat` uses the chat template. | about 4 s per token |

```bash
P=reference/.venv/bin/python
$P reference/scripts/export_weights.py
$P reference/scripts/check_format.py
$P reference/scripts/dump_reference.py                    # run "default" (float32)
$P reference/scripts/generate.py --run default            # must print MATCH
$P reference/scripts/dump_reference.py --dtype bfloat16 --run bf16   # comparison run
$P reference/scripts/dump_reference.py --prompt "Hello" --max-new-tokens 4 --run hello
```

The default prompt is `def fibonacci(n):`, which continues as Python code.
This model answers questions properly only with `--chat`; as plain text,
`The capital of France is` continues as `" 1200000…"` on every path. That is
the model's real output, not a bug.

Why float32 is the reference: on the CPU, MLX's bf16 matmul keeps a bf16
running sum, so bf16 taps can be several percent off the true value. The
float32 run uses the same 4-bit weights and matches the C++ float model to
about 1e-5. Details in [../docs/number_formats.md](../docs/number_formats.md).

## Status

Phase 0 is done (2026-12-10): all four scripts run, `check_format.py`
confirms both format assumptions, and `generate.py` matches the dump's tokens.
Findings are recorded in [../docs/number_formats.md](../docs/number_formats.md).
