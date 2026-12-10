# Roadmap

Goal: run Qwen3-0.6B (tiny-llm's model, 4-bit checkpoint) on the Zybo Z7-20,
with RTL kernels that use **approximations to cut latency and resources**,
while still producing the same greedy tokens as mlx-lm.

Update the status marks here as each step lands.

## How the models check each other

```
mlx-lm (L0)  →  cpp/src/fp (L1)  →  cpp/src/hw (L2)  →  RTL (L3)  →  FPGA (L4)
reference       exact math,          approximations,      bit-exact      bit-exact
                golden reference     bit-level RTL spec   vs hw          vs hw
```

| Model | Role | Allowed to approximate? |
|---|---|---|
| `fp/` | Golden reference: plain math in float/double | **No** |
| `hw/` | The design: number formats, rounding, rsqrt/exp/sigmoid approximations, accumulation order. Each choice is measured against `fp/`. | **Yes**, this is where every approximation lives |
| RTL | Implements `hw/` | No: must match `hw/` bit for bit |

Per-kernel error can mislead, so the final judge for every approximation is
whether the whole model still produces the same greedy tokens. Details:
[verification.md](verification.md).

## Phase 0: reference data ✅ (2026-12-10)

- [x] Python venv (`reference/.venv`, pinned in `reference/requirements.txt`)
- [x] Checkpoint `Qwen/Qwen3-0.6B-MLX-4bit` in `weights/`
- [x] `export_weights.py`: 704 tensors to `weights/npy/`
- [x] `check_format.py`: nibble order and BF16 rounding confirmed against MLX
- [x] `dump_reference.py`: every tap point for a prompt, checked bit-exact against mlx-lm's own forward
- [x] `generate.py`: mlx-lm's batched generation gives the same greedy tokens

## Phase 1a: float C++ model (golden reference)

| # | Step | Status | Notes |
|---|---|---|---|
| 1 | `common/bf16` | ✅ | |
| 2 | `fp/rmsnorm` | ✅ | Real-data test (case 8) now possible |
| 3 | `common/npy` | ✅ | |
| 4 | `common/qweights` | ✅ | |
| 5 | `fp/embedding` | | First test on real data: one row vs `pos0/embed.npy` |
| 6 | `fp/qmatvec` | | 97.5% of the work. Test per projection vs `L00_q.npy` etc. |
| 7 | `fp/vecops` | | `residual_add`, `argmax` |
| 8 | `fp/swiglu` | | vs `L00_act.npy` |
| 9 | `fp/rope` | | `L00_q_norm` → `L00_q_rope` |
| 10 | `model/kv_cache`, `fp/attention` | | Cache built from `k_rope`/`v` of earlier positions |
| 11 | `model/weights` | | Loads `weights/npy/` into `ModelWeights` |
| 12 | `model/qwen3` | | `test_layer` (layer 0 vs `L00_*`), then `test_generate` |

**Done when** the C++ float model produces the same greedy tokens as
`reference/data/<run>/tokens.npy` for every reference prompt.

## Phase 1b: hardware-exact C++ model (the approximations)

| # | Step | Notes |
|---|---|---|
| 1 | `tools/format_sweep` | Runs the whole model with chosen `hw` variants; reports per-layer error, logit error and token agreement |
| 2 | Activation format | BF16, shared exponent per group, or int8; pick by measurement and record in [number_formats.md](number_formats.md) |
| 3 | `hw/funcs` | rsqrt, exp, silu/sigmoid, sin/cos: each a table, piecewise-linear or bit-trick variant, with error sweeps in `test_funcs` |
| 4 | `hw/qmatvec` | Largest saving: integer `q × x` MACs, `s·Σqx + b·Σx` per group |
| 5 | Other `hw/` kernels | rmsnorm, rope, swiglu, attention (softmax), vecops |

**Done when** the `hw` model keeps the same greedy tokens, and each
approximation is in the decision log with its measured error.

## Phase 2: RTL

1. One small kernel first (`rmsnorm` or `vecops`) to prove the flow: a
   SystemVerilog module plus a Verilator testbench that links the `cpp/`
   library and requires output bits identical to `hw/`.
2. `qmatvec`, then the rest, one kernel at a time.
3. Accelerator top level, simulated with the tiny random-weight model
   (`kTinyTest`, about 1.8M MACs per token).

## Phase 3: FPGA

Vivado block design (AXI HP ports for DDR, AXI-Lite control), ARM software
(weight loader from SD card, tokenizer, driver), and a bit-exact check against
the `hw` model running on the ARM. Board budget: [zybo_z7_20.md](zybo_z7_20.md).

## Decisions that shape this order

| Decision | Reason |
|---|---|
| mlx-lm is the reference, not PyTorch | It runs the exact 4-bit checkpoint and arithmetic that tiny-llm uses |
| `fp/` stays exact; approximations live only in `hw/` | One fixed yardstick to measure every approximation against |
| Activation format is chosen by measurement (Phase 1b), not up front | Its accuracy cost can only be seen on the real model |
| `embedding` before `qmatvec` | One row of `weight_at` is the smallest real-data check of the 4-bit format |
| A kernel is tested alone before it is chained | A mismatch then points to one kernel |
