# Verification

Each level is checked against the one above it, so a mismatch points to one
specific step.

| Level | What | Checked against | Pass rule |
|---|---|---|---|
| L0 | mlx-lm running the checkpoint with float32 activations | — (this is the reference) | — |
| L1 | C++ float kernels and model (`cpp/src/fp`, `cpp/src/model`) | L0 dumps | Per-layer tolerance, same greedy tokens |
| L2 | C++ hardware-exact kernels (`cpp/src/hw`) | L1 | Error budget from [number_formats.md](number_formats.md), same greedy tokens |
| L3 | RTL in Verilator (`rtl/`) | L2 | **Bit-exact** |
| L4 | FPGA on the Zybo (`fpga/`) | L2 running on the ARM | **Bit-exact** |

L3 and L4 must match exactly, because any difference there is a bug, not
rounding. Tolerance-based checks stop at L2.

## Reference data (L0)

`reference/scripts/dump_reference.py` (Phase 0) feeds one prompt through
mlx-lm one token at a time, the same single-token path the FPGA uses, and
saves the value at each tap point as a `.npy` file. At every position it
checks that its logits are bit-identical to mlx-lm's own `model(...)` call.
Output goes to `reference/data/<run>/`, which git ignores.

There are two runs of the same prompt:

| Run | `--dtype` | Use |
|---|---|---|
| `default` | `float32` | **The golden reference.** Same 4-bit weights (their bf16 scales and biases convert to float32 exactly), float32 arithmetic. The C++ real-data tests use this run. |
| `bf16` | `bfloat16` | How mlx-lm runs the checkpoint by default. On the CPU its matmul keeps a bf16 running sum ([number_formats.md](number_formats.md)), so its taps can be several percent off. For comparison only. |

Both runs currently give the same greedy tokens.

Files in each run:

| File | Contents |
|---|---|
| `meta.json` | Prompt, token counts, mlx/mlx-lm/numpy versions, tap list |
| `tokens.npy` | `int32`: prompt token ids followed by the greedy output ids |
| `pos{P}/embed.npy` | Embedding output [1024] |
| `pos{P}/L{NN}_attn_norm.npy` | After `input_layernorm` [1024] |
| `pos{P}/L{NN}_q.npy`, `_k.npy`, `_v.npy` | Projection outputs [2048], [1024], [1024] |
| `pos{P}/L{NN}_q_norm.npy`, `_k_norm.npy` | After QK-norm, before RoPE [2048], [1024] |
| `pos{P}/L{NN}_q_rope.npy`, `_k_rope.npy` | After RoPE [2048], [1024] |
| `pos{P}/L{NN}_attn.npy` | Attention output, before `o_proj` [2048] |
| `pos{P}/L{NN}_o.npy` | `o_proj` output [1024] |
| `pos{P}/L{NN}_resid1.npy` | After the first residual add [1024] |
| `pos{P}/L{NN}_mlp_norm.npy` | After `post_attention_layernorm` [1024] |
| `pos{P}/L{NN}_gate.npy`, `_up.npy` | MLP projections [3072] |
| `pos{P}/L{NN}_act.npy` | SwiGLU output, `silu(gate) · up` [3072] |
| `pos{P}/L{NN}_down.npy` | `down_proj` output [1024] |
| `pos{P}/L{NN}_out.npy` | Layer output [1024] |
| `pos{P}/final_norm.npy`, `logits.npy` | Final norm [1024] and logits [151,936] |

- `P` is the token position (prompt tokens first) and `NN` the layer number (00–27).
- Every tap is 1-D `float32` (in the `bf16` run, each holds an exact bf16 value). Per-head values are
  head-major: head `h` is elements `128·h … 128·h+127`.
- The KV cache at position `P` is `L{NN}_k_rope` and `L{NN}_v` from positions
  `0 … P`, so attention can be tested without a separate cache dump.
- Each pair of neighbouring taps is a kernel's input and output, for example
  `L00_q_norm` → `L00_q_rope` for `rope`, or `L00_mlp_norm` → `L00_gate` for
  `qmatvec`.

## Unit tests (L1, L2)

Each kernel gets:
1. A test on small hand-checkable inputs.
2. A test on random inputs against a simple float implementation.
3. A test on real tap-point data from `reference/data/`.

Tests 1 and 2 run as ctest entry `test_<x>`. Test 3 is the same program run
with `--real`, registered as `test_<x>_real` with the label `real`. The data
is not in git, so without it test 3 reports **skipped**, not failed. It also
skips a run that is not float32. `TINYLLM_REF_RUN=<run>` picks another run.

```bash
ctest --test-dir build/cpp -LE real    # hand-built and random tests only
ctest --test-dir build/cpp -L real     # real-data tests only
```

How close `fp/` is to the float32 reference (measured 2026-12-28; `swiglu`
and `rope` 2026-12-29; `attention` 2026-12-31):

| Kernel | Agreement |
|---|---|
| `embedding` | Bit-exact |
| `vecops` | Residual adds bit-exact; argmax picks mlx-lm's token |
| `qmatvec` | ≤ 3.4e-5 × rms (limit 1e-4), cosine 1.0000000 |
| `rmsnorm` | ≤ 2.7e-6 relative per element (limit 1e-5) |
| `swiglu` | ≤ 9.0e-7 relative per element (limit 5e-6) |
| `rope` | ≤ 5.3e-7 rad angle error per pair (limit (p + 1) × 2.4e-7 at position p); position 0 bit-exact |
| `attention` | ≤ 3.0e-5 × rms (limit 1e-4), cosine 1.0000000; position 0 bit-exact |

## RTL tests (L3)

Each Verilator testbench is C++ and links the `cpp/` library. It drives
random and real inputs into the RTL module, runs the L2 kernel on the same
inputs, and requires identical output bits. The full accelerator is first
simulated with a tiny random-weight model (`kTinyTest` in
`cpp/include/tinyllm/qwen3_config.hpp`, about 1.8M MACs per token), because
the real model is too slow to simulate.
