# Number formats

## Weights: 4-bit, groups of 128

This format is fixed by the checkpoint (`Qwen/Qwen3-0.6B-MLX-4bit`). Every
quantized matrix `[out, in]` is stored as three tensors:

| Tensor | Type | Shape | Contents |
|---|---|---|---|
| `.weight` | U32 | `[out, in/8]` | 8 unsigned 4-bit codes `q` (0…15) per word |
| `.scales` | BF16 | `[out, in/128]` | One scale `s` per group of 128 inputs |
| `.biases` | BF16 | `[out, in/128]` | One offset `b` per group |

The weight value is `w = q · s + b`. For a row of 1024 inputs that is 512
bytes of codes plus 8 × 4 bytes of scale and offset, which is 544 bytes, or
0.53125 bytes per weight.

**Code order inside each 32-bit word (confirmed):** element `j` sits in bits
`[4·(j%8)+3 : 4·(j%8)]`, lowest nibble first. `reference/scripts/check_format.py`
decodes four real matrices this way and gets output bit-identical to
`mx.dequantize`; the opposite order does not match.

**How MLX rounds when it dequantizes (measured):** `mx.dequantize` works in
bf16 arithmetic and rounds twice, `w = round_bf16(round_bf16(q · s) + b)`.
That matches 100% of elements; a single float rounding matches only about 35%.
`cpp/src/common/qweights.cpp` (`weight_at`) keeps the single float rounding,
which is closer to the exact value; it differs from MLX by at most 0.054 of a
quantization step (`|s|`). Expect that much difference in real-data tests of
`fp/embedding`.

**How MLX's bf16 matmul rounds on the CPU (measured):** with bf16 activations,
`mx.quantized_matmul` dequantizes each weight as above, rounds each product
`w·x` to bf16, and adds the products into a **bf16 running sum**, rounding
after every add. That reproduces its output for 100% of elements. Over 1024
or 3072 terms this loses a lot: in layer 0's `q_proj`, one output is 2.406
where the exact value is 2.594. With float32 activations (and float32
scales/biases, an exact conversion) `mx.quantized_matmul` agrees with the
exact sum to about 1e-5 × rms. So the golden reference dump uses float32
(`dump_reference.py --dtype float32`); see [verification.md](verification.md).
The bf16 behaviour is still useful later: it is one example of a cheap
datapath, and the `bf16` run shows its effect on the tokens.

Norm weights (`*_layernorm`, `q_norm`, `k_norm`, `model.norm`) are plain BF16.

## BF16

1 sign bit, 8 exponent bits and 7 mantissa bits: the top 16 bits of an FP32
value. Converting BF16 to FP32 is a 16-bit shift. Converting FP32 to BF16
rounds to nearest, ties to even. **Confirmed:** `cpp/src/common/bf16.cpp` and
MLX's `astype(bfloat16)` agree on all edge cases and on about 2 million random
finite values (`check_format.py`). Both turn every NaN into `0x7FC0`.

The mlx-lm reference runs every activation in bf16; the dumped tap files hold
those values as float32, which is exact.

## Activations: open decision

The reference computes with BF16 values and FP32 accumulation. The hardware
does not have to copy that, but every choice changes the outputs slightly.
Phase 1 measures each option on real weights before RTL starts.

| Option | Datapath | Cost on the Z7-20 | Expected accuracy |
|---|---|---|---|
| BF16 activations, FP32 accumulate | Floating-point add per multiply | Highest: FP adders in LUTs | Closest to the reference |
| Shared exponent per group of 128 | Integer `q × mantissa` MACs, one alignment per group | Medium | To be measured |
| int8 activations, scale per vector | Integer `q × int8` MACs | Lowest; several MACs can share a DSP | To be measured |

What to measure for each option, compared with the float C++ model:
- Per-layer error (max absolute error and cosine similarity).
- Logit error.
- Whether greedy decoding produces the same tokens over a fixed set of prompts.

Non-linear functions (`rsqrt`, `exp`, `sin`/`cos`, `silu`) also need a chosen
method (lookup table, polynomial or CORDIC) and precision. Record those here
too.

## Decision log

| Date | Decision | Reason | Evidence |
|---|---|---|---|
| 2026-11-07 | Weights stay in the checkpoint's 4-bit format | Avoids re-quantizing; matches tiny-llm | — |
| 2026-12-10 | 4-bit codes are unpacked lowest nibble first | Matches the checkpoint | `check_format.py`: bit-exact vs `mx.dequantize` on 4 matrices |
| 2026-12-10 | FP32→BF16 rounding is round-to-nearest-even, NaN → `0x7FC0` | Matches MLX | `check_format.py`: 0 mismatches on edge cases and ~2M random values |
| 2026-12-10 | `fp/` dequantizes in float with one rounding, not MLX's two bf16 roundings | `fp/` is the exact reference | Differs from `mx.dequantize` by ≤ 0.054 quantization steps |
| 2026-12-28 | The golden reference dump runs mlx-lm with float32 activations; the bf16 run is kept for comparison | MLX's CPU bf16 matmul keeps a bf16 running sum (several % error per output) | Reproduced bit-exact in numpy; the float32 run matches `fp::qmatvec` to ≤ 3.4e-5 × rms and gives the same tokens |
