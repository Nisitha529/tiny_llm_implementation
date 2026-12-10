"""Check the number-format assumptions in docs/number_formats.md against MLX.

1. 4-bit packing order: element j of a row is in bits 4*(j%8) .. 4*(j%8)+3 of
   word j/8, lowest nibble first (what cpp/src/common/qweights.cpp assumes).
   Decodes real matrices from weights/npy/ with numpy and compares them with
   mx.dequantize on the same bytes. mx.dequantize works in bf16 arithmetic
   (round after q*s, round again after + b), so the numpy decode does the same
   to get a bit-exact comparison. The float rule that qweights.cpp uses is
   reported alongside: it differs by at most about one bf16 rounding.
2. FP32 -> BF16 rounding: round to nearest, ties to even, every NaN -> 0x7FC0
   (what cpp/src/common/bf16.cpp does). Compares with MLX's astype(bfloat16).

Needs weights/npy/ from export_weights.py. Exits non-zero if a check fails.

Run from the repo root:
    reference/.venv/bin/python reference/scripts/check_format.py
"""
import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GROUP = 128


# ---------------------------------------------------------------- helpers

def bf16_bits_to_f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_rne(x):
    """Reference rounding, same as cpp/src/common/bf16.cpp."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    nan = (u & 0x7FFFFFFF) > 0x7F800000
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF
    r[nan] = 0x7FC0
    return r.astype(np.uint16)


def mx_bf16_bits(a):
    return np.array(a.astype(mx.bfloat16).view(mx.uint16))


def decode(codes, scales_bits, biases_bits, high_first=False, mlx_rounding=False):
    """numpy dequantize: code * scale + bias.

    mlx_rounding=False: in float32, one rounding at the add (what
                        cpp/src/common/qweights.cpp weight_at computes).
    mlx_rounding=True:  in bf16 arithmetic, rounding after the multiply and
                        again after the add (what mx.dequantize computes).
    """
    rows, words = codes.shape
    shifts = np.arange(8, dtype=np.uint32) * 4
    if high_first:
        shifts = shifts[::-1]
    q = ((codes[:, :, None] >> shifts) & 0xF).reshape(rows, words * 8).astype(np.float32)
    s = np.repeat(bf16_bits_to_f32(scales_bits), GROUP, axis=1)
    b = np.repeat(bf16_bits_to_f32(biases_bits), GROUP, axis=1)
    if not mlx_rounding:
        return q * s + b
    rnd = lambda x: bf16_bits_to_f32(f32_to_bf16_rne(x))
    return rnd(rnd(q * s) + b)


# ---------------------------------------------------------------- check 1

def check_packing(npy_dir, name, rows):
    codes = np.load(npy_dir / f"{name}.weight.npy")
    scales = np.load(npy_dir / f"{name}.scales.npy")
    biases = np.load(npy_dir / f"{name}.biases.npy")
    if rows is not None:
        codes, scales, biases = codes[rows], scales[rows], biases[rows]

    mx_codes = mx.array(codes)
    mx_s = mx.array(scales).view(mx.bfloat16)
    mx_b = mx.array(biases).view(mx.bfloat16)
    want = np.array(mx.dequantize(mx_codes, mx_s, mx_b, group_size=GROUP, bits=4)
                    .astype(mx.float32))

    low = decode(codes, scales, biases, mlx_rounding=True)
    high = decode(codes, scales, biases, high_first=True, mlx_rounding=True)
    flt = decode(codes, scales, biases)  # qweights.cpp weight_at rule
    exact_low = np.array_equal(low, want)
    exact_high = np.array_equal(high, want)
    # Difference in units of the group's step size |scale|: a scale-free measure.
    step = np.repeat(np.abs(bf16_bits_to_f32(scales)), GROUP, axis=1)
    steps = np.abs(flt - want) / np.maximum(step, 1e-30)

    print(f"  {name:34s} {str(low.shape):13s} lowest-first exact: {str(exact_low):5s} "
          f"highest-first exact: {str(exact_high):5s} | float rule vs MLX: "
          f"{np.mean(flt == want) * 100:.1f}% equal, max diff {steps.max():.3f} steps")
    return exact_low and not exact_high


# ---------------------------------------------------------------- check 2

def check_bf16_rounding():
    cases = np.array([
        0x3F800000, 0x40490FD0, 0x3F807FFF, 0x3F808001, 0x3F808000, 0x3F818000,
        0xBF808000, 0x3FFFFFFF, 0x7F7F7FFF, 0x7F7FFFFF, 0x7F800000, 0xFF800000,
        0x00000000, 0x80000000, 0x00000001, 0x00018000, 0x80000001,
    ], dtype=np.uint32)
    rng = np.random.default_rng(0)
    finite = rng.integers(0, 2**32, size=2_000_000, dtype=np.uint64).astype(np.uint32)
    finite = finite[(finite & 0x7FFFFFFF) < 0x7F800000]  # finite values only
    ok = True
    for label, bits in (("edge cases", cases), (f"{finite.size} random finite", finite)):
        x = bits.view(np.float32)
        mine = f32_to_bf16_rne(x)
        theirs = mx_bf16_bits(mx.array(x))
        bad = np.flatnonzero(mine != theirs)
        print(f"  {label:24s} mismatches: {bad.size}")
        for i in bad[:5]:
            print(f"    in 0x{bits[i]:08X}: ours 0x{mine[i]:04X}, MLX 0x{theirs[i]:04X}")
        ok &= bad.size == 0

    nans = np.array([0x7F800001, 0x7FFFFFFF, 0x7FC00000, 0xFFC00000, 0xFF800001], dtype=np.uint32)
    theirs = mx_bf16_bits(mx.array(nans.view(np.float32)))
    print("  NaN inputs -> MLX bits: " + ", ".join(
        f"0x{i:08X}->0x{o:04X}" for i, o in zip(nans, theirs)))
    print("    (ours: always 0x7FC0. Only matters if a NaN ever appears, which is a bug anyway.)")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--npy", type=Path, default=ROOT / "weights" / "npy")
    args = ap.parse_args()

    print("1. 4-bit packing order (numpy decode vs mx.dequantize, same bytes, bit-exact)")
    ok1 = True
    ok1 &= check_packing(args.npy, "model.embed_tokens", slice(0, 4096))
    ok1 &= check_packing(args.npy, "model.layers.0.self_attn.q_proj", None)
    ok1 &= check_packing(args.npy, "model.layers.13.mlp.down_proj", None)
    ok1 &= check_packing(args.npy, "model.layers.27.mlp.gate_proj", None)

    print("2. FP32 -> BF16 rounding (cpp/src/common/bf16.cpp rule vs MLX astype)")
    ok2 = check_bf16_rounding()

    print()
    print(f"packing order lowest-nibble-first: {'CONFIRMED' if ok1 else 'FAILED'}")
    print(f"bf16 round-to-nearest-even:        {'CONFIRMED' if ok2 else 'FAILED'}")
    if not (ok1 and ok2):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
