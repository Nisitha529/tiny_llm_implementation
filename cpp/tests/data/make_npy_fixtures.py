"""Write the small .npy files that tests/common/test_npy.cpp reads.

They are made by numpy itself, so the C++ reader is checked against the real
format, not only against its own writer. Re-run from the repo root with:
    python3 cpp/tests/data/make_npy_fixtures.py
"""
import os

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))


def save(name, arr):
    np.save(os.path.join(here, name), arr)


save("f4_3x4.npy", np.arange(12, dtype="<f4").reshape(3, 4))
save("u2_5.npy", np.array([0x3F80, 0x4049, 0x7FC0, 0x0000, 0xFFFF], dtype="<u2"))
save("u4_2x3.npy", np.array([[0x76543210, 1, 0xFFFFFFFF], [0, 2, 3]], dtype="<u4"))
save("u1_4.npy", np.array([1, 2, 3, 4], dtype="u1"))
save("f4_scalar.npy", np.array(2.5, dtype="<f4"))

# Format version 2.0 (4-byte header length). numpy only picks it for huge
# headers, so ask for it directly.
with open(os.path.join(here, "f4_v2.npy"), "wb") as f:
    np.lib.format.write_array(f, np.array([1.0, 2.0, 3.0], dtype="<f4"), version=(2, 0))

# Column-major (Fortran order). The reader must refuse it.
save("f4_fortran.npy", np.asfortranarray(np.arange(6, dtype="<f4").reshape(2, 3)))
