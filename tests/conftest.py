"""What the tests share: test data, and the outside references they compare with when they are present.

The tests that need no more than this package and NumPy always run. The others compare with a reference and are
skipped when it is missing:

- gguf-py, llama.cpp's Python package (``pip install gguf``): its ``gguf.quants`` decodes every format and
  encodes a few.
- ``TENSMATH_TEST_GGML``: the path of ggml's shared library ``libggml-base`` (from a build of llama.cpp with
  ``-DBUILD_SHARED_LIBS=ON``), whose ``ggml_quantize_chunk`` is what llama-quantize calls.
- ``TENSMATH_TEST_MODEL``: a GGUF file of float weights (F32, F16 or BF16), for real tensors to quantise.
- ``TENSMATH_TEST_QUANTIZED``: llama-quantize's output for ``TENSMATH_TEST_MODEL``; every tensor of it is compared
  with this package's.
- ``TENSMATH_TEST_IMATRIX``: the importance matrix it was made with, a GGUF file of llama-imatrix's; not set for one
  made without.
- ``TENSMATH_TEST_GGUF``: GGUF files of quantised weights, separated by the system's path separator (``:`` on
  Linux), whose tensors are decoded and compared with gguf-py's values.
"""

from __future__ import annotations

import os

import numpy as np
import pytest


def env_path(name: str) -> str:
    """The path in environment variable ``name``; the test is skipped if it is not set."""
    value = os.environ.get(name)
    if not value:
        pytest.skip(f"{name} is not set")
    return value


@pytest.fixture(scope="session")
def gguf():
    """gguf-py, or a skip if it is not installed."""
    return pytest.importorskip("gguf")


def weights_like(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    """Float32 values shaped like a model's weights: normal, of a model's size, with a few large outliers per row
    and an all-zero block, the cases where quantisers take their less common branches."""
    w = rng.standard_normal((rows, cols), dtype=np.float32) * np.float32(0.02)
    w[:, rng.integers(0, cols, size=4)] *= np.float32(40.0)
    if cols >= 256:
        w[0, :256] = 0.0
    return w


def same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two float32 arrays hold the same bits, but for which NaN two NaNs are (ggml leaves a NaN's sign and
    payload open: one only comes of a block whose scale is not a number)."""
    a, b = np.ascontiguousarray(a, dtype=np.float32).ravel(), np.ascontiguousarray(b, dtype=np.float32).ravel()
    if a.shape != b.shape:
        return False
    nan = np.isnan(a)
    return bool(np.array_equal(nan, np.isnan(b)) and np.array_equal(a[~nan].view(np.uint32), b[~nan].view(np.uint32)))
