"""Encoding compared with ggml's own quantisers: the same bytes as ``ggml_quantize_chunk``, which is what
llama-quantize calls for each tensor, with an importance matrix's weights and without. For every format this
package writes that ggml's function writes (all but F64 and F8_E4M3).

Needs ggml's shared library ``libggml-base`` (TENSMATH_TEST_GGML: its path). The weights are those of the GGUF
file TENSMATH_TEST_MODEL if it is set (a sample of each tensor's rows, TENSMATH_TEST_ROWS of them, 16 if unset), or
made up to look like a model's.
"""

from __future__ import annotations

import ctypes
import os

import numpy as np
import pytest

import tensmath

from conftest import env_path, weights_like

# ggml_quantize_chunk writes these; F64 and F8_E4M3 are not among its types.
FORMATS = [n for n in tensmath.QUANTIZE_FORMATS if n not in ("F64", "F8_E4M3")]


@pytest.fixture(scope="module")
def ggml():
    lib = ctypes.CDLL(env_path("TENSMATH_TEST_GGML"))
    # size_t ggml_quantize_chunk(enum ggml_type type, const float * src, void * dst, int64_t start,
    #                            int64_t nrows, int64_t n_per_row, const float * imatrix);
    lib.ggml_quantize_chunk.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p,
    ]  # fmt: skip
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_requires_imatrix.argtypes = [ctypes.c_int]
    lib.ggml_quantize_requires_imatrix.restype = ctypes.c_bool
    lib.ggml_quantize_init.argtypes = [ctypes.c_int]
    lib.ggml_quantize_init.restype = None
    return lib


def ggml_quantize(lib, code: int, rows: np.ndarray, row_bytes: int, weights: np.ndarray | None = None) -> np.ndarray:
    rows = np.ascontiguousarray(rows, dtype=np.float32)
    out = np.zeros((rows.shape[0], row_bytes), np.uint8)
    lib.ggml_quantize_init(code)
    written = lib.ggml_quantize_chunk(code, rows.ctypes.data, out.ctypes.data, 0, rows.shape[0], rows.shape[1],
                                      None if weights is None else weights.ctypes.data)
    assert written == out.nbytes
    return out


def code_of(name: str) -> int:
    return next(f[1] for f in tensmath._native.formats() if f[0] == name)


def weights() -> list[tuple[str, np.ndarray]]:
    """(name, rows of float32 values) for each tensor to quantise."""
    path = os.environ.get("TENSMATH_TEST_MODEL")
    if not path:
        rng = np.random.default_rng(1)
        return [(f"made-up {cols}", weights_like(rng, 64, cols)) for cols in (256, 2048, 5632)]
    gguf = pytest.importorskip("gguf")
    count = int(os.environ.get("TENSMATH_TEST_ROWS", "16"))
    found = []
    for tensor in gguf.GGUFReader(path).tensors:
        if len(tensor.shape) < 2 or tensor.tensor_type.name not in ("F32", "F16", "BF16"):
            continue
        data = np.asarray(tensor.data)
        data = data.reshape(-1, data.shape[-1])
        picked = data[np.unique(np.linspace(0, data.shape[0] - 1, count).astype(np.int64))]
        found.append((tensor.name, gguf.quants.dequantize(picked, tensor.tensor_type)))
    assert found, f"{path} has no float tensors of two or more dimensions"
    return found


@pytest.fixture(scope="module")
def tensors():
    return weights()


@pytest.mark.parametrize("name", FORMATS)
def test_same_bytes_as_ggml(ggml, tensors, name):
    code = code_of(name)
    assert not ggml.ggml_quantize_requires_imatrix(code)
    values, nbytes = tensmath.block_size(name)
    compared = 0
    for tensor, rows in tensors:
        if rows.shape[1] % values:
            continue
        want = ggml_quantize(ggml, code, rows, rows.shape[1] // values * nbytes)
        got = tensmath.quantize(rows, name)
        if not np.array_equal(got, want):
            row, at = np.argwhere(got != want)[0]
            pytest.fail(f"{tensor}: first difference in row {row}, block {at // nbytes} (byte {at})")
        compared += rows.size
    assert compared > 0


@pytest.mark.parametrize("name", [*FORMATS, "IQ2_XXS", "IQ2_XS", "IQ1_S"])
def test_same_bytes_as_ggml_with_importance(ggml, tensors, name):
    """With weights as a matrix has them (the mean squares of activations, over several decades), some columns' zero. The
    formats that read none are here too: ggml writes them as without."""
    code = code_of(name)
    values, nbytes = tensmath.block_size(name)
    rng = np.random.default_rng(2)
    compared = 0
    for tensor, rows in tensors:
        if rows.shape[1] % values:
            continue
        weights = np.exp(rng.normal(-3.0, 2.5, rows.shape[1])).astype(np.float32)
        weights[rng.integers(0, rows.shape[1], size=rows.shape[1] // 50)] = 0.0
        want = ggml_quantize(ggml, code, rows, rows.shape[1] // values * nbytes, weights)
        got = tensmath.quantize(rows, name, importance=weights)
        if not np.array_equal(got, want):
            row, at = np.argwhere(got != want)[0]
            pytest.fail(f"{tensor}: first difference in row {row}, block {at // nbytes} (byte {at})")
        compared += rows.size
    assert compared > 0
