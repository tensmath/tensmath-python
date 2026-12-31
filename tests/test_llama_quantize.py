"""A whole file: llama-quantize's output compared, tensor by tensor, with this package's.

TENSMATH_TEST_MODEL is a GGUF file of float weights and TENSMATH_TEST_QUANTIZED llama-quantize's output for it,
made without an importance matrix (for example ``llama-quantize model-bf16.gguf model-q4_k.gguf Q4_K``) or with
the one TENSMATH_TEST_IMATRIX names (``llama-quantize --imatrix imatrix.gguf ...``). For each
tensor of the output, the input's tensor is decoded to float32 (as llama-quantize does: exactly, for F32, F16 and
BF16) and quantised here to the format llama-quantize chose for it; the bytes must be the same. Tensors that
llama-quantize kept in their float format are compared the same way.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import tensmath

from conftest import env_path


def matrix(gguf, path: str | None) -> dict[str, np.ndarray]:
    """The weights of each tensor in the importance matrix at ``path``: the sums of the squared activations over how many
    there were (README.md shows the same)."""
    if not path:
        return {}
    entries = {t.name: np.asarray(t.data) for t in gguf.GGUFReader(path).tensors}
    suffix = ".in_sum2"
    return {
        name.removesuffix(suffix): np.squeeze(sums / entries[name.removesuffix(suffix) + ".counts"])
        for name, sums in entries.items() if name.endswith(suffix)
    }


def test_every_tensor_as_llama_quantize_wrote_it():
    gguf = pytest.importorskip("gguf")
    source = {t.name: t for t in gguf.GGUFReader(env_path("TENSMATH_TEST_MODEL")).tensors}
    output = gguf.GGUFReader(env_path("TENSMATH_TEST_QUANTIZED")).tensors
    importance = matrix(gguf, os.environ.get("TENSMATH_TEST_IMATRIX"))
    counts: dict[str, int] = {}
    values = 0
    for tensor in output:
        assert tensor.name in source, f"{tensor.name} is not in the input"
        src = source[tensor.name]
        floats = gguf.quants.dequantize(np.asarray(src.data), src.tensor_type)
        name = tensor.tensor_type.name
        got = tensmath.quantize(floats, name, importance.get(tensor.name))
        got = got.reshape(-1, got.shape[-1])
        want = np.asarray(tensor.data).view(np.uint8).reshape(got.shape)
        if not np.array_equal(got, want):
            row, at = np.argwhere(got != want)[0]
            pytest.fail(f"{tensor.name} ({name}): first difference in row {row}, byte {at}")
        counts[name] = counts.get(name, 0) + 1
        values += floats.size
    print(f"{len(output)} tensors, {values} values, the same bytes; tensors by format: {dict(sorted(counts.items()))}")
