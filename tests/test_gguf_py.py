"""Decoding compared with gguf-py, llama.cpp's Python package: the same float32 values, bit for bit, for every format
gguf-py decodes. And encoding compared with gguf-py for the formats gguf-py writes.

gguf-py's decoders are NumPy transcriptions of ggml's; ggml's own (in C) give the same values. Skipped without
gguf-py (``pip install gguf``).
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import tensmath

from conftest import same_bits, weights_like


def gguf_type(gguf, name):
    """gguf-py's type for a format name, or None if gguf-py does not know the format."""
    return gguf.GGMLQuantizationType.__members__.get(name)


def gguf_decodes(gguf, qtype) -> bool:
    return qtype in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16) or qtype in gguf.quants._type_traits


def random_blocks(name: str, blocks: int, seed: int) -> np.ndarray:
    """``blocks`` blocks of random bytes: every bit pattern a block can hold, scales of every size included. A few
    scales are infinities or NaNs, and decode to NaNs; ``same_bits`` does not ask which NaN."""
    nbytes = tensmath.block_size(name)[1]
    return np.random.default_rng(seed).integers(0, 256, size=(blocks, nbytes), dtype=np.uint8)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # gguf-py meeting the NaN and infinite scales
@pytest.mark.parametrize("name", tensmath.DEQUANTIZE_FORMATS)
def test_random_blocks_decode_as_gguf_py_does(gguf, name):
    qtype = gguf_type(gguf, name)
    if qtype is None or not gguf_decodes(gguf, qtype):
        pytest.skip(f"gguf-py does not decode {name}")
    data = random_blocks(name, 4096, seed=len(name) * 1000 + qtype)
    want = gguf.quants.dequantize(data, qtype)
    got = tensmath.dequantize(data, name)
    assert got.shape == want.shape
    assert same_bits(got, want)


@pytest.mark.parametrize("name", [n for n in tensmath.QUANTIZE_FORMATS if tensmath.block_size(n)[0] > 1])
def test_quantised_weights_decode_as_gguf_py_does(gguf, name):
    """Blocks as a quantiser writes them, from values shaped like a model's: the scales and codes real files hold."""
    qtype = gguf_type(gguf, name)
    if qtype is None or not gguf_decodes(gguf, qtype):
        pytest.skip(f"gguf-py does not decode {name}")
    data = tensmath.quantize(weights_like(np.random.default_rng(qtype), 64, 4096), name)
    assert same_bits(tensmath.dequantize(data, name), gguf.quants.dequantize(data, qtype))


def gguf_py_writes(gguf, qtype) -> bool:
    traits = gguf.quants._type_traits.get(qtype)
    if traits is None:
        return False
    try:
        traits.quantize_blocks(np.zeros((1, traits.block_size), np.float32))
    except NotImplementedError:
        return False
    return True


@pytest.mark.parametrize("name", tensmath.QUANTIZE_FORMATS)
def test_encoding_as_gguf_py_does(gguf, name):
    qtype = gguf_type(gguf, name)
    if qtype is None or not gguf_py_writes(gguf, qtype):
        pytest.skip(f"gguf-py does not write {name}")
    x = weights_like(np.random.default_rng(7 + qtype), 32, 4096)
    want = gguf.quants.quantize(x, qtype)
    assert np.array_equal(tensmath.quantize(x, name), want.view(np.uint8).reshape(want.shape[0], -1))


def sample_rows(rows: np.ndarray, count: int) -> np.ndarray:
    """Up to ``count`` rows of a two-dimensional array, spread over it, first and last included."""
    if rows.shape[0] <= count:
        return rows
    return rows[np.linspace(0, rows.shape[0] - 1, count).astype(np.int64)]


def test_files_decode_as_gguf_py_does(gguf):
    """Every tensor of the GGUF files in TENSMATH_TEST_GGUF, a sample of its rows (TENSMATH_TEST_ROWS, 64 if unset),
    decoded by both."""
    paths = [p for p in os.environ.get("TENSMATH_TEST_GGUF", "").split(os.pathsep) if p]
    if not paths:
        pytest.skip("TENSMATH_TEST_GGUF is not set")
    count = int(os.environ.get("TENSMATH_TEST_ROWS", "64"))
    seen: dict[str, int] = {}
    for path in paths:
        for tensor in gguf.GGUFReader(path).tensors:
            qtype = tensor.tensor_type
            if not gguf_decodes(gguf, qtype):
                continue
            data = np.asarray(tensor.data)
            rows = sample_rows(data.reshape(-1, data.shape[-1]), count)
            want = gguf.quants.dequantize(rows, qtype)
            got = tensmath.dequantize(rows, qtype.name)
            assert same_bits(got, want), f"{path}: {tensor.name} ({qtype.name})"
            seen[qtype.name] = seen.get(qtype.name, 0) + 1
    print("tensors compared, by format:", dict(sorted(seen.items())))


def test_written_and_read_by_gguf_py(gguf, tmp_path):
    """The bytes go into a GGUF file through gguf-py's writer as they are, and come out of its reader the same."""
    x = weights_like(np.random.default_rng(3), 16, 512)
    path = tmp_path / "t.gguf"
    writer = gguf.GGUFWriter(path, "llama")
    for name in ("Q4_K", "IQ4_XS", "F16"):
        writer.add_tensor(f"w.{name}", tensmath.quantize(x, name), raw_dtype=gguf.GGMLQuantizationType[name])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    for tensor in gguf.GGUFReader(path).tensors:
        name = tensor.tensor_type.name
        assert tensor.name == f"w.{name}" and [int(n) for n in tensor.shape] == [512, 16]
        assert np.array_equal(np.asarray(tensor.data).view(np.uint8).ravel(), tensmath.quantize(x, name).ravel())
        assert same_bits(tensmath.dequantize(tensor.data, tensor.tensor_type), tensmath.dequantize(tensmath.quantize(x, name), name))
