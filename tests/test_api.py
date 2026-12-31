"""The package's API: names, shapes, inputs and errors. Needs nothing but NumPy."""

from __future__ import annotations

import threading

import numpy as np
import pytest

import tensmath
from tensmath import _native

from conftest import same_bits, weights_like

RNG = np.random.default_rng(20261204)
W = weights_like(RNG, 8, 1024)


def test_format_lists():
    # The formats ggml writes without an importance matrix, and the plain floats.
    assert set(tensmath.QUANTIZE_FORMATS) == {
        "F32", "F16", "BF16", "F64", "F8_E4M3",
        "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
        "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS", "TQ1_0", "TQ2_0", "MXFP4", "NVFP4", "Q1_0", "Q2_0", "IQ1_M",
    }  # fmt: skip
    assert set(tensmath.QUANTIZE_FORMATS) <= set(tensmath.DEQUANTIZE_FORMATS)
    # Those with a quantiser that reads an importance matrix's weights; three have no other.
    assert set(tensmath.IMPORTANCE_FORMATS) == {
        "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
        "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS",
    }  # fmt: skip
    for name in ("IQ2_XXS", "IQ2_XS", "IQ1_S", "Q8_K", "Q8_1"):
        assert name in tensmath.DEQUANTIZE_FORMATS and name not in tensmath.QUANTIZE_FORMATS


def test_block_sizes():
    assert tensmath.block_size("Q4_K") == (256, 144)
    assert tensmath.block_size("q8_0") == (32, 34)
    assert tensmath.block_size(12) == (256, 144)
    assert tensmath.block_size("F16") == (1, 2)
    assert tensmath.block_size("IQ1_M") == (256, 56)


def test_format_by_code_and_name_agree():
    for name in tensmath.QUANTIZE_FORMATS:
        values, _ = tensmath.block_size(name)
        if W.shape[-1] % values:
            continue
        code = next(f[1] for f in _native.formats() if f[0] == name)
        assert np.array_equal(tensmath.quantize(W, name), tensmath.quantize(W, code)), name
        assert np.array_equal(tensmath.quantize(W, name.lower()), tensmath.quantize(W, np.int32(code))), name


def test_unknown_and_read_only_formats():
    for bad in ("Q4_K_M", "q9", 1000, -1, True, None, 1.5):
        with pytest.raises(ValueError):
            tensmath.quantize(W, bad)
    with pytest.raises(NotImplementedError, match="importance"):
        tensmath.quantize(np.zeros(256, np.float32), "IQ2_XXS")
    for given in (None, np.ones(256)):
        with pytest.raises(NotImplementedError, match="does not write"):
            tensmath.quantize(np.zeros(256, np.float32), "Q8_K", given)


@pytest.mark.parametrize("name", tensmath.IMPORTANCE_FORMATS)
def test_importance_puts_the_error_where_it_matters_least(name):
    """Not a test of the bits (test_ggml.py's): the error of the columns that matter goes down, and a row alone, many
    rows and an expert's rows are quantised alike."""
    x = weights_like(RNG, 6, 1024)
    w = np.where(np.arange(1024) % 4 == 0, 100.0, 0.01).astype(np.float32)
    got = tensmath.quantize(x, name, importance=w)
    assert np.array_equal(np.stack([tensmath.quantize(r, name, w) for r in x]), got)
    if name in tensmath.QUANTIZE_FORMATS:
        def error(q):
            return float((w * (tensmath.dequantize(q, name) - x) ** 2).sum())
        assert error(got) < error(tensmath.quantize(x, name))
    # Three axes: the same weights for each expert, or its own.
    three = x.reshape(2, 3, 1024)
    other = w[::-1].copy()
    assert np.array_equal(tensmath.quantize(three, name, w), got.reshape(2, 3, -1))
    each = tensmath.quantize(three, name, np.stack([w, other]))
    assert np.array_equal(each[0], tensmath.quantize(three[0], name, w))
    assert np.array_equal(each[1], tensmath.quantize(three[1], name, other))
    # As a file with four sizes for every tensor gives it.
    assert np.array_equal(tensmath.quantize(three[None], name, np.stack([w, other])), each[None])
    values, nbytes = tensmath.block_size(name)
    empty = tensmath.quantize(np.zeros((0, 256), np.float32), name, np.ones(256))
    assert empty.shape == (0, 256 // values * nbytes) and empty.dtype == np.uint8


def test_importance_of_other_types_and_formats():
    w = np.linspace(0, 1, 1024)
    want = tensmath.quantize(W, "Q4_K", w.astype(np.float32))
    assert np.array_equal(tensmath.quantize(W, "Q4_K", w.tolist()), want)
    assert np.array_equal(tensmath.quantize(W, "Q4_K", np.repeat(w, 2)[::2]), want)
    # A format that reads no weights is written as without them, and the weights are still checked.
    for name in ("Q8_0", "F16", "TQ2_0", "MXFP4"):
        assert np.array_equal(tensmath.quantize(W, name, w), tensmath.quantize(W, name)), name
    for name in ("Q4_K", "Q8_0"):
        for bad in (w[:-1], np.ones((8, 1024)), np.float32(1.0), -w, np.full(1024, np.nan), np.full(1024, np.inf)):
            with pytest.raises(ValueError, match="importance"):
                tensmath.quantize(W, name, bad)
    with pytest.raises(ValueError, match=r"\(2, 1024\)"):
        tensmath.quantize(W.reshape(2, 4, 1024), "Q4_K", np.ones((4, 1024)))
    with pytest.raises(ValueError, match="importance"):
        tensmath.quantize(W.reshape(2, 1, 4, 1024), "Q4_K", np.ones((1, 1024)))
    # The compiled module checks what it is given itself.
    with pytest.raises(ValueError):
        _native.quantize(W, 12, np.ones(1000, np.float32))
    with pytest.raises(NotImplementedError):
        _native.quantize(W, 8, np.ones(1024, np.float32))  # Q8_0


@pytest.mark.parametrize("name", ["Q4_0", "Q8_0", "Q4_K", "Q6_K", "IQ4_XS", "F16", "BF16", "F32"])
def test_shapes(name):
    values, nbytes = tensmath.block_size(name)
    x = RNG.standard_normal((2, 3, 512), dtype=np.float32)
    q = tensmath.quantize(x, name)
    assert q.dtype == np.uint8 and q.shape == (2, 3, 512 // values * nbytes)
    y = tensmath.dequantize(q, name)
    assert y.dtype == np.float32 and y.shape == x.shape
    assert tensmath.dequantize(q, name, shape=(6, 512)).shape == (6, 512)
    # One dimension in, one out.
    assert tensmath.dequantize(q.ravel(), name).shape == (x.size,)
    # Bytes and other buffers are read as bytes.
    assert same_bits(tensmath.dequantize(q.tobytes(), name), y)
    assert same_bits(tensmath.dequantize(memoryview(bytearray(q.tobytes())), name), y)


def test_rows_must_be_whole_blocks():
    with pytest.raises(ValueError):
        tensmath.quantize(np.zeros((4, 300), np.float32), "Q4_K")
    with pytest.raises(ValueError):
        tensmath.dequantize(np.zeros((4, 145), np.uint8), "Q4_K")
    with pytest.raises(ValueError):
        tensmath.quantize(np.float32(1.0), "F16")


def test_inputs_that_need_a_copy_give_the_same_bytes():
    want = tensmath.quantize(W, "Q4_K")
    # Not contiguous: every other row of a larger array; the transpose of the transpose.
    wide = np.zeros((16, 1024), np.float32)
    wide[::2] = W
    assert np.array_equal(tensmath.quantize(wide[::2], "Q4_K"), want)
    assert np.array_equal(tensmath.quantize(np.asfortranarray(W), "Q4_K"), want)
    # Not aligned: float32 values at an odd byte offset.
    raw = np.zeros(W.nbytes + 1, np.uint8)
    raw[1:] = W.view(np.uint8).ravel()
    odd = np.frombuffer(raw.data, dtype=np.float32, offset=1).reshape(W.shape)
    assert not odd.flags.aligned
    assert np.array_equal(tensmath.quantize(odd, "Q4_K"), want)
    # Another type: float64 values that are float32's.
    assert np.array_equal(tensmath.quantize(W.astype(np.float64), "Q4_K"), want)
    # Bytes as another type, read as their bytes (gguf-py's dequantize does the same).
    assert same_bits(tensmath.dequantize(want.view(np.uint16), "Q4_K"), tensmath.dequantize(want, "Q4_K"))


def test_floats_round_trip():
    x = RNG.standard_normal(4096, dtype=np.float32)
    assert np.array_equal(tensmath.quantize(x, "F32").view(np.float32), x)
    assert np.array_equal(tensmath.quantize(x, "F64").view(np.float64), x.astype(np.float64))
    assert same_bits(tensmath.dequantize(x.astype(np.float64), "F64"), x)
    assert np.array_equal(tensmath.quantize(x, "F16").view(np.float16), x.astype(np.float16))
    assert same_bits(tensmath.dequantize(x.astype(np.float16), "F16"), x.astype(np.float16).astype(np.float32))
    assert same_bits(tensmath.dequantize(tensmath.quantize(x, "F32"), "F32"), x)
    # BF16: the nearest value, ties to even, is the top half of the float32 after rounding.
    bits = x.view(np.uint32).astype(np.uint64)
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    assert np.array_equal(tensmath.quantize(x, "BF16").view(np.uint16), rounded)


@pytest.mark.parametrize("name", [n for n in tensmath.QUANTIZE_FORMATS if tensmath.block_size(n)[0] > 1])
def test_quantised_values_are_close(name):
    """Not a test of the bits (those are compared with ggml elsewhere): the decoded values are near the input, as
    near as a format of that many bits can be."""
    x = weights_like(RNG, 4, 4096)
    y = tensmath.dequantize(tensmath.quantize(x, name), name)
    bits = tensmath.block_size(name)[1] * 8 / tensmath.block_size(name)[0]
    error = np.sqrt(np.mean((y - x) ** 2)) / np.sqrt(np.mean(x**2))
    limit = {1: 0.9, 2: 0.7, 3: 0.45, 4: 0.25, 5: 0.15, 6: 0.08}.get(int(bits), 0.02)
    assert error < limit, (name, bits, error)


def test_long_inputs_split_over_threads_give_the_same_values():
    """Long inputs give the values and bytes of the same rows one at a time (a long quantisation runs on the thread
    pool in chunks; a long decode into ``out`` does too, in ``test_decoding_into_an_array_gives_the_same_values``)."""
    x = weights_like(RNG, 64, 4096)  # 262144 values: several chunks.
    for name in ("Q4_K", "Q8_0", "IQ4_NL", "F16", "Q1_0", "NVFP4"):
        q = tensmath.quantize(x, name)
        whole = tensmath.dequantize(q, name)
        rows = np.stack([tensmath.dequantize(r, name) for r in q])
        assert same_bits(whole, rows), name
        # And the same bytes, row by row.
        assert np.array_equal(np.stack([tensmath.quantize(r, name) for r in x]), q), name


def test_calls_from_several_threads():
    x = weights_like(RNG, 32, 4096)
    want = tensmath.quantize(x, "Q4_K")
    want_values = tensmath.dequantize(want, "Q4_K")
    results = []

    def work():
        for _ in range(3):
            results.append(np.array_equal(tensmath.quantize(x, "Q4_K"), want))
            results.append(same_bits(tensmath.dequantize(want, "Q4_K"), want_values))

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results and all(results)


def test_results_are_new_writable_arrays():
    q = tensmath.quantize(W, "Q8_0")
    y = tensmath.dequantize(q, "Q8_0")
    assert q.flags.writeable and y.flags.writeable
    y[0, 0] = 1.0
    q[0, 0] = 0
    # The input is not touched.
    assert np.array_equal(tensmath.quantize(W, "Q8_0")[0, 1:], q[0, 1:])


def test_decoding_into_an_array_gives_the_same_values():
    """``out=``: the values a new array would hold, in place, for one chunk and for many (the thread pool), in every
    format; the array is returned as it is, with its own shape."""
    x = weights_like(RNG, 64, 4096)  # 262144 values: several chunks.
    for name in tensmath.QUANTIZE_FORMATS:
        q = tensmath.quantize(x, name)
        want = tensmath.dequantize(q, name)
        out = np.full((4096, 64), np.float32(7.0))
        got = tensmath.dequantize(q, name, out=out)
        assert got is out, name
        assert same_bits(out.reshape(want.shape), want), name
        small = np.empty(want[0].shape, dtype=np.float32)
        tensmath.dequantize(q[0], name, out=small)
        assert same_bits(small, want[0]), name


def test_an_out_array_not_as_described_is_refused():
    q = tensmath.quantize(W, "Q4_K")
    with pytest.raises(ValueError, match="holds"):
        tensmath.dequantize(q, "Q4_K", out=np.empty(W.size - 1, dtype=np.float32))
    with pytest.raises(ValueError, match="float32"):
        tensmath.dequantize(q, "Q4_K", out=np.empty(W.size, dtype=np.float64))
    with pytest.raises(ValueError, match="C-contiguous"):
        tensmath.dequantize(q, "Q4_K", out=np.empty((W.size, 2), dtype=np.float32)[:, 0])
    read_only = np.empty(W.size, dtype=np.float32)
    read_only.flags.writeable = False
    with pytest.raises(ValueError, match="writeable"):
        tensmath.dequantize(q, "Q4_K", out=read_only)
    with pytest.raises(ValueError, match="not both"):
        tensmath.dequantize(q, "Q4_K", shape=W.shape, out=np.empty(W.shape, dtype=np.float32))
    # The bytes inside the output array itself.
    f32 = tensmath.quantize(W, "F32")
    shared = f32.view(np.float32).reshape(-1)
    with pytest.raises(ValueError, match="shares memory"):
        tensmath.dequantize(f32, "F32", out=shared)
    # The compiled module checks too: alignment, and an out borrowed by the input.
    misaligned = np.frombuffer(bytearray(4 * W.size + 1), dtype=np.float32, offset=1, count=W.size)
    q4_k, f32_code = 12, 0  # GGUF's type codes
    with pytest.raises(ValueError, match="aligned"):
        _native.dequantize_into(q.reshape(-1), q4_k, misaligned)
    with pytest.raises(ValueError):
        _native.dequantize_into(f32.reshape(-1), f32_code, shared)
