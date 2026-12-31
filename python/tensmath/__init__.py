"""GGUF's block formats quantised and decoded on NumPy arrays, to the bytes and values ggml gives.

    >>> import numpy as np, tensmath
    >>> weights = np.random.default_rng(0).standard_normal((4096, 4096), dtype=np.float32)
    >>> blocks = tensmath.quantize(weights, "Q4_K")     # uint8, shape (4096, 2304)
    >>> values = tensmath.dequantize(blocks, "Q4_K")    # float32, shape (4096, 4096)

A *format* is one of the number formats a GGUF file stores tensors in. It is named as GGUF and gguf-py name it
("Q4_K", "IQ4_XS", "F16"), or by its GGUF type code; a member of gguf-py's ``GGMLQuantizationType`` is such a
code, so the two packages can be used together:

    >>> from gguf import GGMLQuantizationType
    >>> blocks = tensmath.quantize(weights, GGMLQuantizationType.Q6_K)

Quantised formats store values in *blocks*: a fixed number of consecutive values of a row (32 or 256 for most
formats), with their scales, in a fixed number of bytes. A row's length must be a whole number of blocks.

Shapes follow gguf-py's ``gguf.quants``: the last axis is the row. ``quantize`` turns a float array of shape
``(..., n)`` into a uint8 array of shape ``(..., n / values * bytes)``, where ``block_size(format)`` is
``(values, bytes)``, and ``dequantize`` does the reverse. gguf-py's ``GGUFReader`` gives a tensor's data in that
byte shape, and ``GGUFWriter.add_tensor(name, blocks, raw_dtype=...)`` takes it.

What it computes:

- ``quantize`` writes the bytes ggml's quantisers write, which are llama-quantize's: without an importance matrix, or
  with one (``--imatrix``) when ``importance`` gives the tensor's weights. ``QUANTIZE_FORMATS`` lists the formats
  written without, and ``IMPORTANCE_FORMATS`` those the weights make a difference to. Three formats are only written
  with them: IQ2_XXS, IQ2_XS and IQ1_S.
- ``dequantize`` gives ggml's float32 values, bit for bit, for every format in ``DEQUANTIZE_FORMATS``.

Both release the GIL. ``quantize``, and ``dequantize`` into an ``out`` array, compute on a pool of threads, one per
physical core; ``dequantize`` into a new array decodes on the calling thread. Neither reads nor writes files.
"""

from __future__ import annotations

import operator
from typing import Any, SupportsIndex, Union

import numpy as np

from . import _native

__all__ = ["quantize", "dequantize", "block_size", "QUANTIZE_FORMATS", "IMPORTANCE_FORMATS", "DEQUANTIZE_FORMATS"]

Format = Union[str, SupportsIndex]
"""A format: its GGUF name ("Q4_K", any case) or its GGUF type code (an int, or a ``GGMLQuantizationType``)."""

# name -> (type code, values a block, bytes a block, can quantize, can quantize with weights), from the compiled
# module's list, in the order of the type codes (gguf-py's order).
_FORMATS: dict[str, tuple[int, int, int, bool, bool]] = {
    name: (code, values, nbytes, plain, weighted)
    for name, code, values, nbytes, _decoded, plain, weighted in sorted(_native.formats(), key=lambda f: f[1])
}
_NAMES_BY_CODE: dict[int, str] = {code: name for name, (code, *_rest) in _FORMATS.items()}

QUANTIZE_FORMATS: tuple[str, ...] = tuple(name for name, info in _FORMATS.items() if info[3])
"""The formats ``quantize`` writes without ``importance``, by GGUF name."""

IMPORTANCE_FORMATS: tuple[str, ...] = tuple(name for name, info in _FORMATS.items() if info[4])
"""The formats ``quantize`` writes with ``importance``'s weights, by GGUF name. The others take no notice of them, as in
ggml."""

DEQUANTIZE_FORMATS: tuple[str, ...] = tuple(_FORMATS)
"""The formats ``dequantize`` decodes, by GGUF name: every float and block format GGUF stores weights in."""


def _name(format: Format) -> str:
    """The GGUF name of ``format``, given by name or by type code. Raises ValueError for one not known here."""
    if isinstance(format, str):
        name = format.upper()
        if name in _FORMATS:
            return name
    elif not isinstance(format, bool):
        try:
            code = operator.index(format)
        except TypeError:
            code = None
        if code is not None and code in _NAMES_BY_CODE:
            return _NAMES_BY_CODE[code]
    raise ValueError(f"{format!r} is not a format tensmath knows; DEQUANTIZE_FORMATS lists them")


def block_size(format: Format) -> tuple[int, int]:
    """The values and the bytes of one block of ``format``: (256, 144) for Q4_K, (1, 2) for F16.

    The same pair as gguf-py's ``GGML_QUANT_SIZES[format]``.
    """
    _code, values, nbytes, _plain, _weighted = _FORMATS[_name(format)]
    return values, nbytes


def quantize(array: Any, format: Format, importance: Any = None) -> np.ndarray:
    """``array``'s values written in ``format``, row by row: a new uint8 array.

    ``array`` is anything NumPy can make a float array of (a NumPy array, a CPU torch tensor of float32, a
    list). Its last axis is the row, and must be a whole number of blocks of ``format``; the result has the same
    shape but for the last axis, which becomes that row's bytes. A C-contiguous, aligned float32 array is read
    where it lies, without a copy; any other is converted to one first.

    ``importance``, if given, is the tensor's entry in an importance matrix (llama-imatrix makes them): one weight for each
    column, so an array of the row's length, saying how much an error in that column matters. For an array of three axes
    (a mixture of experts' tensor: experts, rows, columns) it may also be a row of weights for each expert, of shape
    ``(experts, columns)``. The formats in ``IMPORTANCE_FORMATS`` then spend their bits where they matter most; the others
    are written as without it, as ggml writes them. The weights must be finite and not negative.

    The bytes are those ggml's quantisers write with those weights, or without an importance matrix. F32, F16, BF16, F64 and F8_E4M3 are
    the values rounded to the nearest value of the format, ties to even (F8_E4M3 saturates at 448).

    Raises ValueError for an unknown format, a row that is not whole blocks or an ``importance`` that is not as described,
    and NotImplementedError for a format that is only decoded, or only written with ``importance`` when there is none.

    Do not let another thread write ``array`` or ``importance`` during the call: they are read with the GIL released.
    """
    name = _name(format)
    code, values, nbytes, plain, weighted = _FORMATS[name]
    if not plain and not weighted:
        raise NotImplementedError(f"tensmath does not write {name}; QUANTIZE_FORMATS lists the formats it writes")
    if not plain and importance is None:
        raise NotImplementedError(f"{name} is only written with an importance matrix: give the tensor's weights (importance)")
    floats = np.asarray(array, dtype=np.float32)
    if floats.ndim == 0:
        raise ValueError("cannot quantize a scalar: the last axis is the row")
    row = floats.shape[-1]
    if row % values != 0:
        raise ValueError(f"a row of {row} values is not a whole number of {name} blocks of {values}")
    floats = _contiguous(floats)
    shape = (*floats.shape[:-1], row // values * nbytes)
    if importance is not None:
        weights = _weights(importance, floats.shape)
        if weighted and floats.size:
            if weights.ndim == 1:
                return _native.quantize(floats, code, weights).reshape(shape)
            experts = floats.reshape(floats.shape[-3:])
            return np.stack([_native.quantize(f, code, w) for f, w in zip(experts, weights)]).reshape(shape)
        if not plain:
            return np.empty(shape, np.uint8)
    return _native.quantize(floats, code).reshape(shape)


def _weights(importance: Any, shape: tuple[int, ...]) -> np.ndarray:
    """``importance`` as contiguous float32 weights for an array of ``shape``: one a column, or a row of them for each of
    the first of three axes (some files give a tensor four, the first being 1). Raises ValueError for anything else."""
    weights = _contiguous(np.asarray(importance, dtype=np.float32))
    experts = len(shape) >= 3 and all(n == 1 for n in shape[:-3])
    if weights.shape != shape[-1:] and not (experts and weights.shape == (shape[-3], shape[-1])):
        each = f", or of shape ({shape[-3]}, {shape[-1]})" if experts else ""
        raise ValueError(f"importance of shape {weights.shape}: one weight a column is wanted, {shape[-1]} of them{each}")
    if not (np.isfinite(weights).all() and (weights >= 0).all()):
        raise ValueError("importance has weights that are negative or not finite")
    return weights


def dequantize(
    data: Any, format: Format, shape: tuple[int, ...] | None = None, out: np.ndarray | None = None
) -> np.ndarray:
    """The values that ``data`` holds in ``format``: a new float32 array, or ``out`` with them written into it.

    ``data`` is the stored bytes, row after row: a NumPy array (of uint8, or of any type, whose bytes are read, as
    gguf-py's ``dequantize`` does), ``bytes``, ``bytearray``, a ``memoryview`` or any object with the buffer
    protocol. The last axis of a uint8 array is the row's bytes, and must be a whole number of blocks; the result has
    the same shape but for the last axis, which becomes that row's values. A C-contiguous array, or any buffer, is
    read where it lies, without a copy.

    ``shape``, if given, is the shape of the result (a tensor's shape, in NumPy's order), in place of that one.

    ``out``, if given, is a C-contiguous, writeable float32 array of exactly as many values, of any shape: the values
    are written into it, in order, and it is returned as it is (``shape`` is then not taken). Decoding tensor after
    tensor into one array saves making a new one each time, whose first writes cost about as long as decoding.

    The values are ggml's, bit for bit. NVFP4's are those before the tensor's own scale (the separate tensor
    ``<name>.scale``), which the caller multiplies them by.

    Raises ValueError for an unknown format, for bytes that are not whole blocks, and for an ``out`` that is not as
    described or shares memory with ``data``.

    Do not let another thread use ``data`` or ``out`` during the call: they are used with the GIL released.
    """
    name = _name(format)
    code, values, nbytes, _plain, _weighted = _FORMATS[name]
    raw = data if isinstance(data, np.ndarray) else np.frombuffer(data, dtype=np.uint8)
    if raw.ndim == 0:
        raw = raw.reshape(1)
    raw = np.ascontiguousarray(raw)
    if raw.dtype != np.uint8:
        raw = raw.view(np.uint8)
    row = raw.shape[-1]
    if row % nbytes != 0:
        raise ValueError(f"a row of {row} bytes is not a whole number of {name} blocks of {nbytes} bytes")
    if out is not None:
        if shape is not None:
            raise ValueError("give shape or out, not both: out keeps its own shape")
        if not isinstance(out, np.ndarray) or out.dtype != np.float32:
            raise ValueError("out must be a NumPy array of float32")
        if not (out.flags.c_contiguous and out.flags.writeable and out.flags.aligned):
            raise ValueError("out must be C-contiguous, writeable and aligned")
        count = raw.size // nbytes * values
        if out.size != count:
            raise ValueError(f"out holds {out.size} values, and the bytes {count}")
        if np.shares_memory(out, raw):
            raise ValueError("out shares memory with data")
        _native.dequantize_into(raw, code, out)
        return out
    floats = _native.dequantize(raw, code)
    if shape is not None:
        return floats.reshape(shape)
    return floats.reshape(*raw.shape[:-1], row // nbytes * values)


def _contiguous(floats: np.ndarray) -> np.ndarray:
    """``floats`` itself if it is C-contiguous and aligned in memory, else a copy that is."""
    if floats.flags.c_contiguous and floats.flags.aligned:
        return floats
    return np.array(floats, dtype=np.float32, order="C", copy=True)
