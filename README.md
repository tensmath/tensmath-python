# tensmath-python

[tensmath](https://github.com/tensmath/tensmath) for Python: the block formats of GGUF model files quantised and
decoded on NumPy arrays, to exactly the bytes and values ggml gives.

```bash
pip install tensmath
```

```python
import numpy as np
import tensmath

weights = np.random.default_rng(0).standard_normal((4096, 4096), dtype=np.float32)
blocks = tensmath.quantize(weights, "Q4_K")      # uint8, shape (4096, 2304): llama-quantize's bytes
values = tensmath.dequantize(blocks, "Q4_K")     # float32, shape (4096, 4096): ggml's values
```

## What it is for

gguf-py, llama.cpp's own Python package, reads and writes GGUF files, and its `gguf.quants` quantises and decodes
in NumPy. It writes only some of the formats (Q4_0 to Q8_0, the ternary and 1- and 2-bit ones, MXFP4, BF16), not
the K and IQ formats that most GGUF files use, and it decodes slowly. tensmath writes those formats, as
llama-quantize writes them without an importance matrix, and decodes every format, at several times gguf-py's speed
(see "Speed").

So a Python program can make a Q4_K, Q6_K or IQ4_XS file without building llama.cpp, and a program that reads GGUF
weights (a diffusion model's, for example) can decode them faster. tensmath does not read or write files: gguf-py's
`GGUFReader` and `GGUFWriter` stay the way to do that, and the two fit together.

```python
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType

# Decode a tensor of a file.
tensor = GGUFReader("model-q4_k_m.gguf").tensors[0]
values = tensmath.dequantize(tensor.data, tensor.tensor_type)

# Write a tensor to a file.
writer = GGUFWriter("model-q4_k.gguf", "llama")
writer.add_tensor("blk.0.attn_q.weight", tensmath.quantize(weights, "Q4_K"), raw_dtype=GGMLQuantizationType.Q4_K)
```

## The API

| | |
|---|---|
| `quantize(array, format)` | `array`'s values in `format`, row by row: a new uint8 array, shaped `(..., row_bytes)` |
| `dequantize(data, format, shape=None, out=None)` | the values `data` holds in `format`: a new float32 array, shaped `(..., row_values)`, or `shape`; or written into `out`, a float32 array of as many values, which is returned |
| `block_size(format)` | `(values, bytes)` of one block of `format`: `(256, 144)` for Q4_K |
| `QUANTIZE_FORMATS`, `DEQUANTIZE_FORMATS` | the formats each writes or decodes, by name |

- **Formats** are named as GGUF names them (`"Q4_K"`, `"IQ4_XS"`, `"F16"`; any case) or by their GGUF type code. A
  member of gguf-py's `GGMLQuantizationType` is a type code, so it can be passed as it is.
- **Shapes** are gguf-py's: the last axis is a row, which must be a whole number of blocks (256 values for the K and
  most IQ formats, 32 for the others).
- **Inputs** are anything NumPy can make an array of; `dequantize` also takes `bytes` and any other buffer. An input
  that is C-contiguous (and, for `quantize`, aligned float32) is read where it lies, without a copy; any other is
  converted first. The results are new arrays that own their memory.
- **Threads**: both functions release the GIL. `quantize`, and `dequantize` into an `out` array, compute on
  tensmath's thread pool, one thread per physical core; `dequantize` into a new array decodes on the calling thread,
  since making the new array is most of its cost and threads do not speed that up. Do not let another thread use an
  input or `out` array during a call.
- **Decoding many tensors**: `dequantize(data, format, out=buffer)` into one array used again is two to three times
  as fast as a new array each time (see "Speed").
- **Errors**: `ValueError` for an unknown format or a row that is not whole blocks; `NotImplementedError` for a
  format that is decoded but not written.

## Formats

| | written by `quantize` | decoded by `dequantize` |
|---|---|---|
| floats | F32, F16, BF16, F64, F8_E4M3 | the same |
| legacy | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 | the same, and Q8_1 |
| K | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K | the same, and Q8_K |
| IQ | IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS | the same, and IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M |
| others | TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0, Q2_0 | the same, and the PrismML fork's PQ2_0, PTQ1_0, PQ1_0, PQ2_0M |

IQ2_XXS, IQ2_XS, IQ1_S and IQ1_M are not written: ggml writes them only with an importance matrix, which tensmath
does not have yet. NVFP4's decoded values are those before the tensor's own scale (the separate tensor
`<name>.scale`), which the caller multiplies by. The floats are rounded to the nearest value, ties to even.

## How it is tested

The tests (`tests/`) compare with the references wherever they are present:

- **Encoding** gives the bytes of ggml's `ggml_quantize_chunk` with no importance matrix, which is what
  llama-quantize calls, for every format both write, on the tensors of a real model; and whole files made by
  llama-quantize from the same model, tensor by tensor (`tests/test_ggml.py`, `tests/test_llama_quantize.py`).
- **Decoding** gives gguf-py's values, bit for bit, for every format gguf-py decodes: random blocks, blocks as a
  quantiser writes them, and every tensor of real files (`tests/test_gguf_py.py`).
- **Encoding** also gives gguf-py's bytes for the formats gguf-py writes.

```bash
make check      # formatting, lints, then the tests, in a virtual environment .venv it makes
```

The tests that need ggml's library or model files are skipped unless environment variables say where those are;
`tests/conftest.py` lists them.

## Speed

Millions of values a second, a 4096 x 4096 matrix of float32 weights, one call, on an Intel i7-10700K (8 cores),
with gguf-py 0.19.0 and NumPy 2.5 (`make speed`, which runs `tools/speed.py`). "out=" decodes into an array used
again; without it, each call makes a new array (on the calling thread, whatever the thread count).

| | gguf-py | tensmath, 1 thread | tensmath, 8 threads |
|---|---|---|---|
| decode Q4_K | 208 | 1,478 | 1,758 |
| decode Q6_K | 212 | 1,977 | 1,603 |
| decode Q8_0 | 350 | 1,846 | 1,657 |
| decode Q4_0 | 259 | 1,572 | 1,261 |
| decode IQ4_XS | 79 | 1,847 | 1,292 |
| decode Q4_K, out= | - | 2,737 | 3,354 |
| decode Q6_K, out= | - | 2,618 | 3,350 |
| decode Q8_0, out= | - | 2,533 | 3,224 |
| decode Q4_0, out= | - | 2,776 | 3,530 |
| decode IQ4_XS, out= | - | 3,156 | 3,464 |
| encode Q8_0 | 180 | 174 | 1,427 |
| encode Q4_0 | 230 | 393 | 2,474 |
| encode Q4_K | not written | 12 | 92 |
| encode Q6_K | not written | 18 | 178 |
| encode IQ4_XS | not written | 10 | 96 |

Decoding into a new array is mostly the cost of the system mapping in its memory: those figures move by 10% and more
from run to run (between 1,100 and 2,000 here), and threads do not raise them. Decoding into an array used again does
not pay that cost.

## Building

From a clone, with Rust (the version `rust-toolchain.toml` names) and Python 3.10 or later:

```bash
pip install maturin
maturin build --release        # a wheel in target/wheels/, for every CPython from 3.10 (abi3)
```

## Licence

Copyright (c) 2026 goldnode and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

The wheels hold compiled code of other Rust crates (tensmath, PyO3, the NumPy bindings and what those use), each
under the MIT licence, the Apache License 2.0 or the BSD 2-Clause licence; tensmath's lookup tables for the
quantised formats are copied from ggml (MIT). Their licences and notices are in
[THIRD-PARTY-LICENSES.txt](THIRD-PARTY-LICENSES.txt), which the wheels and the source archive carry.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
