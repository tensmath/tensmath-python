# tensmath

Read and write the number formats that GGUF model files use, from Python, on NumPy arrays.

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

You get exactly the bytes and values that ggml gives. The work is done by [tensmath](https://github.com/tensmath/tensmath), part of a spare time
project I started to learn how language models work.

## What it's for

- **Making a Q4_K, Q6_K or IQ4_XS file from Python,** without building llama.cpp, with an importance matrix if you have one.
- **Reading GGUF weights quickly,** in a program for a diffusion model, for example.

llama.cpp has its own Python package, gguf-py, which reads and writes the files. It can't write the K formats or most of the IQ ones, which is what most
GGUF files use, and it's slow at reading them. tensmath fills that gap. It doesn't open files itself, so use the two together:

```python
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType

# Decode a tensor of a file.
tensor = GGUFReader("model-q4_k_m.gguf").tensors[0]
values = tensmath.dequantize(tensor.data, tensor.tensor_type)

# Write a tensor to a file.
writer = GGUFWriter("model-q4_k.gguf", "llama")
writer.add_tensor("blk.0.attn_q.weight", tensmath.quantize(weights, "Q4_K"), raw_dtype=GGMLQuantizationType.Q4_K)
```

### With an importance matrix

An importance matrix says which parts of a model matter most, so that they lose the least. Most of the good GGUF files are made with one, and it makes the
biggest difference to the small formats. llama.cpp's `llama-imatrix` makes them, by running the model on some text. Give `quantize` the tensor's part of it:

```python
entries = {t.name: t.data for t in GGUFReader("imatrix.gguf").tensors}
name = "blk.0.attn_q.weight"
importance = (entries[name + ".in_sum2"] / entries[name + ".counts"]).squeeze()

blocks = tensmath.quantize(weights, "Q4_K", importance=importance)      # what llama-quantize --imatrix writes
```

That's one number for each column. A tensor holding all the experts of an MoE model has a row of them for each expert, and that works the same way. If the
text never reached an expert, its count is 0 and the division gives you NaN, which `quantize` refuses. llama-quantize uses 1 for those.

## How to use it

| | |
|---|---|
| `quantize(array, format, importance=None)` | `array`'s values in `format`, row by row: a new uint8 array, shaped `(..., row_bytes)`. `importance` is one weight for each column |
| `dequantize(data, format, shape=None, out=None)` | the values `data` holds in `format`: a new float32 array, shaped `(..., row_values)`, or `shape`; or written into `out`, a float32 array of as many values, which is returned |
| `block_size(format)` | `(values, bytes)` of one block of `format`: `(256, 144)` for Q4_K |
| `QUANTIZE_FORMATS`, `DEQUANTIZE_FORMATS` | the formats each writes or decodes, by name |
| `IMPORTANCE_FORMATS` | the formats that `importance` makes a difference to; the rest ignore it, as ggml does |

- **Formats** go by their GGUF names in any case (`"Q4_K"`, `"IQ4_XS"`, `"F16"`), or their GGUF type numbers. gguf-py's `GGMLQuantizationType` works
  too.
- **Shapes** are the same as gguf-py's. The last axis is a row, and it has to be a whole number of blocks: 256 values for the K and most IQ formats, 32
  for the others.
- **What you can pass in:** anything NumPy can turn into an array. `dequantize` also takes `bytes` or any other buffer. C-contiguous arrays (aligned
  float32 for `quantize`) are read where they are, and anything else is converted first. What you get back is a new array.
- **Reading lots of tensors?** Use `dequantize(data, format, out=buffer)` with the same array each time. It's two to three times as fast as getting a new
  one.
- **Threads:** other Python threads can run while it works, but don't let them touch the arrays it's using. It uses all your real cores, except when
  `dequantize` makes a new array. Most of the time goes on making the array then, and more threads don't help.
- **Errors:** `ValueError` for a format it doesn't know, a row that isn't whole blocks, or an `importance` of the wrong shape, and `NotImplementedError` for a
  format it can read but not write.

## Formats

| | written by `quantize` | decoded by `dequantize` |
|---|---|---|
| floats | F32, F16, BF16, F64, F8_E4M3 | the same |
| legacy | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 | the same, and Q8_1 |
| K | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K | the same, and Q8_K |
| IQ | IQ1_M, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, and with an importance matrix IQ1_S, IQ2_XXS, IQ2_XS | the same |
| others | TQ1_0, TQ2_0, MXFP4, NVFP4, Q1_0, Q2_0 | the same, and the PrismML fork's PQ2_0, PTQ1_0, PQ1_0, PQ2_0M |

The K and IQ formats, Q4_0, Q4_1, Q5_0 and Q5_1 all use an importance matrix if you give one.

NVFP4 tensors have a scale of their own, in a separate tensor called `<name>.scale`. You need to multiply by that yourself. Floats are rounded to the
nearest value, ties to even.

## Speed

Millions of values a second, for one call on a 4096 x 4096 matrix, on an Intel i7-10700K (8 cores) with gguf-py 0.19.0 and NumPy 2.5. "out=" means reading
into the same array each time.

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

Without `out=`, most of the time goes on the system finding memory for the new array. Those figures move about by 10% or more from run to run (between 1,100
and 2,000 here), and threads don't help. `make speed` runs this on your computer.

## How it's tested

- **Writing** gives the same bytes as ggml's own function, on the tensors of a real model, and the same as whole files made by llama-quantize, with an
  importance matrix and without. It also matches gguf-py for the formats that writes.
- **Reading** gives the same values as gguf-py, bit for bit, for every format gguf-py can read. That's checked on random blocks, properly written ones,
  and every tensor of real files.

```bash
make check      # formatting, lints, then the tests, in a virtual environment .venv it makes
```

Tests that need ggml or model files are skipped unless you say where those are. `tests/conftest.py` lists the settings.

## Building it yourself

You need Rust (the version in `rust-toolchain.toml`) and Python 3.10 or later:

```bash
pip install maturin
maturin build --release        # a wheel in target/wheels/, for every CPython from 3.10 (abi3)
```

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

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
