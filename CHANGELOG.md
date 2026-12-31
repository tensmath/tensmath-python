# Changes

## 0.2.0

- **Importance matrices**: `quantize(array, format, importance=weights)` writes the bytes llama-quantize writes with `--imatrix`, for 18 formats
  (`IMPORTANCE_FORMATS`): the K and IQ formats, Q4_0, Q4_1, Q5_0 and Q5_1. `weights` is one number for each column, or a row of them for each expert of a
  mixture's tensor.
- **IQ2_XXS, IQ2_XS and IQ1_S** can be written, with those weights (ggml writes them no other way), and IQ1_M with them or without. Every format with a
  ggml quantiser can now be written.
- Built on tensmath 0.2.0. What 0.1.1 wrote and decoded is the same.

## 0.1.1

- The wheels and the source archive carry THIRD-PARTY-LICENSES.txt: the licences and notices of the Rust crates
  compiled into them, among them tensmath's notice for the lookup tables it copies from ggml (MIT). 0.1.0's files
  held this package's own two licences only. No change to the code.

## 0.1.0

The first release.

- `quantize(array, format)`: float32 values written in 26 formats, the bytes ggml's quantisers write without an
  importance matrix (llama-quantize's): the K, IQ, legacy and ternary block formats, F16, BF16, F64 and FP8.
- `dequantize(data, format, shape=None, out=None)`: 36 formats decoded to float32, ggml's values bit for bit, into a
  new array or into one the caller has (`out=`, two to three times as fast for many tensors).
- Formats by GGUF name or type code (gguf-py's `GGMLQuantizationType` included), and gguf-py's shapes, so that the
  results go straight into `GGUFWriter`.
- abi3 wheels for CPython 3.10 and later on Linux, macOS and Windows; the GIL released while computing.

Not yet: the formats that need an importance matrix (IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M) are decoded but not written.
