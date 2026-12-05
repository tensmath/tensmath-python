# Changes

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
