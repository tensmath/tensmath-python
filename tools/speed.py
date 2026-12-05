"""How fast this package quantises and decodes, beside gguf-py (llama.cpp's Python package, in NumPy).

    python tools/speed.py              the table: gguf-py, then this package on one thread and on its usual count
    python tools/speed.py --rows 1024  a smaller matrix (4096 rows of 4096 values unless told)

The figures are millions of values a second, the best of a few runs of one call on a matrix of weights shaped like
a model's. "-" is a format gguf-py does not write. The thread counts are measured in processes of their own,
since the package's thread pool takes its size when it starts.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

import numpy as np

DECODE = ["Q4_K", "Q6_K", "Q8_0", "Q4_0", "IQ4_XS"]
ENCODE = ["Q8_0", "Q4_0", "Q4_K", "Q6_K", "IQ4_XS"]


def weights(rows: int, cols: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    w = rng.standard_normal((rows, cols), dtype=np.float32) * np.float32(0.02)
    w[:, rng.integers(0, cols, size=4)] *= np.float32(40.0)
    return w


def rate(f, values: int, seconds: float = 1.0) -> float:
    """Millions of values a second: the best of the runs of ``f`` in about ``seconds``, after one to warm up."""
    f()
    best, started, runs = float("inf"), time.perf_counter(), 0
    while runs < 3 or (time.perf_counter() - started < seconds and runs < 20):
        t = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t)
        runs += 1
    return values / best / 1e6


def measure(which: str, threads: int | None, rows: int) -> dict[str, float]:
    """The rates of one side ("gguf" or "tensmath"), as {"decode Q4_K": ..., "encode Q8_0": ...}."""
    import tensmath

    if threads is not None and not tensmath._native._set_threads(threads):
        raise SystemExit("the thread pool had already started")
    w = weights(rows, 4096)
    results: dict[str, float] = {"threads": float(tensmath._native._threads())}
    blocks = {name: tensmath.quantize(w, name) for name in DECODE}
    if which == "gguf":
        import gguf

        for name in DECODE:
            qtype = gguf.GGMLQuantizationType[name]
            results[f"decode {name}"] = rate(lambda: gguf.quants.dequantize(blocks[name], qtype), w.size)
        for name in ENCODE:
            qtype = gguf.GGMLQuantizationType[name]
            try:
                gguf.quants.quantize(w[:1], qtype)
            except NotImplementedError:
                continue
            results[f"encode {name}"] = rate(lambda: gguf.quants.quantize(w, qtype), w.size)
    else:
        for name in DECODE:
            results[f"decode {name}"] = rate(lambda: tensmath.dequantize(blocks[name], name), w.size)
        # Into one array used again (``out=``), as a program decoding a model tensor by tensor can.
        out = np.empty(w.shape, dtype=np.float32)
        for name in DECODE:
            results[f"decode {name}, out="] = rate(lambda: tensmath.dequantize(blocks[name], name, out=out), w.size)
        for name in ENCODE:
            results[f"encode {name}"] = rate(lambda: tensmath.quantize(w, name), w.size)
    return results


def run(which: str, threads: int | None, rows: int) -> dict[str, float]:
    args = [sys.executable, __file__, "--side", which, "--rows", str(rows)]
    if threads is not None:
        args += ["--threads", str(threads)]
    return json.loads(subprocess.run(args, check=True, capture_output=True, text=True).stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--side", choices=["gguf", "tensmath"], help=argparse.SUPPRESS)
    parser.add_argument("--threads", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.side:
        print(json.dumps(measure(args.side, args.threads, args.rows)))
        return
    gguf_py = run("gguf", None, args.rows)
    one = run("tensmath", 1, args.rows)
    many = run("tensmath", None, args.rows)
    n = int(many.pop("threads"))
    one.pop("threads")
    gguf_py.pop("threads")
    print(f"millions of values a second, {args.rows} x 4096 float32 weights")
    print(f"| | gguf-py | tensmath, 1 thread | tensmath, {n} threads |")
    print("|---|---|---|---|")
    for key in many:
        cells = [f"{gguf_py[key]:,.0f}" if key in gguf_py else "-", f"{one[key]:,.0f}", f"{many[key]:,.0f}"]
        print(f"| {key} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
