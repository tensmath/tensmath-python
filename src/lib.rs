//! # tensmath._native: the Rust half of the Python package
//!
//! The compiled module that the Python package `tensmath` (in `python/tensmath/`) imports. It hands NumPy arrays
//! to the Rust library tensmath, which quantises float32 values into GGUF's block formats and decodes them again,
//! and gives NumPy arrays back.
//!
//! ```text
//!   Python caller
//!     |  tensmath.quantize(array, "Q4_K") / tensmath.dequantize(data, "Q4_K")
//!     v
//!   python/tensmath/__init__.py     names and shapes: a format name or type code, rows and blocks
//!     |  _native.quantize(flat float32 array, code) / _native.dequantize(flat uint8 array, code)
//!     v
//!   this module                     borrows the array, lets go of the GIL, calls tensmath
//!     |
//!     v
//!   tensmath::dtype::from_f32 / to_f32, tensmath::quant::quantize_weighted_into (and tensmath's thread pool)
//! ```
//!
//! A *format* is one of the number formats a GGUF file can store a tensor in, named by its GGUF type code (the
//! number in the file) or by ggml's name for it ("Q4_K"). A *block* is the smallest unit a quantised format can be
//! cut into: a fixed number of values (32 or 256 for most formats) stored in a fixed number of bytes, scales
//! included. The plain floats (F32, F16, BF16) are formats of one value a block here.
//!
//! What is computed, and to which bits, is tensmath's: this module adds no arithmetic. Encoding gives the bytes
//! ggml's quantisers give, with an importance matrix's weights or without (llama-quantize's, run with `--imatrix` or
//! without); decoding gives ggml's values. The Python layer checks shapes and turns format names into codes; this module checks only
//! what it must for memory safety (dtype, contiguity, alignment) and lets tensmath check the rest.
//!
//! This module does not read or write files, and does not know tensors' names or shapes: a caller reads a GGUF
//! file with a reader of its choice (gguf-py's, for example) and passes the bytes of one tensor.

use numpy::{PyArray1, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn};
use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use tensmath::{DTypeId, DTypeKind, dtype, pool, quant};

/// Values decoded by one task of the thread pool (see [`decode_into`]): 64 KiB of float32. It is a whole number of
/// blocks of every format, whose blocks hold 1, 32, 64, 128 or 256 values.
const DECODE_CHUNK: usize = 16384;

/// The format a GGUF type code names, if it is one this module offers in either direction.
fn format_of(code: u32) -> PyResult<DTypeId> {
    match DTypeId::from_ggml_type(code) {
        Some(t) if can_dequantize(t.dtype) => Ok(t.dtype),
        _ => Err(PyValueError::new_err(format!("{code} is not the GGUF type code of a format tensmath knows"))),
    }
}

/// Whether `dequantize` takes `dtype`: the floats and every block format. tensmath also converts the integer
/// formats to float32, but those hold no weights a model decodes, so they are left out.
fn can_dequantize(dtype: DTypeId) -> bool {
    match dtype.info().kind {
        DTypeKind::Float => true,
        DTypeKind::Block => quant::is_supported(dtype),
        _ => false,
    }
}

/// Whether `quantize` writes `dtype`: the formats `tensmath::dtype::from_f32` writes. Those are the floats whose
/// rounding is defined there (F32, F64, F16, BF16 and F8_E4M3, each to the nearest value, ties to even) and the
/// block formats ggml's quantisers write without an importance matrix ([`quant::can_quantize`]).
fn can_quantize(dtype: DTypeId) -> bool {
    matches!(dtype, DTypeId::Float32 | DTypeId::Float64 | DTypeId::Float16 | DTypeId::Bfloat16 | DTypeId::Float8E4m3fn)
        || quant::can_quantize(dtype)
}

/// The values and bytes of one block of `dtype`: its block's, or one value's for a plain float.
fn geometry(dtype: DTypeId) -> (usize, usize) {
    let info = dtype.info();
    match info.block {
        Some(block) => (block.elements as usize, block.bytes as usize),
        None => (1, info.bits as usize / 8),
    }
}

/// Every format this module offers in either direction, as tuples of ggml's name, the GGUF type code, the values
/// and bytes of a block, whether `dequantize` takes it, whether `quantize` writes it without weights, and whether it
/// writes it with them. In the order of tensmath's list of GGUF types.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn formats() -> Vec<(&'static str, u32, usize, usize, bool, bool, bool)> {
    DTypeId::ALL
        .iter()
        .filter_map(|&id| id.ggml_type())
        .filter(|t| can_dequantize(t.dtype))
        .map(|t| {
            let (values, bytes) = geometry(t.dtype);
            (t.name, t.code, values, bytes, true, can_quantize(t.dtype), quant::can_quantize_weighted(t.dtype))
        })
        .collect()
}

/// Quantises the float32 values of `values`, in their order in memory, to the format with GGUF type code `code`,
/// and returns the bytes as a new one-dimensional uint8 array. `weights`, if given, is an importance matrix's: one
/// weight for each column, so that `values` is rows of as many values, each quantised with those weights.
///
/// The work runs with the GIL released, on tensmath's thread pool for a long input. The returned array owns the
/// buffer tensmath wrote: it is not copied.
///
/// # Errors
///
/// - `ValueError` for a code that names no format offered here, an array that is not C-contiguous or whose data
///   is not aligned for float32, a count of values that is not a whole number of blocks, or `weights` that are not
///   one a column of whole rows;
/// - `NotImplementedError` for a format that is not written as asked: IQ2_XXS, IQ2_XS and IQ1_S without weights, a
///   format whose quantiser takes none with them ([`quant::can_quantize_weighted`]), and those decoded here but
///   never written (Q8_1, Q8_K and the PrismML fork's formats, which no quantiser writes to a
///   file).
#[pyfunction]
#[pyo3(signature = (values, code, weights = None))]
fn quantize<'py>(
    values: PyReadonlyArrayDyn<'py, f32>,
    code: u32,
    weights: Option<PyReadonlyArrayDyn<'py, f32>>,
) -> PyResult<Bound<'py, PyArray1<u8>>> {
    let py = values.py();
    let dtype = format_of(code)?;
    let written = if weights.is_some() { quant::can_quantize_weighted(dtype) } else { can_quantize(dtype) };
    if !written {
        return Err(PyNotImplementedError::new_err(format!(
            "tensmath does not write {} {} importance weights",
            dtype.ggml_type().map_or("this format", |t| t.name),
            if weights.is_some() { "with" } else { "without" }
        )));
    }
    // A slice of f32 must be aligned to 4 bytes even to exist, and NumPy can make an array that is not (one made
    // by `frombuffer` from an odd offset). The raw pointer is looked at before any slice is made.
    if !values.data().cast_const().is_aligned() || weights.as_ref().is_some_and(|w| !w.data().cast_const().is_aligned())
    {
        return Err(PyValueError::new_err("the float32 values are not aligned to 4 bytes in memory; pass a copy"));
    }
    let values = values.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let weights = match &weights {
        Some(w) => Some(w.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?),
        None => None,
    };
    // DECISION: the caller's array is read where it lies, with the GIL released, as NumPy's own functions read
    // theirs. While it is read, another thread that writes the same array (Python code in another thread, or
    // native code that released the GIL) races with the read: the bytes written are then not defined. Holding
    // the GIL instead would not stop native code in other threads, and would stop every other Python thread for
    // the whole of a long quantisation; copying the array first would double the memory a call needs and, for the
    // fast formats (Q8_0, Q4_0), cost about as long as the quantisation itself. A caller who shares an array
    // between threads keeps writers away from it during the call, as with NumPy.
    let bytes = py.detach(|| {
        let mut out = Vec::with_capacity(dtype.bytes_for(values.len()).unwrap_or(0));
        match weights {
            Some(weights) => quant::quantize_weighted_into(dtype, values, weights.len(), weights, &mut out),
            None => dtype::from_f32(dtype, values, &mut out),
        }
        .map(|()| out)
    });
    let bytes = bytes.map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyArray1::from_vec(py, bytes))
}

/// Decodes the bytes of `data`, in their order in memory, as values of the format with GGUF type code `code`,
/// and returns them as a new one-dimensional float32 array.
///
/// The work runs with the GIL released, on this thread (see [`decode`]). NVFP4's values are those
/// before its per-tensor scale (the separate tensor `<name>.scale`), which the caller applies.
///
/// # Errors
///
/// `ValueError` for a code that names no format offered here, an array that is not C-contiguous, or a byte count
/// that is not a whole number of blocks.
#[pyfunction]
fn dequantize<'py>(data: PyReadonlyArrayDyn<'py, u8>, code: u32) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let py = data.py();
    let dtype = format_of(code)?;
    let bytes = data.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    // As in `quantize` (see the DECISION there): the bytes are read where they lie, with the GIL released.
    let values = py.detach(|| decode(dtype, bytes));
    let values = values.map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyArray1::from_vec(py, values))
}

/// `bytes` of `dtype` decoded to float32 in a new vector, on this thread: `tensmath::dtype::to_f32`, which writes
/// each value once into the vector's new memory.
///
/// DECISION: one thread for a new array, the thread pool only for an array the caller has ([`decode_into`]). A new
/// array costs mostly the system's mapping in of its memory, which threads do not speed up. i7-10700K, 4096 x 4096
/// values, millions a second (2026-12-04, many runs): a new array took 1,100 to 2,000 whichever way it was filled
/// (on one thread or eight, into zeroed memory from the system or zeros written first, or decoded per task into a
/// scratch vector and copied), moving by 10% and more from run to run with the state of the kernel's memory (huge
/// pages); an array used again 3,200 to 3,500 on eight threads, 2,400 to 3,100 on one. So the simplest code here.
fn decode(dtype: DTypeId, bytes: &[u8]) -> tensmath::Result<Vec<f32>> {
    let mut out = Vec::new();
    dtype::to_f32(dtype, bytes, &mut out)?;
    Ok(out)
}

/// `bytes` of `dtype` decoded to float32 into `out` (exactly the values `bytes` holds): `tensmath::dtype::to_f32_into`,
/// a chunk of [`DECODE_CHUNK`] values a task of tensmath's thread pool when there is more than one.
///
/// The values do not depend on the split: every format's blocks are decoded independently of each other.
fn decode_into(dtype: DTypeId, bytes: &[u8], out: &mut [f32]) -> tensmath::Result<()> {
    if out.len() <= DECODE_CHUNK {
        return dtype::to_f32_into(dtype, bytes, out);
    }
    let (block_values, block_bytes) = geometry(dtype);
    let chunk_bytes = DECODE_CHUNK / block_values * block_bytes;
    let failed = std::sync::Mutex::new(None);
    pool::global().for_each_chunk_mut(out, DECODE_CHUNK, |index, part| {
        let from = index * chunk_bytes;
        let part_bytes = &bytes[from..from + part.len() / block_values * block_bytes];
        // Not reached: the byte count is whole blocks, as the caller checked. Kept as an error, not a panic, in
        // case a format ever says otherwise.
        if let Err(e) = dtype::to_f32_into(dtype, part_bytes, part) {
            *failed.lock().unwrap_or_else(|p| p.into_inner()) = Some(e);
        }
    });
    match failed.into_inner().unwrap_or_else(|p| p.into_inner()) {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Decodes the bytes of `data` as `dequantize` does, into `out`: a C-contiguous, aligned, writeable float32
/// array of exactly the values the bytes hold, which nothing else has borrowed (`data` itself, say).
///
/// # Errors
///
/// `ValueError` as for `dequantize`, and for an `out` that is not as described.
#[pyfunction]
fn dequantize_into(data: PyReadonlyArrayDyn<'_, u8>, code: u32, out: &Bound<'_, PyArrayDyn<f32>>) -> PyResult<()> {
    let py = data.py();
    let dtype = format_of(code)?;
    let bytes = data.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let count = dtype.values_in(bytes.len()).ok_or_else(|| {
        PyValueError::new_err(format!("{} bytes are not a whole number of {} blocks", bytes.len(), dtype.name()))
    })?;
    // As for `quantize`'s input: a slice of f32 must be aligned to exist at all.
    if !out.data().cast_const().is_aligned() {
        return Err(PyValueError::new_err("out is not aligned to 4 bytes in memory"));
    }
    // rust-numpy's borrow checker refuses an `out` that `data` (or anything else borrowed now) shares memory with.
    let mut writable = out.try_readwrite().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let values = writable.as_slice_mut().map_err(|e| PyValueError::new_err(e.to_string()))?;
    if values.len() != count {
        return Err(PyValueError::new_err(format!("out holds {} values, and the bytes {count}", values.len())));
    }
    // As in `quantize` (see the DECISION there): read and written where they lie, with the GIL released.
    py.detach(|| decode_into(dtype, bytes, values)).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Sets the number of threads tensmath computes on, if it has not started its thread pool yet (it starts it at
/// the first long quantisation or decode). Returns whether the count was taken. Not part of the package's API:
/// the speed measurements use it to time one thread.
#[pyfunction]
fn _set_threads(threads: usize) -> bool {
    pool::set_threads(threads)
}

/// The number of threads tensmath computes on (or will, once its pool starts). Not part of the package's API.
#[pyfunction]
fn _threads() -> usize {
    pool::thread_counts().0
}

/// The module `tensmath._native`.
#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(formats, module)?)?;
    module.add_function(wrap_pyfunction!(quantize, module)?)?;
    module.add_function(wrap_pyfunction!(dequantize, module)?)?;
    module.add_function(wrap_pyfunction!(dequantize_into, module)?)?;
    module.add_function(wrap_pyfunction!(_set_threads, module)?)?;
    module.add_function(wrap_pyfunction!(_threads, module)?)?;
    Ok(())
}
