use crate::utils::calculate_hash_fast;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyTypeError;
#[cfg(not(PyPy))]
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyAny;
#[cfg(PyPy)]
use pyo3::types::PyMemoryView;

#[cfg(not(PyPy))]
#[inline]
fn has_buffer_protocol(item: &Bound<'_, PyAny>) -> bool {
  // Probe the C buffer protocol on interpreters without PyPy's bridge.
  // Try broad buffer flags first so non-contiguous exporters are still detected.
  unsafe {
    let object_ptr = item.as_ptr();
    if ffi::PyMemoryView_Check(object_ptr) != 0 {
      return true;
    }
    for flags in [ffi::PyBUF_STRIDES, ffi::PyBUF_ND, ffi::PyBUF_SIMPLE] {
      let mut view = ffi::Py_buffer::new();
      if ffi::PyObject_GetBuffer(object_ptr, &raw mut view, flags) == 0 {
        ffi::PyBuffer_Release(&raw mut view);
        return true;
      }
      ffi::PyErr_Clear();
    }
    false
  }
}

fn hash_buffer_like(item: &Bound<'_, PyAny>) -> PyResult<u64> {
  let buffer = PyBuffer::<u8>::get(item)
    .map_err(|_| PyTypeError::new_err(crate::py_input::BUFFER_TYPE_ERROR))?;

  if !buffer.is_c_contiguous() {
    return Err(PyTypeError::new_err(crate::py_input::BUFFER_TYPE_ERROR));
  }

  if buffer.len_bytes() == 0 {
    return Ok(calculate_hash_fast(&[]));
  }

  // SAFETY: the buffer is C-contiguous and used immediately for hashing.
  let bytes = unsafe {
    std::slice::from_raw_parts(
      buffer.buf_ptr().cast::<u8>(),
      buffer.len_bytes(),
    )
  };
  Ok(calculate_hash_fast(bytes))
}

#[cfg(PyPy)]
pub fn with_pypy_buffer_view<T>(
  item: &Bound<'_, PyAny>,
  consume: impl FnOnce(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Option<T>> {
  // PyPy's C buffer bridge does not always run a Python-defined
  // __release_buffer__ synchronously at PyBuffer_Release. Creating the
  // builtin Python memoryview and explicitly releasing it guarantees that
  // callbacks execute before callers revalidate their input lists.
  let Ok(view) = item.py().get_type::<PyMemoryView>().call1((item,)) else {
    return Ok(None);
  };
  let result = consume(&view);
  let release = view.call_method0("release");
  result.and_then(|value| release.map(|_| Some(value)))
}

#[inline]
pub fn try_hash_buffer_like(item: &Bound<'_, PyAny>) -> PyResult<Option<u64>> {
  #[cfg(PyPy)]
  return with_pypy_buffer_view(item, hash_buffer_like);

  #[cfg(not(PyPy))]
  if has_buffer_protocol(item) {
    hash_buffer_like(item).map(Some)
  } else {
    Ok(None)
  }
}
