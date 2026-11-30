use crate::py_input::{
  extend_byte_token_hashes_from_document,
  extend_prehashed_token_values_from_document,
  extend_token_hashes_from_document,
};
use crate::rminhash::{
  RMinHash, RMinHashDigestMatrix, ReduceResult, DEFAULT_RHO_PROBES,
  HASH_BATCH_SIZE, PY_STATE_PREFIX,
};
use crate::utils::{calculate_hash_fast, ratio_usize};
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyAny, PyBytes, PyList, PyString, PyType};
use rayon::prelude::*;

#[derive(Default)]
struct TextShingler {
  lower: String,
  normalized: Vec<u8>,
  words: Vec<(usize, usize)>,
}

impl TextShingler {
  fn hash(
    &mut self,
    text: &str,
    ngram_size: usize,
    lowercase: bool,
    hashes: &mut Vec<u64>,
  ) {
    let Self {
      lower,
      normalized,
      words,
    } = self;
    let text = if lowercase {
      lower.clear();
      if text.is_ascii() {
        lower.push_str(text);
        lower.make_ascii_lowercase();
      } else if text.contains('Σ') {
        lower.push_str(&text.to_lowercase());
      } else {
        // Work on entire ASCII runs at once; only decode UTF-8 characters
        // where their Unicode lowercase mapping could differ.
        let bytes = text.as_bytes();
        let mut last = 0;
        let mut next = 0;
        while next < bytes.len() {
          next += ascii_prefix_len(&bytes[next..]);
          if next == bytes.len() {
            break;
          }
          let c = text[next..].chars().next().expect("UTF-8 leading byte");
          let mut mapped = c.to_lowercase();
          let first = mapped.next().expect("nonempty lowercase mapping");
          if first != c || mapped.len() != 0 {
            let start = lower.len();
            lower.push_str(&text[last..next]);
            lower[start..].make_ascii_lowercase();
            lower.push(first);
            lower.extend(mapped);
            last = next + c.len_utf8();
          }
          next += c.len_utf8();
        }
        let start = lower.len();
        lower.push_str(&text[last..]);
        lower[start..].make_ascii_lowercase();
      }
      lower.as_str()
    } else {
      text
    };
    let bytes = text.as_bytes();
    // PyPy splits ASCII strings with a narrower whitespace table than its
    // Unicode path: U+001C..U+001F are only separators on the latter.
    let pypy_ascii_controls = cfg!(PyPy)
      && text.is_ascii()
      && bytes.iter().any(|b| matches!(b, 0x1c..=0x1f));
    words.clear();
    let mut abnormal_gaps = false;
    #[cfg(target_arch = "x86_64")]
    let use_fast = !pypy_ascii_controls
      && bytes.len() >= 32
      && std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_fast = false;
    if use_fast {
      #[cfg(target_arch = "x86_64")]
      {
        // SAFETY: checked AVX2 above; tokenizer reads only complete vectors.
        abnormal_gaps = unsafe { collect_words_avx2(bytes, words) };
      }
    } else {
      let mut previous_end = 0;
      let mut push_word = |word: &[u8]| {
        if !word.is_empty() {
          let start = word.as_ptr() as usize - bytes.as_ptr() as usize;
          let end = start + word.len();
          if !abnormal_gaps && previous_end != 0 {
            abnormal_gaps =
              start != previous_end + 1 || bytes[previous_end] != b' ';
          }
          words.push((start, end));
          previous_end = end;
        }
      };
      if text.is_ascii() {
        bytes
          .split(|byte| {
            matches!(byte, b'\t'..=b'\r' | b' ')
              || (!pypy_ascii_controls && matches!(byte, 0x1c..=0x1f))
          })
          .for_each(&mut push_word);
      } else {
        // Python also considers U+001C..U+001F whitespace.
        text
          .split(|c: char| {
            c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
          })
          .for_each(|word| push_word(word.as_bytes()));
      }
    }
    if words.is_empty() {
      return;
    }
    let width = ngram_size.min(words.len());
    hashes.reserve(words.len() - width + 1);
    if !abnormal_gaps || width == 1 {
      for window in words.windows(width) {
        hashes.push(calculate_hash_fast(
          &bytes[window[0].0..window[width - 1].1],
        ));
      }
    } else {
      normalized.clear();
      normalized.reserve(bytes.len());
      for (start, end) in words.iter_mut() {
        if !normalized.is_empty() {
          normalized.push(b' ');
        }
        let new_start = normalized.len();
        normalized.extend_from_slice(&bytes[*start..*end]);
        *start = new_start;
        *end = normalized.len();
      }
      for window in words.windows(width) {
        hashes.push(calculate_hash_fast(
          &normalized[window[0].0..window[width - 1].1],
        ));
      }
    }
  }
}

fn ascii_prefix_len(bytes: &[u8]) -> usize {
  let mut chunks = bytes.chunks_exact(8);
  for (i, chunk) in chunks.by_ref().enumerate() {
    let bits =
      u64::from_le_bytes(chunk.try_into().unwrap()) & 0x8080_8080_8080_8080;
    if bits != 0 {
      return i * 8 + bits.trailing_zeros() as usize / 8;
    }
  }
  bytes.len() - chunks.remainder().len()
    + chunks
      .remainder()
      .iter()
      .take_while(|c| c.is_ascii())
      .count()
}

#[cfg(target_arch = "x86_64")]
#[inline]
const fn whitespace_len(bytes: &[u8]) -> usize {
  match bytes {
    [b'\t'..=b'\r' | 0x1c..=b' ', ..] => 1,
    [0xc2, 0x85 | 0xa0, ..] => 2,
    [0xe1, 0x9a, 0x80, ..]
    | [0xe2, 0x80, 0x80..=0x8a | 0xa8 | 0xa9 | 0xaf, ..]
    | [0xe2, 0x81, 0x9f, ..]
    | [0xe3, 0x80, 0x80, ..] => 3,
    _ => 0,
  }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn collect_words_avx2(
  bytes: &[u8],
  words: &mut Vec<(usize, usize)>,
) -> bool {
  use std::arch::x86_64::{
    _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_min_epu8,
    _mm256_movemask_epi8, _mm256_or_si256, _mm256_set1_epi8, _mm256_sub_epi8,
  };
  let mut abnormal = false;
  let mut start = 0;
  let mut previous_end = 0;
  let mut emit = |end, whitespace| {
    if start < end {
      if !abnormal && previous_end != 0 {
        abnormal = start != previous_end + 1 || bytes[previous_end] != b' ';
      }
      words.push((start, end));
      previous_end = end;
    }
    start = end + whitespace;
  };
  let mut chunks = bytes.chunks_exact(32);
  let mut base = 0;
  for chunk in chunks.by_ref() {
    // SAFETY: chunk has 32 initialized readable bytes; load is unaligned.
    let v = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast()) };
    let is_09_0d = _mm256_cmpeq_epi8(
      _mm256_min_epu8(
        _mm256_sub_epi8(v, _mm256_set1_epi8(9)),
        _mm256_set1_epi8(4),
      ),
      _mm256_sub_epi8(v, _mm256_set1_epi8(9)),
    );
    let is_1c_20 = _mm256_cmpeq_epi8(
      _mm256_min_epu8(
        _mm256_sub_epi8(v, _mm256_set1_epi8(28)),
        _mm256_set1_epi8(4),
      ),
      _mm256_sub_epi8(v, _mm256_set1_epi8(28)),
    );
    let ascii = u32::from_ne_bytes(
      _mm256_movemask_epi8(_mm256_or_si256(is_09_0d, is_1c_20)).to_ne_bytes(),
    );
    let is_e1_e3 = _mm256_cmpeq_epi8(
      _mm256_min_epu8(
        _mm256_sub_epi8(v, _mm256_set1_epi8(-31)),
        _mm256_set1_epi8(2),
      ),
      _mm256_sub_epi8(v, _mm256_set1_epi8(-31)),
    );
    let is_c2 = _mm256_cmpeq_epi8(v, _mm256_set1_epi8(-62));
    let mut mask = ascii
      | u32::from_ne_bytes(
        _mm256_movemask_epi8(_mm256_or_si256(is_e1_e3, is_c2)).to_ne_bytes(),
      );
    while mask != 0 {
      let bit = mask & mask.wrapping_neg();
      let pos = base + mask.trailing_zeros() as usize;
      let width = if (ascii & bit) != 0 {
        1
      } else {
        whitespace_len(&bytes[pos..])
      };
      if width != 0 {
        emit(pos, width);
      }
      mask ^= bit;
    }
    base += 32;
  }
  for offset in 0..chunks.remainder().len() {
    let pos = base + offset;
    let width = whitespace_len(&bytes[pos..]);
    if width != 0 {
      emit(pos, width);
    }
  }
  emit(bytes.len(), 0);
  abnormal
}

impl RMinHash {
  fn build_native_text_matrix(
    texts: &Bound<'_, PyAny>,
    num_perm: usize,
    seed: u64,
    ngram_size: usize,
    lowercase: bool,
  ) -> PyResult<RMinHashDigestMatrix> {
    let config = crate::rminhash::DigestBuildConfig::from_env();
    let shared = crate::rminhash::shared_permutations(num_perm, seed);
    let mut matrix_data = Vec::new();
    let mut batch: Vec<PyBackedStr> = Vec::with_capacity(config.doc_chunk_size);
    let py = texts.py();
    let mut flush = |batch: &mut Vec<PyBackedStr>| -> PyResult<()> {
      if batch.is_empty() {
        return Ok(());
      }
      let start = matrix_data.len();
      let end = batch
        .len()
        .checked_mul(num_perm)
        .and_then(|n| start.checked_add(n))
        .ok_or_else(|| {
          PyValueError::new_err("text digest matrix size overflow")
        })?;
      matrix_data.resize(end, u32::MAX);
      // PyBackedStr keeps the immutable Unicode backing alive across detach.
      py.detach(|| {
        let process =
          |(shingler, hashes): &mut (TextShingler, Vec<u64>),
           (row, text): (&mut [u32], &PyBackedStr)| {
            hashes.clear();
            shingler.hash(text, ngram_size, lowercase, hashes);
            Self::apply_token_hashes_to_values(
              row,
              &shared.pairs,
              &shared.soa,
              hashes,
            );
          };
        let use_parallel = batch.len()
          >= config.doc_par_batch_size.min(config.doc_chunk_size)
          && rayon::current_num_threads() > 1;
        if use_parallel {
          matrix_data[start..]
            .par_chunks_mut(num_perm)
            .zip(batch.par_iter())
            .with_min_len(4)
            .for_each_init(|| (TextShingler::default(), Vec::new()), process);
        } else {
          let mut state = (TextShingler::default(), Vec::new());
          for pair in matrix_data[start..]
            .chunks_exact_mut(num_perm)
            .zip(batch.iter())
          {
            process(&mut state, pair);
          }
        }
      });
      batch.clear();
      Ok(())
    };
    Self::for_each_document(texts, |document| {
      batch.push(document.extract::<PyBackedStr>()?);
      if batch.len() == config.doc_chunk_size {
        flush(&mut batch)?;
      }
      Ok(())
    })?;
    flush(&mut batch)?;
    Ok(RMinHashDigestMatrix {
      rows: matrix_data.len() / num_perm,
      num_perm,
      data: matrix_data,
      rho_sidecar: None,
    })
  }
}

#[pymethods]
impl RMinHashDigestMatrix {
  #[must_use]
  pub const fn len(&self) -> usize {
    self.rows
  }

  #[must_use]
  pub const fn is_empty(&self) -> bool {
    self.rows == 0
  }

  #[must_use]
  pub const fn get_num_perm(&self) -> usize {
    self.num_perm
  }

  /// Copy the signatures into nested Python lists.
  #[pyo3(name = "to_rows")]
  fn py_to_rows<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
    PyList::new(py, self.data.chunks_exact(self.num_perm))
  }

  /// Copy the row-major signatures to a native-endian uint32 byte buffer.
  #[must_use]
  pub fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
    // SAFETY: u32 is an initialized primitive with no padding; the slice
    // stays borrowed and immutable while PyBytes copies it.
    let (_, bytes, _) = unsafe { self.data.align_to::<u8>() };
    PyBytes::new(py, bytes)
  }
  /// Return only the requested digest rows, in order, preserving duplicates.
  ///
  /// # Errors
  /// Raises `IndexError` if a requested index is outside the matrix.
  pub fn rows_at(&self, indices: Vec<isize>) -> PyResult<Vec<Vec<u32>>> {
    indices
      .into_iter()
      .map(|index| {
        let row = usize::try_from(index)
          .ok()
          .filter(|&row| row < self.rows)
          .ok_or_else(|| {
            PyIndexError::new_err(format!(
              "digest row index out of range: {index}"
            ))
          })?;
        Ok(self.row(row).to_vec())
      })
      .collect()
  }

  #[must_use]
  pub fn get_rho_non_empty_counts(&self) -> Option<Vec<usize>> {
    let sidecar = self.rho_sidecar.as_ref()?;
    Some(
      sidecar
        .non_empty_counts
        .iter()
        .copied()
        .map(usize::from)
        .collect(),
    )
  }

  #[must_use]
  pub fn get_rho_source_token_counts(&self) -> Option<Vec<usize>> {
    let sidecar = self.rho_sidecar.as_ref()?;
    Some(
      sidecar
        .source_token_counts
        .iter()
        .copied()
        .map(usize::from)
        .collect(),
    )
  }

  #[must_use]
  pub fn get_rho_sparse_occupancy_threshold(&self) -> Option<usize> {
    self
      .rho_sidecar
      .as_ref()
      .map(|sidecar| sidecar.sparse_occupancy_threshold)
  }

  #[must_use]
  pub fn get_rho_sparse_row_rate(&self) -> Option<f64> {
    let sidecar = self.rho_sidecar.as_ref()?;
    if sidecar.non_empty_counts.is_empty() {
      return Some(0.0);
    }
    let sparse_rows = sidecar
      .non_empty_counts
      .iter()
      .filter(|&&count| usize::from(count) < sidecar.sparse_occupancy_threshold)
      .count();
    Some(ratio_usize(sparse_rows, sidecar.non_empty_counts.len()))
  }
}

impl RMinHashDigestMatrix {
  #[must_use]
  pub fn to_rows(&self) -> Vec<Vec<u32>> {
    self
      .data
      .chunks_exact(self.num_perm)
      .map(<[u32]>::to_vec)
      .collect()
  }
}

#[pymethods]
impl RMinHash {
  /// Signature algorithm version; signatures from different versions are incompatible.
  #[classattr]
  const ALGORITHM_VERSION: u32 = 2;

  /// Creates a new `RMinHash` instance.
  ///
  /// # Arguments
  ///
  /// * `num_perm` - The number of permutations to use in the `MinHash` algorithm.
  /// * `seed` - A seed value for the random number generator.
  ///
  /// # Errors
  ///
  /// Returns an error when `num_perm` is zero.
  #[new]
  pub fn new(num_perm: usize, seed: u64) -> PyResult<Self> {
    Self::validate_num_perm(num_perm)?;
    let shared = crate::rminhash::shared_permutations(num_perm, seed);

    Ok(Self {
      num_perm,
      seed,
      hash_values: vec![u32::MAX; num_perm],
      permutations: shared.pairs,
      permutations_soa: shared.soa,
    })
  }

  /// Creates `RMinHash` objects from an iterable of token iterables.
  ///
  /// # Errors
  ///
  /// Returns an error if `num_perm` is zero, the outer input is not iterable,
  /// or any token has an unsupported type.
  #[classmethod]
  #[pyo3(signature = (token_sets, num_perm, seed))]
  pub fn from_token_sets(
    _cls: &Bound<'_, PyType>,
    token_sets: &Bound<'_, PyAny>,
    num_perm: usize,
    seed: u64,
  ) -> PyResult<Vec<Self>> {
    Self::validate_num_perm(num_perm)?;
    let matrix = Self::build_digest_matrix_from_token_sets(
      token_sets,
      num_perm,
      seed,
      extend_token_hashes_from_document,
    )?;
    Ok(Self::from_matrix(&matrix, seed))
  }

  /// Computes `RMinHash` digests from an iterable of token iterables.
  ///
  /// # Errors
  ///
  /// Returns an error if `num_perm` is zero, the outer input is not iterable,
  /// or any token has an unsupported type.
  #[classmethod]
  #[pyo3(signature = (token_sets, num_perm, seed))]
  pub fn digests_from_token_sets(
    _cls: &Bound<'_, PyType>,
    token_sets: &Bound<'_, PyAny>,
    num_perm: usize,
    seed: u64,
  ) -> PyResult<Vec<Vec<u32>>> {
    Self::validate_num_perm(num_perm)?;
    let matrix = Self::build_digest_matrix_from_token_sets(
      token_sets,
      num_perm,
      seed,
      extend_token_hashes_from_document,
    )?;
    Ok(matrix.to_rows())
  }

  /// Hashes token documents into `u64` token hashes.
  ///
  /// This method is intended for high-throughput workflows where token hashing
  /// is reused across multiple runs.
  ///
  /// # Errors
  ///
  /// Returns an error if the outer input is not iterable or any token has an
  /// unsupported type.
  #[classmethod]
  #[pyo3(signature = (token_sets))]
  pub fn hash_token_sets(
    _cls: &Bound<'_, PyType>,
    token_sets: &Bound<'_, PyAny>,
  ) -> PyResult<Vec<Vec<u64>>> {
    Self::build_token_hash_rows(token_sets, extend_token_hashes_from_document)
  }

  /// Computes `RMinHash` digests in a compact row-major matrix.
  ///
  /// This avoids building one Python object per document and is intended for
  /// high-throughput bulk workflows.
  ///
  /// # Errors
  ///
  /// Returns an error if `num_perm` is zero, the outer input is not iterable,
  /// or any token has an unsupported type.
  #[classmethod]
  #[pyo3(signature = (token_sets, num_perm, seed))]
  pub fn digest_matrix_from_token_sets(
    _cls: &Bound<'_, PyType>,
    token_sets: &Bound<'_, PyAny>,
    num_perm: usize,
    seed: u64,
  ) -> PyResult<RMinHashDigestMatrix> {
    Self::validate_num_perm(num_perm)?;
    Self::build_digest_matrix_from_token_sets(
      token_sets,
      num_perm,
      seed,
      extend_token_hashes_from_document,
    )
  }

  /// Builds standard R-MinHash signatures directly from an iterable of texts.
  ///
  /// Split each text like Python's whitespace `str.split()`. By default case
  /// is unchanged; `lowercase=True` applies Rust's Unicode lowercase rules,
  /// which can differ from a Python build using a different Unicode version.
  /// Hash each window of `ngram_size` words joined with a single ASCII space.
  /// A non-empty text shorter than the window is one shingle; an empty or
  /// whitespace-only text yields the empty signature.
  ///
  /// # Errors
  ///
  /// Returns an error if either size is zero or the input is not an iterable
  /// of Unicode strings that can be encoded as UTF-8.
  #[classmethod]
  #[pyo3(signature = (texts, num_perm, seed, *, ngram_size=5, lowercase=false))]
  pub fn digest_matrix_from_texts(
    _cls: &Bound<'_, PyType>,
    texts: &Bound<'_, PyAny>,
    num_perm: usize,
    seed: u64,
    ngram_size: usize,
    lowercase: bool,
  ) -> PyResult<RMinHashDigestMatrix> {
    Self::validate_num_perm(num_perm)?;
    if ngram_size == 0 {
      return Err(PyValueError::new_err("ngram_size must be positive"));
    }
    if texts.cast::<PyString>().is_ok() || texts.cast::<PyBytes>().is_ok() {
      return Err(PyTypeError::new_err(
        "texts must be an iterable of str, not a single text",
      ));
    }

    Self::build_native_text_matrix(texts, num_perm, seed, ngram_size, lowercase)
  }

  /// Computes a compact row-major matrix using the Rho multi-probe sketch.
  ///
  /// This is an O(tokens) alternative sketching strategy that maps each token
  /// hash into one or more permutation buckets, followed by deterministic
  /// densification for empty buckets.
  ///
  /// # Errors
  ///
  /// Returns an error if `num_perm` is zero, the outer input is not iterable,
  /// or any token has an unsupported type.
  #[classmethod]
  #[pyo3(signature = (token_sets, num_perm, seed, probes=DEFAULT_RHO_PROBES))]
  pub fn digest_matrix_from_token_sets_rho(
    _cls: &Bound<'_, PyType>,
    token_sets: &Bound<'_, PyAny>,
    num_perm: usize,
    seed: u64,
    probes: usize,
  ) -> PyResult<RMinHashDigestMatrix> {
    Self::validate_num_perm(num_perm)?;
    let matrix = if let Some(matrix) =
      Self::try_build_rho_digest_matrix_raw_parallel(
        token_sets, num_perm, seed, probes,
      )? {
      matrix
    } else if let Some(matrix) =
      Self::try_build_rho_digest_matrix_from_token_sets_parallel(
        token_sets, num_perm, seed, probes,
      )?
    {
      matrix
    } else {
      Self::build_rho_digest_matrix_from_token_sets_streaming(
        token_sets, num_perm, seed, probes,
      )?
    };

    Ok(matrix)
  }

  /// Computes `RMinHash` digests in a compact row-major matrix from pre-hashed tokens.
  ///
  /// # Errors
  ///
  /// Returns an error if `num_perm` is zero, the outer input is not iterable,
  /// or any token hash is not an unsigned 64-bit integer.
  #[classmethod]
  #[pyo3(signature = (token_hash_sets, num_perm, seed))]
  pub fn digest_matrix_from_token_hash_sets(
    _cls: &Bound<'_, PyType>,
    token_hash_sets: &Bound<'_, PyAny>,
    num_perm: usize,
    seed: u64,
  ) -> PyResult<RMinHashDigestMatrix> {
    Self::validate_num_perm(num_perm)?;
    Self::build_digest_matrix_from_token_sets(
      token_hash_sets,
      num_perm,
      seed,
      extend_prehashed_token_values_from_document,
    )
  }

  /// Computes a compact row-major matrix from pre-hashed tokens using the Rho sketch.
  ///
  /// # Errors
  ///
  /// Returns an error if `num_perm` is zero, the outer input is not iterable,
  /// or any token hash is not an unsigned 64-bit integer.
  #[classmethod]
  #[pyo3(signature = (token_hash_sets, num_perm, seed, probes=DEFAULT_RHO_PROBES))]
  pub fn digest_matrix_from_token_hash_sets_rho(
    _cls: &Bound<'_, PyType>,
    token_hash_sets: &Bound<'_, PyAny>,
    num_perm: usize,
    seed: u64,
    probes: usize,
  ) -> PyResult<RMinHashDigestMatrix> {
    Self::validate_num_perm(num_perm)?;
    Self::build_rho_digest_matrix_from_token_hash_sets(
      token_hash_sets,
      num_perm,
      seed,
      probes,
    )
  }

  /// Computes `RMinHash` digests in a compact row-major matrix from one flat
  /// token-hash buffer and row offsets.
  /// Row offsets are snapshotted before acquiring or copying token values.
  /// Large buffers in single-thread mode are read directly while retaining
  /// the GIL, including when the input view is readonly.
  ///
  /// # Errors
  ///
  /// Returns an error if `num_perm` is zero, inputs are not unsigned-integer
  /// iterables/buffers, or `row_offsets` do not describe valid row boundaries.
  #[classmethod]
  #[pyo3(signature = (token_hashes, row_offsets, num_perm, seed))]
  pub fn digest_matrix_from_flat_token_hashes(
    _cls: &Bound<'_, PyType>,
    token_hashes: &Bound<'_, PyAny>,
    row_offsets: &Bound<'_, PyAny>,
    num_perm: usize,
    seed: u64,
  ) -> PyResult<RMinHashDigestMatrix> {
    Self::validate_num_perm(num_perm)?;
    Self::build_digest_matrix_from_flat_python_hashes(
      token_hashes,
      row_offsets,
      num_perm,
      seed,
    )
  }

  /// Computes a compact row-major matrix from flat pre-hashed buffers using the Rho sketch.
  ///
  /// # Errors
  ///
  /// Returns an error if `num_perm` is zero, inputs are not unsigned-integer
  /// iterables/buffers, or `row_offsets` do not describe valid row boundaries.
  #[classmethod]
  #[pyo3(signature = (token_hashes, row_offsets, num_perm, seed, probes=DEFAULT_RHO_PROBES))]
  pub fn digest_matrix_from_flat_token_hashes_rho(
    _cls: &Bound<'_, PyType>,
    token_hashes: &Bound<'_, PyAny>,
    row_offsets: &Bound<'_, PyAny>,
    num_perm: usize,
    seed: u64,
    probes: usize,
  ) -> PyResult<RMinHashDigestMatrix> {
    Self::validate_num_perm(num_perm)?;
    let flat_hashes = Self::parse_flat_token_hashes(token_hashes)?;
    let offsets = Self::parse_row_offsets(row_offsets)?;
    Self::build_rho_digest_matrix_from_flat_token_hashes(
      &flat_hashes,
      &offsets,
      num_perm,
      seed,
      probes,
    )
  }

  /// Computes `RMinHash` digests in a compact row-major matrix from bytes-only tokens.
  ///
  /// # Errors
  ///
  /// Returns an error if `num_perm` is zero, the outer input is not iterable,
  /// or any token is not a bytes-like object.
  #[classmethod]
  #[pyo3(signature = (token_byte_sets, num_perm, seed))]
  pub fn digest_matrix_from_token_byte_sets(
    _cls: &Bound<'_, PyType>,
    token_byte_sets: &Bound<'_, PyAny>,
    num_perm: usize,
    seed: u64,
  ) -> PyResult<RMinHashDigestMatrix> {
    Self::validate_num_perm(num_perm)?;
    Self::build_digest_matrix_from_token_sets(
      token_byte_sets,
      num_perm,
      seed,
      extend_byte_token_hashes_from_document,
    )
  }

  /// Updates the `MinHash` with a new set of items.
  ///
  /// # Arguments
  ///
  /// * `items` - `str`, bytes-like object, or iterable of `str`/bytes-like tokens.
  ///
  /// # Errors
  ///
  /// Returns an error if `items` is neither a supported bytes-like object
  /// nor an iterable of supported token types.
  #[pyo3(signature = (items))]
  pub fn update(&mut self, items: &Bound<'_, PyAny>) -> PyResult<()> {
    self.ensure_permutations();
    let mut hash_batch = Vec::with_capacity(HASH_BATCH_SIZE);
    Self::apply_document_to_values(
      items,
      &mut self.hash_values,
      &self.permutations,
      &self.permutations_soa,
      &mut hash_batch,
    )?;
    Ok(())
  }

  /// Returns the current `MinHash` digest.
  ///
  /// # Returns
  ///
  /// A vector of u32 values representing the `MinHash` signature.
  #[must_use]
  pub fn digest(&self) -> Vec<u32> {
    self.hash_values.clone()
  }

  /// Calculates the Jaccard similarity between this `MinHash` and another.
  ///
  /// # Arguments
  ///
  /// * `other` - Another `RMinHash` instance to compare with.
  ///
  /// # Returns
  ///
  /// A float value representing the estimated `Jaccard` similarity.
  ///
  /// # Errors
  ///
  /// Returns an error when instances have incompatible parameters.
  pub fn jaccard(&self, other: &Self) -> PyResult<f64> {
    self.ensure_compatible_for_jaccard(other)?;
    Ok(self.jaccard_unchecked(other))
  }

  fn __setstate__(&mut self, state: &Bound<'_, PyBytes>) -> PyResult<()> {
    let payload = state.as_bytes().strip_prefix(PY_STATE_PREFIX).ok_or_else(|| {
      PyValueError::new_err(
        "unsupported RMinHash state version; rebuild the sketch from its tokens",
      )
    })?;
    let decoded: Self = postcard::from_bytes(payload).map_err(|err| {
      PyValueError::new_err(format!(
        "failed to deserialize RMinHash state: {err}"
      ))
    })?;
    decoded.validate_state()?;
    *self = decoded;
    Ok(())
  }

  fn __getstate__<'py>(
    &self,
    py: Python<'py>,
  ) -> PyResult<Bound<'py, PyBytes>> {
    let encoded =
      postcard::to_extend(self, PY_STATE_PREFIX.to_vec()).map_err(|err| {
        PyValueError::new_err(format!(
          "failed to serialize RMinHash state: {err}"
        ))
      })?;
    Ok(PyBytes::new(py, &encoded))
  }

  const fn __getnewargs__(&self) -> (usize, u64) {
    (self.num_perm, self.seed)
  }

  fn __reduce__(&self) -> PyResult<ReduceResult> {
    Python::attach(|py| {
      let type_obj = py.get_type::<Self>().into();
      let state = self.__getstate__(py)?.into();
      Ok((type_obj, (self.num_perm, self.seed), state))
    })
  }
}
