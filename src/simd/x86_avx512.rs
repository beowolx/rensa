use crate::utils::permute_hash;

// The direct loads below consume the tuple's actual in-memory field order.
const _: () = assert!(std::mem::size_of::<(u64, u64)>() == 16);
const _: () = assert!(std::mem::offset_of!((u64, u64), 0) == 0);
const _: () = assert!(std::mem::offset_of!((u64, u64), 1) == 8);

const COEFFICIENT_INDICES: [[u64; 8]; 2] =
  [[0, 2, 4, 6, 8, 10, 12, 14], [1, 3, 5, 7, 9, 11, 13, 15]];

/// Applies eight affine permutations at a time, retaining their coefficients
/// and minima in registers across the token batch.
///
/// # Safety
/// The caller must establish AVX-512F and AVX-512DQ CPU/OS support.
pub(super) unsafe fn apply_hash_batch_to_values_avx512(
  hash_values: &mut [u32],
  permutations: &[(u64, u64)],
  hash_batch: &[u64],
) {
  let perm_len = hash_values.len().min(permutations.len());
  if perm_len == 0 || hash_batch.is_empty() {
    return;
  }

  let mut value_chunks = hash_values[..perm_len].chunks_exact_mut(8);
  let mut perm_chunks = permutations[..perm_len].chunks_exact(8);
  for (values, perms) in value_chunks.by_ref().zip(perm_chunks.by_ref()) {
    // SAFETY: the caller establishes AVX-512F/DQ support. The
    // coefficient chunk supplies 128 readable bytes with the tuple layout
    // checked above; indices supply 128 readable bytes. The values chunk
    // supplies 32 readable/writable bytes. The nonempty token slice supplies
    // exactly count reads of 8 bytes. All modified registers are declared.
    // Inline assembly keeps this kernel compatible with Rust 1.83, before
    // AVX-512 intrinsics and target_feature were stabilized.
    unsafe {
      core::arch::asm!(
        "vmovdqu64 zmm2, [{perms}]",
        "vmovdqu64 zmm3, [{perms} + 64]",
        "vmovdqu64 zmm0, [{indices}]",
        "vmovdqu64 zmm1, [{indices} + 64]",
        "vpermi2q zmm0, zmm2, zmm3",
        "vpermi2q zmm1, zmm2, zmm3",
        "vpmovzxdq zmm2, ymmword ptr [{values}]",
        "2:",
        "vpbroadcastq zmm3, [{cursor}]",
        "vpmullq zmm3, zmm3, zmm0",
        "vpaddq zmm3, zmm3, zmm1",
        "vpsrlq zmm3, zmm3, 32",
        "vpminuq zmm2, zmm2, zmm3",
        "add {cursor}, 8",
        "dec {count}",
        "jnz 2b",
        "vpmovqd ymmword ptr [{values}], zmm2",
        perms = in(reg) perms.as_ptr(),
        indices = in(reg) COEFFICIENT_INDICES.as_ptr(),
        values = in(reg) values.as_mut_ptr(),
        cursor = inout(reg) hash_batch.as_ptr() => _,
        count = inout(reg) hash_batch.len() => _,
        out("zmm0") _,
        out("zmm1") _,
        out("zmm2") _,
        out("zmm3") _,
        options(nostack),
      );
    }
  }

  for (value, &(a, b)) in value_chunks
    .into_remainder()
    .iter_mut()
    .zip(perm_chunks.remainder())
  {
    for &hash in hash_batch {
      *value = (*value).min(permute_hash(hash, a, b));
    }
  }
}

/// Reduces a 128-hash tile for all fallback coordinates, loading that tile
/// once for the row rather than reloading it for every affine permutation.
#[cfg(target_arch = "x86_64")]
unsafe fn apply_resident_fallback(
  hash_values: &mut [u32],
  permutations: &[(u64, u64)],
  hashes: &[u64; 128],
) {
  let count = hash_values.len().min(permutations.len()) / 16;
  if count == 0 {
    return;
  }
  macro_rules! step {
    ($input:literal, $temp:literal, $min:literal) => {
      concat!(
        "vpmullq zmm",
        stringify!($temp),
        ", zmm",
        stringify!($input),
        ", zmm0\n",
        "vpaddq zmm",
        stringify!($temp),
        ", zmm",
        stringify!($temp),
        ", zmm1\n",
        "vpminuq zmm",
        stringify!($min),
        ", zmm",
        stringify!($min),
        ", zmm",
        stringify!($temp),
      )
    };
  }
  // SAFETY: the caller proves AVX-512F/DQ. The fixed tile contains all 16
  // vectors. Each iteration consumes one 16-coordinate block fitting
  // both slices. The mask is 16 bits, so every selected lane exists.
  // The top two bits encode fallback; the low 30 bits retain the high
  // 30 bits of the full affine value. Minima commute with that truncation.
  unsafe {
    core::arch::asm!(
      "vmovdqu64 zmm10, [{hashes} + 0]",
      "vmovdqu64 zmm11, [{hashes} + 64]",
      "vmovdqu64 zmm12, [{hashes} + 128]",
      "vmovdqu64 zmm13, [{hashes} + 192]",
      "vmovdqu64 zmm14, [{hashes} + 256]",
      "vmovdqu64 zmm15, [{hashes} + 320]",
      "vmovdqu64 zmm16, [{hashes} + 384]",
      "vmovdqu64 zmm17, [{hashes} + 448]",
      "vmovdqu64 zmm18, [{hashes} + 512]",
      "vmovdqu64 zmm19, [{hashes} + 576]",
      "vmovdqu64 zmm20, [{hashes} + 640]",
      "vmovdqu64 zmm21, [{hashes} + 704]",
      "vmovdqu64 zmm22, [{hashes} + 768]",
      "vmovdqu64 zmm23, [{hashes} + 832]",
      "vmovdqu64 zmm24, [{hashes} + 896]",
      "vmovdqu64 zmm25, [{hashes} + 960]",
      "mov {rank:e}, 0xc0000000",
      "vpbroadcastd zmm26, {rank:e}",
      "2:",
      "vmovdqu32 zmm27, [{out}]",
      "vpcmpud k1, zmm27, zmm26, 5",
      "kmovw {mask:e}, k1",
      "test {mask:e}, {mask:e}",
      "jz 3f",
      "4:",
      "bsf {lane:e}, {mask:e}",
      "mov {rank:e}, [{out} + {lane} * 4]",
      "shl {lane}, 4",
      "vpbroadcastq zmm0, [{coeff} + {lane}]",
      "vpbroadcastq zmm1, [{coeff} + {lane} + 8]",
      "vpternlogq zmm2, zmm2, zmm2, 0xff",
      "vmovdqa64 zmm3, zmm2",
      "vmovdqa64 zmm4, zmm2",
      "vmovdqa64 zmm5, zmm2",
      step!(10, 6, 2),
      step!(11, 7, 3),
      step!(12, 8, 4),
      step!(13, 9, 5),
      step!(14, 6, 2),
      step!(15, 7, 3),
      step!(16, 8, 4),
      step!(17, 9, 5),
      step!(18, 6, 2),
      step!(19, 7, 3),
      step!(20, 8, 4),
      step!(21, 9, 5),
      step!(22, 6, 2),
      step!(23, 7, 3),
      step!(24, 8, 4),
      step!(25, 9, 5),
      "vpminuq zmm2, zmm2, zmm3",
      "vpminuq zmm4, zmm4, zmm5",
      "vpminuq zmm2, zmm2, zmm4",
      "vshufi64x2 zmm3, zmm2, zmm2, 0x4e",
      "vpminuq zmm2, zmm2, zmm3",
      "vshufi64x2 zmm3, zmm2, zmm2, 0xb1",
      "vpminuq zmm2, zmm2, zmm3",
      "vpshufd zmm3, zmm2, 0x4e",
      "vpminuq zmm2, zmm2, zmm3",
      "vpsrlq zmm2, zmm2, 34",
      "vmovd {new:e}, xmm2",
      "or {new:e}, 0xc0000000",
      "cmp {new:e}, {rank:e}",
      "jae 5f",
      "shr {lane}, 4",
      "mov [{out} + {lane} * 4], {new:e}",
      "5:",
      "lea {lane:e}, [{mask} - 1]",
      "and {mask:e}, {lane:e}",
      "jnz 4b",
      "3:",
      "add {coeff}, 256",
      "add {out}, 64",
      "dec {count}",
      "jnz 2b",
      hashes = in(reg) hashes.as_ptr(),
      coeff = inout(reg) permutations.as_ptr() => _,
      out = inout(reg) hash_values.as_mut_ptr() => _,
      count = inout(reg) count => _,
      rank = lateout(reg) _, new = lateout(reg) _, mask = lateout(reg) _, lane = lateout(reg) _,
      out("zmm0") _,
      out("zmm1") _,
      out("zmm2") _,
      out("zmm3") _,
      out("zmm4") _,
      out("zmm5") _,
      out("zmm6") _,
      out("zmm7") _,
      out("zmm8") _,
      out("zmm9") _,
      out("zmm10") _,
      out("zmm11") _,
      out("zmm12") _,
      out("zmm13") _,
      out("zmm14") _,
      out("zmm15") _,
      out("zmm16") _,
      out("zmm17") _,
      out("zmm18") _,
      out("zmm19") _,
      out("zmm20") _,
      out("zmm21") _,
      out("zmm22") _,
      out("zmm23") _,
      out("zmm24") _,
      out("zmm25") _,
      out("zmm26") _,
      out("zmm27") _,
      out("k1") _,
      options(nostack),
    );
  }
}

/// Updates only fallback coordinates, mixing eight tokens per vector.
///
/// # Safety
/// The caller must establish AVX-512F and AVX-512DQ CPU/OS support.
pub(super) unsafe fn apply_bucket_fallback_avx512(
  hash_values: &mut [u32],
  permutations: &[(u64, u64)],
  hashes: &[u64],
  rank_bits: u32,
) {
  debug_assert!((1..32).contains(&rank_bits));
  #[cfg(target_arch = "x86_64")]
  let hashes = if rank_bits == 2
    && hash_values.len().min(permutations.len()) % 16 == 0
    && (128..160).contains(&hashes.len())
  {
    let (tile, tail) = hashes.split_first_chunk::<128>().unwrap();
    // SAFETY: this entry point already requires AVX-512F/DQ.
    unsafe { apply_resident_fallback(hash_values, permutations, tile) };
    if tail.is_empty() {
      return;
    }
    tail
  } else {
    hashes
  };
  let fallback = u32::MAX << (32 - rank_bits);
  let discarded = (1 << rank_bits) - 1;
  let blocks = hashes.len() / 32;
  let tail = &hashes[blocks * 32..];

  for (value, (a, b)) in hash_values.iter_mut().zip(permutations) {
    if *value < fallback {
      continue;
    }
    // Recover the greatest raw rank represented by the stored fraction.
    let mut minimum = (*value << rank_bits) | discarded;
    if blocks != 0 {
      // Minimize the whole affine value and truncate once, after reduction.
      let initial = (u64::from(minimum) << 32) | u64::from(u32::MAX);
      // SAFETY: the caller proves AVX-512F/DQ support. Broadcasts read the
      // initialized a/b scalars and eight-byte initial bound. The token loop reads
      // blocks * 32 initialized hashes. The final store writes only minimum.
      // All modified registers are declared, including flags via omission
      // of preserves_flags. No target_feature or AVX-512 intrinsics are
      // needed, retaining Rust 1.83 compatibility.
      unsafe {
        core::arch::asm!(
          "vpbroadcastq zmm0, [{a}]",
          "vpbroadcastq zmm1, [{b}]",
          "vpbroadcastq zmm2, [{initial}]",
          "vmovdqa64 zmm4, zmm2",
          "2:",
          "vmovdqu64 zmm3, [{cursor}]",
          "vmovdqu64 zmm5, [{cursor} + 64]",
          "vmovdqu64 zmm6, [{cursor} + 128]",
          "vmovdqu64 zmm7, [{cursor} + 192]",
          "vpmullq zmm3, zmm3, zmm0",
          "vpmullq zmm5, zmm5, zmm0",
          "vpmullq zmm6, zmm6, zmm0",
          "vpmullq zmm7, zmm7, zmm0",
          "vpaddq zmm3, zmm3, zmm1",
          "vpaddq zmm5, zmm5, zmm1",
          "vpaddq zmm6, zmm6, zmm1",
          "vpaddq zmm7, zmm7, zmm1",
          "vpminuq zmm2, zmm2, zmm3",
          "vpminuq zmm4, zmm4, zmm5",
          "vpminuq zmm2, zmm2, zmm6",
          "vpminuq zmm4, zmm4, zmm7",
          "add {cursor}, 256",
          "dec {count}",
          "jnz 2b",
          "vpminuq zmm2, zmm2, zmm4",
          // Reduce all eight u64 lanes: halves, 128-bit pairs, then neighbors.
          "vshufi64x2 zmm3, zmm2, zmm2, 0x4e",
          "vpminuq zmm2, zmm2, zmm3",
          "vshufi64x2 zmm3, zmm2, zmm2, 0xb1",
          "vpminuq zmm2, zmm2, zmm3",
          "vpshufd zmm3, zmm2, 0x4e",
          "vpminuq zmm2, zmm2, zmm3",
          "vpsrlq zmm2, zmm2, 32",
          "vmovd [{minimum}], xmm2",
          a = in(reg) a,
          b = in(reg) b,
          initial = in(reg) &raw const initial,
          minimum = in(reg) &raw mut minimum,
          cursor = inout(reg) hashes.as_ptr() => _,
          count = inout(reg) blocks => _,
          out("zmm0") _,
          out("zmm1") _,
          out("zmm2") _,
          out("zmm3") _,
          out("zmm4") _, out("zmm5") _, out("zmm6") _, out("zmm7") _,
          options(nostack),
        );
      }
    }
    // Zero is final; the early exit also keeps this short tail scalar.
    for &hash in tail {
      if minimum == 0 {
        break;
      }
      minimum = minimum.min(permute_hash(hash, *a, *b));
    }
    *value = fallback | (minimum >> rank_bits);
  }
}

#[cfg(test)]
mod tests {
  use crate::simd::x86_avx512::{
    apply_bucket_fallback_avx512, apply_hash_batch_to_values_avx512,
  };
  use rand_core::{RngCore, SeedableRng};
  use rand_xoshiro::Xoshiro256PlusPlus;

  fn supported() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
      && std::arch::is_x86_feature_detected!("avx512dq")
  }

  fn reference(hash: u64, a: u64, b: u64) -> u32 {
    let product = u128::from(hash) * u128::from(a) + u128::from(b);
    u32::try_from((product >> 32) & u128::from(u32::MAX)).unwrap()
  }

  #[test]
  fn avx512_affine_preserves_full_width_carries_and_overflow() {
    if !supported() {
      return;
    }
    let edges = [
      0,
      1,
      u64::MAX,
      u64::MAX - 1,
      u64::from(u32::MAX),
      1 << 32,
      1 << 63,
      0xaaaa_aaaa_5555_5555,
    ];
    for &hash in &edges {
      for &a in &edges {
        let permutations = edges.map(|b| (a, b));
        let mut values = [u32::MAX; 8];
        let expected = edges.map(|b| reference(hash, a, b));
        // SAFETY: both required CPU/OS features were detected above.
        unsafe {
          apply_hash_batch_to_values_avx512(
            &mut values,
            &permutations,
            &[hash],
          );
        }
        assert_eq!(values, expected, "hash={hash}, a={a}");
      }
    }
  }

  #[test]
  fn avx512_affine_matches_scalar_for_tails_empty_and_existing_minima() {
    if !supported() {
      return;
    }
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0x4156_5835_3132);
    for width in (0..=33).chain([63, 64, 65, 127, 128, 129, 511, 512]) {
      let permutations: Vec<_> = (0..width)
        .map(|_| (rng.next_u64(), rng.next_u64()))
        .collect();
      for hash_len in [0, 1, 2, 7, 8, 9, 31, 32, 129] {
        let hashes: Vec<_> = (0..hash_len).map(|_| rng.next_u64()).collect();
        for populated in [false, true] {
          let mut actual: Vec<_> = (0..width + 3)
            .map(|_| if populated { rng.next_u32() } else { u32::MAX })
            .collect();
          let mut expected = actual.clone();
          // Offset the mutable view and leave extra lanes without coefficients.
          // The kernel must preserve both those lanes and the outer sentinels.
          for (value, &(a, b)) in expected[1..].iter_mut().zip(&permutations) {
            for &hash in &hashes {
              *value = (*value).min(reference(hash, a, b));
            }
          }
          // SAFETY: both required CPU/OS features were detected above.
          unsafe {
            apply_hash_batch_to_values_avx512(
              &mut actual[1..],
              &permutations,
              &hashes,
            );
          }
          assert_eq!(actual, expected, "width={width}, hashes={hash_len}");
        }
      }
    }
  }

  #[test]
  fn avx512_bucket_fallback_reduces_every_vector_lane() {
    if !supported() {
      return;
    }
    for lane in 0..8 {
      let mut hashes = [u64::MAX; 40];
      hashes[8 + lane] = 0;
      let mut values = [u32::MAX];
      // SAFETY: both required CPU/OS features were detected above.
      unsafe {
        apply_bucket_fallback_avx512(&mut values, &[(1, 0)], &hashes, 2);
      }
      assert_eq!(values, [0xc000_0000], "minimum in lane {lane}");
    }
  }

  #[test]
  fn avx512_bucket_fallback_matches_scalar_at_boundaries_and_tails() {
    if !supported() {
      return;
    }
    let edges = [
      0,
      1,
      u64::MAX,
      u64::MAX - 1,
      u64::from(u32::MAX),
      1 << 32,
      1 << 63,
    ];
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    for width in [0, 1, 3, 7, 8, 9, 31, 32, 33, 127, 128, 129, 511, 512] {
      let permutations: Vec<_> = (0..width)
        .map(|lane| {
          if lane < edges.len() {
            (edges[lane], edges[edges.len() - lane - 1])
          } else {
            (rng.next_u64(), rng.next_u64())
          }
        })
        .collect();
      for hash_len in
        [0, 1, 7, 8, 9, 31, 32, 33, 39, 40, 127, 128, 129, 159, 160]
      {
        let hashes: Vec<_> = (0..hash_len)
          .map(|lane| {
            if lane < edges.len() {
              edges[lane]
            } else {
              rng.next_u64()
            }
          })
          .collect();
        for rank_bits in [1, 2, 8, 31] {
          let fallback = u32::MAX << (32 - rank_bits);
          let boundaries = [0, fallback - 1, fallback, fallback + 1, u32::MAX];
          let mut actual: Vec<_> = (0..width + 3)
            .map(|lane| boundaries[lane % boundaries.len()])
            .collect();
          let mut expected = actual.clone();
          for (value, &(a, b)) in expected[1..].iter_mut().zip(&permutations) {
            for &hash in &hashes {
              *value =
                (*value).min(fallback | (reference(hash, a, b) >> rank_bits));
            }
          }
          // SAFETY: both required CPU/OS features were detected above.
          unsafe {
            apply_bucket_fallback_avx512(
              &mut actual[1..],
              &permutations,
              &hashes,
              rank_bits,
            );
          }
          assert_eq!(
            actual, expected,
            "width={width}, hashes={hash_len}, rank_bits={rank_bits}"
          );
        }
      }
    }
  }
}
