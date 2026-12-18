"""Regression tests for nested-ParLoop BLAS single-thread guard, small-tile micro-GEMM
fast path in parakeet_gemm_acc, and outer-SIMD inner gather/popcount guard."""

from __future__ import annotations

import numpy as np

from examples.bio_algorithms import batched_kabsch_rmsd
from examples.bio_gallery import tanimoto_nearest_hit_loop
from examples.diverse_algorithms import bilateral_filter_par
from benchmarks.scientific_suite import nbody_par


def test_batched_kabsch_emits_single_thread_blas_guard_and_micro_gemm_threshold():
  rng = np.random.default_rng(3)
  P = rng.standard_normal((16, 32, 3))
  Q = rng.standard_normal((32, 3))
  got = batched_kabsch_rmsd(P, Q, _backend="multicore")
  ref = batched_kabsch_rmsd(P, Q, _backend="c")
  np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-11)

  src = batched_kabsch_rmsd.specialize(P, Q, _backend="multicore").source
  # parakeet_gemm_acc must fast-path tiny matrices (e.g. 32 x 3 x 3) to parakeet_micro_gemm_acc
  assert "m * n * k < INT64_C(8192)" in src
  # Any ParLoop whose body calls gemm/gemm_acc must guard worker threads with single-thread BLAS
  if "parakeet_gemm_acc(" in src:
    assert "parakeet_blas_single_thread_enter(rt)" in src


def test_outer_simd_strip_rejects_inner_gather_popcount_but_keeps_bilateral_and_nbody():
  rng = np.random.default_rng(5)
  q = rng.integers(0, 2**63, size=(16, 32), dtype=np.uint64)
  l = rng.integers(0, 2**63, size=(64, 32), dtype=np.uint64)
  tan_src = tanimoto_nearest_hit_loop.specialize(q, l, _backend="c").source
  assert "_vs0_v" not in tan_src
  out_tan = tanimoto_nearest_hit_loop(q, l, _backend="c")
  assert out_tan.shape == (16,)

  # Unit-stride stencil (bilateral) and hoisted-load pairwise loop (nbody) keep outer strip-mining
  img = rng.standard_normal((48, 48)).astype(np.float32)
  bil_src = bilateral_filter_par.specialize(img, 2, 1.5, 0.5).source
  assert "_vs0_v" in bil_src

  pos = rng.standard_normal((64, 3))
  mass = rng.uniform(0.5, 2.0, size=64)
  nb_src = nbody_par.specialize(pos, mass, 1e-2).source
  assert "_vs0_v" in nb_src
