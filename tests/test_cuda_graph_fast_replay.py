"""Tests for O(1) CUDA Graph steady-state replay conflict guard and SMEM carveout."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from parakeet.backends import cuda_rt


def test_cuda_rt_fast_replay_and_smem_carveout_source_and_build(tmp_path):
  src = cuda_rt.CUDA_RT_SOURCE
  # O(1) steady-state replay guard present across memset, kernel, and cuBLASLt child-graph nodes.
  assert src.count("seg->replay_ptrs_changed = 0;") == 3
  assert src.count("if (seg->replay_ptrs_changed") >= 3
  # Static SMEM carveout attribute setup when loading functions.
  assert "g_drv.func_get_attr(&static_smem, 1, fn)" in src
  assert "g_drv.func_set_attr(fn, 9, 100);" in src
  # Per-call cached CUcontext reuse in parakeet_cu_take_output.
  assert "rt->cur_ctx = NULL;" in src
  assert "*owner_ctx = rt->cur_ctx;" in src

  if sys.platform == "win32":
    pytest.skip("POSIX C compiler check")
  cc = os.environ.get("CC", "cc")
  c_path = tmp_path / "cuda_rt_check.c"
  o_path = tmp_path / "cuda_rt_check.o"
  c_path.write_text(src)
  res = subprocess.run([cc, "-O2", "-c", "-fPIC", str(c_path), "-o", str(o_path)], capture_output=True, text=True)
  assert res.returncode == 0, res.stderr
