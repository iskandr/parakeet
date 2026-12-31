"""Tests for Parakeet's public package layout, lazy submodules, and clean __all__ / dir()."""

from __future__ import annotations

import subprocess
import sys

import parakeet as par

_FOREGROUNDED_SUBMODULES = (
  "alignment",
  "arrow",
  "atomistic",
  "compiler",
  "einops",
  "errors",
  "nn",
  "numpy",
  "optim",
  "pandas",
  "scipy",
  "sparse",
  "testing",
  "torch",
  "xarray",
)

_INTERNAL_SUBPACKAGES = (
  "backends",
  "core_ops",
  "dsl",
  "frontend",
  "lib",
  "ndtypes",
  "prims",
  "runtime",
  "ssa",
  "syntax",
  "transforms",
)


def test_foregrounded_user_submodules_are_in_all_dir_and_accessible():
  all_set = set(par.__all__)
  dir_set = set(dir(par))
  assert dir_set == all_set
  for name in _FOREGROUNDED_SUBMODULES:
    assert name in all_set, f"expected user submodule {name!r} in parakeet.__all__"
    mod = getattr(par, name)
    assert getattr(mod, "__name__", "").startswith("parakeet.")


def test_internal_packages_and_graph_ast_nodes_tucked_away_with_compat():
  all_set = set(par.__all__)
  for name in _INTERNAL_SUBPACKAGES:
    assert name not in all_set, f"internal package {name!r} should not clutter parakeet.__all__"
    # Still accessible for backward compatibility
    mod = getattr(par, name)
    assert getattr(mod, "__name__", "") == f"parakeet.{name}"

  # Low-level compiler graph / proof types live canonically in par.compiler
  for sym in ("AlgebraicGraph", "AlgebraicSignature", "StreamedAxis", "BoundaryProfile", "PRIMITIVE_AXIOMS"):
    assert sym not in all_set, f"compiler internal {sym!r} should live in parakeet.compiler, not top-level __all__"
    assert hasattr(par.compiler, sym)
    assert getattr(par, sym) is getattr(par.compiler, sym)


def test_import_parakeet_keeps_optional_adapters_lazy():
  code = (
    "import sys, parakeet as par\n"
    "for mod in ('parakeet.pandas', 'parakeet.scipy', 'parakeet.torch', 'parakeet.xarray', "
    "'parakeet.testing', 'parakeet.compiler', 'scipy', 'pandas', 'torch', 'xarray', 'pysam', 'pyarrow'):\n"
    "  assert mod not in sys.modules, f'unexpected eager import: {mod}'\n"
    "assert par.compiler.AlgebraicGraph is par.AlgebraicGraph\n"
    "assert 'parakeet.compiler' in sys.modules\n"
  )
  proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
  assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_show_rewrite_works_after_package_import():
  import numpy as np

  @par.jit
  def add_one(x):
    return x + 1.0

  rep = par.show_rewrite(add_one, np.ones(4, dtype=np.float32))
  assert rep.fn_name == "add_one"
