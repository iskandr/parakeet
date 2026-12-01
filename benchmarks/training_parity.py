"""Compare the first gradient consumed by Adam and the resulting parameter delta."""

from __future__ import annotations

import numpy as np


def named_arrays(tree, path=""):
  if isinstance(tree, (tuple, dict)):
    items = enumerate(tree) if isinstance(tree, tuple) else tree.items()
    for key, value in items:
      yield from named_arrays(value, f"{path}.{key}" if path else str(key))
  else:
    yield path, np.asarray(tree)


def first_step(initial, updated, gradients, *, gradient_scale=1.0):
  """Host snapshot after the cold step, outside the cold and warm timing intervals."""
  before = dict(named_arrays(initial))
  after = dict(named_arrays(updated))
  grad = dict(named_arrays(gradients))
  if before.keys() != after.keys() or before.keys() != grad.keys():
    raise ValueError("first Adam step changed the parameter tree")
  for name, p in before.items():
    if after[name].shape != p.shape or grad[name].shape != p.shape:
      raise ValueError(f"first Adam step changed the shape of {name}")
  return {name: (grad[name] / np.float32(gradient_scale), after[name] - p) for name, p in before.items()}


def compare_step(reference, actual, *, tf32):
  """Require agreement per leaf in gradient and update, including near-zero leaves.

  RMS errors are scaled to each leaf's reference RMS. Adam's first update
  approaches a sign operation, so small gradient differences near zero can
  produce sparse, full-step differences. Report max absolute errors as well.
  """
  if actual.keys() != reference.keys() or not actual:
    raise ValueError("first-step comparison requires identical nonempty parameter trees")
  limits = {"gradient": (2e-8, 0.008 if tf32 else 2e-4), "update": (2e-7, 0.06 if tf32 else 0.005)}
  metrics = {}
  failed = []
  for name in sorted(reference):
    leaf = {}
    for i, (kind, (absolute, relative)) in enumerate(limits.items()):
      ref = np.asarray(reference[name][i], dtype=np.float64)
      got = np.asarray(actual[name][i], dtype=np.float64)
      if ref.shape != got.shape or not np.isfinite(ref).all() or not np.isfinite(got).all():
        leaf[kind] = {"error": "shape mismatch or non-finite values"}
        failed.append(f"{name}.{kind}")
        continue
      diff = got - ref
      rms = float(np.sqrt(np.mean(diff**2)))
      ref_rms = float(np.sqrt(np.mean(ref**2)))
      bound = absolute + relative * ref_rms
      leaf[kind] = {"max_abs": float(np.max(np.abs(diff))), "rms": rms, "reference_rms": ref_rms, "limit": bound}
      if rms > bound:
        failed.append(f"{name}.{kind}")
    metrics[name] = leaf
  result = {"reference": "torch_eager_fp32", "leaves": metrics, "failed": failed}
  if failed:
    result["error"] = f"FirstStepMismatch: {len(failed)} gradient/update checks failed: {', '.join(failed)}"
  return result
