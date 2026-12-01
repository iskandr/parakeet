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


def _adam_delta(g):
  # Closed form of the first bias-corrected update from zero moments.
  return -0.003 * g / (np.abs(g) + 1e-8)


def compare_step(reference, actual, *, tf32):
  """Check gradient agreement, the aggregate update and every Adam coordinate.

  A gradient interval around zero can produce either sign of update. Transport
  the gradient tolerance through the first-step Adam formula to check updates
  at those coordinates. Also record unconstrained cross-framework discrepancies,
  and verify that each actual update obeys Adam on its own gradient.
  """
  if actual.keys() != reference.keys() or not actual:
    raise ValueError("first-step comparison requires identical nonempty parameter trees")
  gradient_rtol = 0.008 if tf32 else 2e-4
  update_rtol = 0.06 if tf32 else 0.005
  metrics = {}
  failed = []
  raw_outliers = []
  update_ss = reference_ss = 0.0
  elements = 0
  for name in sorted(reference):
    g, delta = (np.asarray(a, dtype=np.float64) for a in actual[name])
    ref, ref_delta = (np.asarray(a, dtype=np.float64) for a in reference[name])
    if not (g.shape == ref.shape == delta.shape == ref_delta.shape) or not all(
      np.isfinite(a).all() for a in (g, delta, ref, ref_delta)
    ):
      metrics[name] = {"error": "shape mismatch or non-finite values"}
      failed.append(name)
      continue

    leaf = {}
    for kind, observed, expected, atol, rtol in (
      ("gradient", g, ref, 2e-8, gradient_rtol),
      ("update", delta, ref_delta, 2e-7, update_rtol),
    ):
      diff = observed - expected
      squared = float(np.sum(diff**2))
      ref_squared = float(np.sum(expected**2))
      rms = float(np.sqrt(squared / diff.size))
      ref_rms = float(np.sqrt(ref_squared / diff.size))
      limit = atol + rtol * ref_rms
      leaf[kind] = {"max_abs": float(np.max(np.abs(diff))), "rms": rms, "reference_rms": ref_rms, "limit": limit}
      if kind == "update":
        elements += diff.size
        update_ss += squared
        reference_ss += ref_squared
        if rms > limit:
          raw_outliers.append(name)
      elif rms > limit:
        failed.append(f"{name}.gradient")

    # The envelope handles round-off in the incoming gradient. The independent
    # residual check still detects a bad update even when the envelope spans zero.
    grad_bound = 2e-8 + gradient_rtol * (np.abs(ref) + leaf["gradient"]["reference_rms"])
    low = _adam_delta(ref + grad_bound)
    high = _adam_delta(ref - grad_bound)
    outside = np.maximum(low - delta, delta - high)
    residual = np.maximum(np.abs(delta - _adam_delta(g)), np.abs(ref_delta - _adam_delta(ref)))
    max_residual = float(residual.max())
    max_outside = float(np.maximum(outside, 0).max())
    idx = np.unravel_index(np.argmax(np.abs(delta - ref_delta)), g.shape)
    leaf["adam"] = {
      "max_formula_error": max_residual,
      "max_outside_gradient_envelope": max_outside,
      "worst_index": list(map(int, idx)),
      "gradients_at_worst": [float(ref[idx]), float(g[idx])],
      "updates_at_worst": [float(ref_delta[idx]), float(delta[idx])],
    }
    # Float32 subtraction of parameters of magnitude up to about one.
    if max_residual > 2e-7 or max_outside > 2e-7:
      failed.append(f"{name}.update")
    metrics[name] = leaf
  rms = float(np.sqrt(update_ss / max(1, elements)))
  limit = 2e-7 + update_rtol * float(np.sqrt(reference_ss / max(1, elements)))
  if rms > limit:
    failed.append("model.update")
  result = {
    "reference": "torch_eager_fp32",
    "leaves": metrics,
    "failed": failed,
    "raw_update_outlier_leaves": raw_outliers,
    "model_update_rms": rms,
    "model_update_limit": limit,
  }
  if failed:
    result["error"] = f"FirstStepMismatch: {len(failed)} gradient/update checks failed: {', '.join(failed)}"
  return result
