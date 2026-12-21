"""Benchmark histogram GBDT tree builders: pure BFS vs. adaptive BFS-to-DFS vs. libraries.

Compares both Parakeet tree-building implementations from ``examples/cudatree_gbdt.py``
(``fit_gbdt_bfs`` and ``fit_cudatree_gbdt``) on single-core and multicore backends
against installed tree libraries (``scikit-learn``, ``lightgbm``, ``xgboost``) on
balanced and skewed datasets.

Run::

    python -m benchmarks.tree_models
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform

import numpy as np

import parakeet as par
from benchmarks.harness import make_scale_config, parakeet_only_mode, time_callable
from examples.cudatree_gbdt import fit_cudatree_gbdt, fit_gbdt_bfs

SCALE_CONFIGS: dict[str, dict[str, int]] = {
  "default": {"n_samples": 50_000, "n_features": 16, "n_bins": 32, "max_depth": 6},
  "suite": {"n_samples": 250_000, "n_features": 32, "n_bins": 32, "max_depth": 6},
}


def make_dataset(n_samples: int, n_features: int, n_bins: int, *, skewed: bool = False, seed: int = 0):
  rng = np.random.default_rng(seed)
  if skewed:
    raw = rng.pareto(1.8, size=(n_samples, n_features))
    X_bin = np.clip((raw * 4.0).astype(np.int32), 0, n_bins - 1)
  else:
    X_bin = rng.integers(0, n_bins, size=(n_samples, n_features), dtype=np.int32)
  y = (
    0.8 * (X_bin[:, 0] > (n_bins // 2)).astype(np.float32)
    - 0.5 * (X_bin[:, 1] < (n_bins // 3)).astype(np.float32)
    + 0.3 * ((X_bin[:, 2] > 10) & (X_bin[:, 3] < 20)).astype(np.float32)
    + 0.1 * rng.standard_normal(n_samples).astype(np.float32)
  )
  return X_bin, y, -y, np.ones(n_samples, dtype=np.float32)


def _checked_predictions(X, y, predictions):
  predictions = np.asarray(predictions)
  assert predictions.shape == (len(X),) and np.isfinite(predictions).all()
  mse = float(np.mean((predictions - y) ** 2))
  assert mse < float(np.var(y)), "trained tree did not improve on a constant predictor"
  return mse


def _check_tree(X, y, tree, depth):
  feature, threshold, left, right, value = map(np.asarray, tree)
  rows = np.arange(len(X))
  nodes = np.zeros(len(X), dtype=np.int64)
  for _ in range(depth):
    active = feature[nodes] >= 0
    current = nodes[active]
    f = feature[current]
    assert np.all(f < X.shape[1])
    choice = np.where(X[rows[active], f] <= threshold[current], left[current], right[current])
    assert np.all((choice >= 0) & (choice < len(value)))
    nodes[active] = choice
  assert np.all(feature[nodes] == -1)
  leaves, inv, count = np.unique(nodes, return_inverse=True, return_counts=True)
  # Unit Hessians, squared error and L2 penalty one yield this Newton leaf value.
  expected = np.bincount(inv, weights=y) / (count + 1)
  np.testing.assert_allclose(value[leaves], expected, rtol=3e-4, atol=2e-5)
  return _checked_predictions(X, y, value[nodes])


def _parakeet_arms(X, y, grads, hess, n_bins, depth, reps, device):

  sync = None
  if device == "cuda":
    import cupy as cp

    from parakeet.backends.cuda import CudaDevice

    gpu = CudaDevice.get()
    sync = cp.cuda.Stream.null.synchronize
  arms = {}
  for name, fit in (("pure BFS", fit_gbdt_bfs), ("BFS->DFS", fit_cudatree_gbdt)):
    for backend in ("cuda",) if device == "cuda" else ("c", "multicore"):
      launches = []
      quality = []

      def run():
        before = gpu.launches if device == "cuda" else 0
        tree = fit(X, grads, hess, n_bins, depth, _backend=backend)
        if device == "cuda":
          launches.append(gpu.launches - before)
          if launches[-1] <= 0:
            raise AssertionError("CUDA tree training issued no kernel")
        return tree

      def check(tree):
        quality.append(_check_tree(X, y, tree, depth))

      label = {"c": f"Parakeet ({name}, 1T)", "multicore": f"Parakeet ({name})", "cuda": f"Parakeet ({name})"}[backend]
      try:
        with par.options(device_fallback="error", device_threshold=1):
          stats = time_callable(run, repeats=reps, sync=sync, check=check)
        stats["mse"] = quality[0]
        if launches:
          stats["launches_per_sample"] = launches[-reps:]
      except Exception as exc:
        import traceback

        stats = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
      arms[label] = stats
  return arms


def _cuda_xgboost(X, y, n_bins, depth, reps):
  import cupy as cp
  import xgboost as xgb

  if not xgb.build_info().get("USE_CUDA"):
    raise RuntimeError("XGBoost was built without CUDA")
  data = xgb.QuantileDMatrix(cp.asarray(X), label=cp.asarray(y), max_bin=n_bins)
  params = dict(device="cuda", tree_method="hist", max_depth=depth, max_bin=n_bins, eta=1.0, base_score=0.0)
  quality = []

  def check(booster):
    cfg = json.loads(booster.save_config())
    assert cfg["learner"]["generic_param"]["device"].startswith("cuda")
    quality.append(_checked_predictions(X, y, booster.predict(data)))

  stats = time_callable(
    lambda: xgb.train(params, data, num_boost_round=1), repeats=reps, sync=cp.cuda.Stream.null.synchronize, check=check
  )
  stats["mse"] = quality[0]
  return stats


def _catboost_arm(X, y, n_bins, depth, reps, device):
  from catboost import CatBoostRegressor

  X_f = X.astype(np.float32)
  sync = None
  if device == "cuda":
    import cupy as cp

    sync = cp.cuda.Stream.null.synchronize
  params = dict(
    iterations=1,
    depth=depth,
    border_count=n_bins,
    l2_leaf_reg=1.0,
    learning_rate=1.0,
    loss_function="RMSE",
    task_type="GPU" if device == "cuda" else "CPU",
    verbose=False,
    allow_writing_files=False,
  )
  if device != "cuda":
    params["thread_count"] = int(os.environ.get("PARAKEET_NUM_THREADS") or os.cpu_count() or 1)
  quality = []

  def fit_once():
    model = CatBoostRegressor(**params)
    model.fit(X_f, y)
    return model

  stats = time_callable(
    fit_once,
    repeats=reps,
    sync=sync,
    check=lambda model: quality.append(_checked_predictions(X_f, y, model.predict(X_f))),
  )
  stats["mse"] = quality[0]
  return stats


def run_benchmark(
  n_samples: int = 50_000,
  n_features: int = 16,
  n_bins: int = 32,
  max_depth: int = 6,
  reps: int = 9,
  json_out: str | None = None,
  device="cpu",
  scale: str | None = None,
):
  if scale is not None:
    cfg = make_scale_config(scale, SCALE_CONFIGS)
    n_samples = cfg["n_samples"]
    n_features = cfg["n_features"]
    n_bins = cfg["n_bins"]
    max_depth = cfg["max_depth"]
  report = {
    "machine": f"{platform.machine()} / {platform.system()} ({os.cpu_count()} cores)",
    "device": device,
    "scale": scale or "default",
    "n_samples": n_samples,
    "n_features": n_features,
    "n_bins": n_bins,
    "max_depth": max_depth,
    "repeats": reps,
    "datasets": {},
  }
  parakeet_only = parakeet_only_mode()
  for label, skewed in (("balanced", False), ("skewed", True)):
    X_bin, y, grads, hess = make_dataset(n_samples, n_features, n_bins, skewed=skewed)
    arms = _parakeet_arms(X_bin, y, grads, hess, n_bins, max_depth, reps, device)
    if parakeet_only:
      report["datasets"][label] = arms
      continue
    if device == "cuda":
      try:
        arms["XGBoost (CUDA hist, 1 tree)"] = _cuda_xgboost(X_bin, y, n_bins, max_depth, reps)
      except Exception as exc:
        arms["XGBoost (CUDA hist, 1 tree)"] = {"error": f"{type(exc).__name__}: {exc}"}
      try:
        import catboost  # noqa: F401

        arms["CatBoost (CUDA, 1 tree)"] = _catboost_arm(X_bin, y, n_bins, max_depth, reps, "cuda")
      except ImportError:
        pass
      except Exception as exc:
        arms["CatBoost (CUDA, 1 tree)"] = {"error": f"{type(exc).__name__}: {exc}"}
      report["datasets"][label] = arms
      continue

    X_f = X_bin.astype(np.float32)
    try:
      import catboost  # noqa: F401

      arms["CatBoost (CPU, 1 tree)"] = _catboost_arm(X_bin, y, n_bins, max_depth, reps, "cpu")
    except ImportError:
      pass
    except Exception as exc:
      arms["CatBoost (CPU, 1 tree)"] = {"error": f"{type(exc).__name__}: {exc}"}
    try:
      from sklearn.ensemble import HistGradientBoostingRegressor

      est = HistGradientBoostingRegressor(
        learning_rate=1.0, max_iter=1, max_depth=max_depth, max_bins=n_bins, l2_regularization=1.0
      )
      st = time_callable(
        lambda: est.fit(X_f, y), repeats=reps, check=lambda model: _checked_predictions(X_f, y, model.predict(X_f))
      )
      arms["scikit-learn (HistGB)"] = st
      print(f"  scikit-learn HistGB           : median={st['median_ms']:7.2f} ms  IQR={st['iqr_ms']:5.2f} ms")
    except ImportError:
      pass

    try:
      import lightgbm as lgb

      ds = lgb.Dataset(X_f, label=y, free_raw_data=False)
      params = {
        "objective": "regression",
        "max_depth": max_depth,
        "max_bin": n_bins,
        "learning_rate": 1.0,
        "lambda_l2": 1.0,
        "num_leaves": 2**max_depth,
        "verbose": -1,
      }
      st = time_callable(
        lambda: lgb.train(params, ds, num_boost_round=1),
        repeats=reps,
        check=lambda model: _checked_predictions(X_f, y, model.predict(X_f)),
      )
      arms["LightGBM (1 tree)"] = st
      print(f"  LightGBM (1 tree)             : median={st['median_ms']:7.2f} ms  IQR={st['iqr_ms']:5.2f} ms")
    except ImportError:
      pass

    try:
      import xgboost as xgb

      dmat = xgb.DMatrix(X_f, label=y)
      params = {
        "tree_method": "hist",
        "max_depth": max_depth,
        "max_bin": n_bins,
        "eta": 1.0,
        "base_score": 0.0,
        "verbosity": 0,
      }
      st = time_callable(
        lambda: xgb.train(params, dmat, num_boost_round=1),
        repeats=reps,
        check=lambda model: _checked_predictions(X_f, y, model.predict(dmat)),
      )
      arms["XGBoost (hist, 1 tree)"] = st
      print(f"  XGBoost hist (1 tree)         : median={st['median_ms']:7.2f} ms  IQR={st['iqr_ms']:5.2f} ms")
    except ImportError:
      pass

    report["datasets"][label] = arms

  if json_out:
    p = pathlib.Path(json_out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote JSON -> {p}")
  return report


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--json", default=None)
  ap.add_argument("--repeats", type=int, default=5)
  ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
  ap.add_argument("--scale", choices=tuple(SCALE_CONFIGS), default=None)
  ap.add_argument("--threads", type=int, default=None)
  args = ap.parse_args()
  if args.threads is not None:
    os.environ["PARAKEET_NUM_THREADS"] = str(args.threads)
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    par.config.num_threads = args.threads
  run_benchmark(reps=args.repeats, json_out=args.json, device=args.device, scale=args.scale)
