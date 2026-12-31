"""One PyTorch projection function under eager, torch.compile, JAX, and Parakeet."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

import parakeet as par
from benchmarks.harness import make_scale_config, time_callable, write_json

SCALE_CONFIGS: dict[str, dict[str, int]] = {
  "default": {
    "proj_m": 1024,
    "proj_k": 128,
    "proj_n": 256,
    "dense_m": 512,
    "dense_k": 384,
    "dense_n": 256,
    "dense_bf16_m": 512,
    "dense_bf16_k": 384,
    "dense_bf16_n": 256,
    "batch_b": 16,
    "batch_m": 64,
    "batch_k": 128,
    "batch_n": 96,
    "batch_bf16_b": 16,
    "batch_bf16_m": 64,
    "batch_bf16_k": 128,
    "batch_bf16_n": 96,
    "vjp_vocab": 4096,
    "vjp_rows": 8192,
    "vjp_feat": 32,
  },
  "suite": {
    "proj_m": 8192,
    "proj_k": 1024,
    "proj_n": 1024,
    "dense_m": 1280,
    "dense_k": 1280,
    "dense_n": 1280,
    "dense_bf16_m": 2048,
    "dense_bf16_k": 2048,
    "dense_bf16_n": 2048,
    "batch_b": 64,
    "batch_m": 128,
    "batch_k": 256,
    "batch_n": 128,
    "batch_bf16_b": 64,
    "batch_bf16_m": 256,
    "batch_bf16_k": 256,
    "batch_bf16_n": 256,
    "vjp_vocab": 16384,
    "vjp_rows": 32768,
    "vjp_feat": 64,
  },
}

# Verified across IEEE-754 float32 GEMM summation orders (PyTorch eager, NumPy
# BLAS, forward/reverse K, 4/8-way split-K, random K): per-element linear error
# is ~2e-6 and averaging 256 tanh outputs reduces the max abs error across all
# 1,024 rows to ~2.8e-8 (~6.9e-8 sequential sum) -- >10x below atol=3e-7 even
# on near-zero rows (min |expected| = 1.08e-4). Keep this strict so any >3e-7
# discrepancy captures a genuine precision, BLAS, or threading bug.
_PROJECTION_RTOL = 5e-5
_PROJECTION_ATOL = 3e-7
_DIAGNOSTIC_ENV_PREFIXES = (
  "OPENBLAS_",
  "MKL_",
  "OMP_",
  "ONEDNN_",
  "DNNL_",
  "MKLDNN_",
  "GOMP_",
  "KMP_",
  "TORCH_",
  "PARAKEET_",
  "BLIS_",
  "VECLIB_",
  "GOTO_",
)


def _parakeet_blas_info():
  from parakeet.backends import blas

  hit = blas.find()
  if hit is None:
    return None
  sgemm, dgemm, ilp64, library = hit
  return {
    "sgemm_addr": hex(sgemm),
    "dgemm_addr": hex(dgemm),
    "ilp64": bool(ilp64),
    "library": library,
  }


def _blas_env_vars():
  return {k: v for k, v in sorted(os.environ.items()) if k.startswith(_DIAGNOSTIC_ENV_PREFIXES)}


def _runtime_diagnostics(device, requested_threads):
  return {
    "device": device,
    "requested_threads": requested_threads,
    "threads": torch.get_num_threads(),
    "torch": str(torch.__version__),
    "torch_config": torch.__config__.show(),
    "float32_matmul_precision": torch.get_float32_matmul_precision(),
    "cpu_capability": torch.backends.cpu.get_cpu_capability(),
    "parakeet_blas": _parakeet_blas_info(),
    "env": _blas_env_vars(),
  }


def _capture_projection_failure(
  arm,
  device,
  requested_threads,
  actual,
  expected,
  args,
  *,
  rtol=_PROJECTION_RTOL,
  atol=_PROJECTION_ATOL,
  stages=None,
  intermediates_source=None,
):
  bad = np.flatnonzero(~np.isclose(actual, expected, rtol=rtol, atol=atol))
  if not len(bad):
    return None
  rows = bad[:16]
  abs_err = np.abs(actual - expected)
  with np.errstate(divide="ignore", invalid="ignore"):
    rel_err = np.where(expected != 0, abs_err / np.abs(expected), np.inf)
  first_row = int(rows[0])
  detail = {
    "error": f"{arm} projection differs from float64 reference on {device}",
    "arm": arm,
    **_runtime_diagnostics(device, requested_threads),
    "tolerance": {"rtol": rtol, "atol": atol},
    "failed_rows": bad.tolist(),
    "captured_rows": rows.tolist(),
    "max_abs_error": float(np.max(abs_err)),
    "max_rel_error": float(np.max(rel_err)),
    "first_failed_row": first_row,
    "first_failed_abs_error": float(abs_err[first_row]),
    "first_failed_rel_error": float(rel_err[first_row]),
    "input": args[0][rows.tolist()].cpu().tolist(),
    "weight": args[1].cpu().tolist(),
    "bias": args[2].cpu().tolist(),
    "mean": actual[rows].tolist(),
    "reference": expected[rows].tolist(),
  }
  if stages is not None:
    linear, activation = (stage.cpu().numpy()[rows] for stage in stages)
    detail["linear"] = linear.tolist()
    detail["activation"] = activation.tolist()
    x_rows64 = args[0][rows.tolist()].cpu().numpy().astype(np.float64)
    w64 = args[1].cpu().numpy().astype(np.float64)
    b64 = args[2].cpu().numpy().astype(np.float64)
    ref_linear = x_rows64 @ w64.T + b64
    ref_tanh_from_linear = np.tanh(linear.astype(np.float64))
    ref_mean_from_act = activation.astype(np.float64).mean(axis=-1)
    detail["stage_max_abs_error"] = {
      "linear_vs_f64": float(np.max(np.abs(linear.astype(np.float64) - ref_linear))),
      "tanh_from_linear_vs_f64": float(np.max(np.abs(activation.astype(np.float64) - ref_tanh_from_linear))),
      "mean_from_activation_vs_f64": float(np.max(np.abs(actual[rows].astype(np.float64) - ref_mean_from_act))),
    }
    if intermediates_source is not None:
      detail["intermediates_source"] = intermediates_source
  return detail


def _projection_stages(x, w, b):
  linear = torch.nn.functional.linear(x, w, b)
  activation = torch.tanh(linear)
  return linear, activation, activation.mean(dim=-1)


def projection(x, w, b):
  return _projection_stages(x, w, b)[-1]


def _strided_view(x):
  return x.T


def hybrid_training(device, repeats, *, cfg=None):
  """Differentiate indexed features with duplicate rows using a PyTorch outer loss."""
  cfg = cfg or SCALE_CONFIGS["default"]
  vocab, n_rows, n_feat = cfg["vjp_vocab"], cfg["vjp_rows"], cfg["vjp_feat"]

  @par.torch_op
  def indexed_gate(x, ids, w):
    return np.tanh(x[ids] * w)

  def eager(x, ids, w):
    return torch.tanh(x[ids] * w)

  gen = torch.Generator().manual_seed(151)
  x = torch.randn((vocab, n_feat), generator=gen).to(device).requires_grad_()
  ids = torch.randint(vocab, (n_rows,), generator=gen).to(device)
  w = torch.randn(n_feat, generator=gen).to(device).requires_grad_()
  dy = torch.randn((n_rows, n_feat), generator=gen).to(device)

  def step(op):
    y = op(x, ids, w)
    return y.detach(), *torch.autograd.grad(y, (x, w), dy)

  expected = step(eager)

  def check(row):
    for got, ref in zip(row, expected, strict=True):
      torch.testing.assert_close(got, ref, rtol=5e-5, atol=5e-4)

  cuda = device == "cuda"
  if cuda:
    from parakeet.backends.cuda import CudaDevice

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
      view = par.from_dlpack(x.detach().T)
      borrowed = torch.from_dlpack(view)
      assert borrowed.data_ptr() == x.data_ptr() and borrowed.stride() == x.T.stride()
      dev = CudaDevice.get()
      before = dev.launches, dev.downloads, dev.uploads
      result = step(indexed_gate)
      assert dev.launches >= before[0] + 2 and (dev.downloads, dev.uploads) == before[1:]
      check(result)
    torch.cuda.current_stream().wait_stream(stream)
  arms = {}
  for label, op in (
    ("Parakeet (compiled VJP)", indexed_gate),
    ("PyTorch eager", eager),
    ("torch.compile", torch.compile(eager, fullgraph=True)),
  ):
    arms[label] = time_callable(
      lambda op=op: step(op), repeats=repeats, sync=torch.cuda.synchronize if cuda else None, check=check
    )
  try:
    import jax
    import jax.numpy as jnp

    jdev = jax.devices("gpu" if cuda else "cpu")[0]
    jx, jids, jw, jdy = jax.device_put(
      (x.detach().cpu().numpy(), ids.detach().cpu().numpy(), w.detach().cpu().numpy(), dy.detach().cpu().numpy()),
      jdev,
    )

    @jax.jit
    def _jx_vjp(xa, idsa, wa, dya):
      y_val, vjp_fn = jax.vjp(lambda xx, ww: jnp.tanh(xx[idsa] * ww), xa, wa)
      gx, gw = vjp_fn(dya)
      return y_val, gx, gw

    expected_np = tuple(ref.detach().cpu().numpy() for ref in expected)

    def check_jax(row):
      for got, ref in zip(row, expected_np, strict=True):
        np.testing.assert_allclose(np.asarray(got), ref, rtol=5e-5, atol=5e-4)

    arms["JAX (jit value_and_grad)"] = time_callable(
      lambda: jax.block_until_ready(_jx_vjp(jx, jids, jw, jdy)), repeats=repeats, check=check_jax
    )
  except ImportError:
    pass
  return {"label": f"Indexed tanh forward and gradients ({n_rows:,} rows × {n_feat} features)", "arms": arms}


def native_transformer(device, repeats):
  """Differentiate the same native nanoGPT module across Parakeet, PyTorch, and JAX."""
  from benchmarks.nanogpt_bench import DEFAULT_CONFIGS, _model_to_pytree, init_gpt, torch_model

  cfg = DEFAULT_CONFIGS["small"]
  initial = init_gpt(cfg)
  model = torch_model(cfg, initial, torch.device(device), use_sdpa=True)
  rng = torch.Generator().manual_seed(603)
  tokens, targets = (torch.randint(cfg.vocab, (cfg.batch, cfg.context), generator=rng).to(device) for _ in range(2))
  mask = torch.ones(cfg.context, cfg.context, device=device, dtype=torch.bool).tril()
  parameters = tuple(model.parameters())

  def step(call):
    loss = call(tokens, targets, mask)
    return loss.detach(), *torch.autograd.grad(loss, parameters)

  expected = step(model)

  def check(out):
    for actual, ref in zip(out, expected, strict=True):
      torch.testing.assert_close(actual, ref, rtol=1e-4, atol=3e-6)

  compiled = par.jit(model)
  residency = {}
  if device == "cuda":
    from parakeet.backends.cuda import CudaDevice
    from parakeet.torch import from_torch, to_torch

    dev = CudaDevice.get()
    for source in (*parameters, tokens, targets, mask):
      if to_torch(from_torch(source.detach())).data_ptr() != source.data_ptr():
        raise AssertionError("native CUDA module input lost its borrowed device storage")

    def parakeet_step():
      before = dev.launches, dev.uploads, dev.downloads
      result = step(compiled)
      launches, uploads, downloads = (
        a - b for a, b in zip((dev.launches, dev.uploads, dev.downloads), before, strict=True)
      )
      if launches <= 0 or uploads or downloads:
        raise AssertionError(
          f"native module forward/backward issued {launches} CUDA launches, {uploads} uploads and {downloads} downloads"
        )
      residency.update(launches=launches, host_to_device=uploads, device_to_host=downloads)
      return result
  else:

    def parakeet_step():
      return step(compiled)

  inductor = torch.compile(model, fullgraph=True)
  arms = {
    name: time_callable(call, repeats=repeats, sync=torch.cuda.synchronize if device == "cuda" else None, check=check)
    for name, call in (
      ("Parakeet (native module)", parakeet_step),
      ("PyTorch eager", lambda: step(model)),
      ("torch.compile", lambda: step(inductor)),
    )
  }
  try:
    import jax
    import jax.numpy as jnp

    jdev = jax.devices("gpu" if device == "cuda" else "cpu")[0]
    head_dim = cfg.width // cfg.heads
    scale = jnp.float32(head_dim**-0.5)
    prec = jax.lax.Precision.HIGHEST

    def _ln(x_in, p):
      mu = jnp.mean(x_in, axis=2, keepdims=True)
      var = jnp.mean((x_in - mu) ** 2, axis=2, keepdims=True)
      return (x_in - mu) / jnp.sqrt(var + jnp.float32(1e-5)) * p["gain"] + p["bias"]

    def _jx_loss(params, tok, tgt, msk):
      x_in = params["wte"][tok] + params["wpe"]
      for b in params["blocks"]:
        nx = _ln(x_in, b["ln1"])
        q = (
          jnp.matmul(nx, b["wq"], precision=prec)
          .reshape(cfg.batch, cfg.context, cfg.heads, head_dim)
          .transpose(0, 2, 1, 3)
        )
        k = (
          jnp.matmul(nx, b["wk"], precision=prec)
          .reshape(cfg.batch, cfg.context, cfg.heads, head_dim)
          .transpose(0, 2, 1, 3)
        )
        v = (
          jnp.matmul(nx, b["wv"], precision=prec)
          .reshape(cfg.batch, cfg.context, cfg.heads, head_dim)
          .transpose(0, 2, 1, 3)
        )
        scores = jnp.where(msk, jnp.matmul(q, k.transpose(0, 1, 3, 2), precision=prec) * scale, jnp.float32(-1e9))
        w_attn = jax.nn.softmax(scores, axis=-1)
        ctx = jnp.matmul(w_attn, v, precision=prec).transpose(0, 2, 1, 3).reshape(cfg.batch, cfg.context, cfg.width)
        x_in = x_in + jnp.matmul(ctx, b["wo"], precision=prec)
        h = jnp.tanh(jnp.matmul(_ln(x_in, b["ln2"]), b["w1"], precision=prec) + b["b1"])
        x_in = x_in + jnp.matmul(h, b["w2"], precision=prec) + b["b2"]
      logits = jnp.matmul(_ln(x_in, params["ln_f"]), params["head"], precision=prec).reshape(-1, cfg.vocab)
      shifted = logits - jnp.max(logits, axis=1, keepdims=True)
      lse = jnp.log(jnp.sum(jnp.exp(shifted), axis=1))
      picked = shifted[jnp.arange(logits.shape[0]), tgt.reshape(-1)]
      return -jnp.mean(picked - lse)

    _jx_vg = jax.jit(jax.value_and_grad(_jx_loss))
    j_params = jax.device_put(_model_to_pytree(initial), jdev)
    j_tok = jax.device_put(tokens.detach().cpu().numpy(), jdev)
    j_tgt = jax.device_put(targets.detach().cpu().numpy(), jdev)
    j_msk = jax.device_put(mask.detach().cpu().numpy(), jdev)
    expected_by_name = {"loss": expected[0].detach().cpu().numpy()}
    for (pname, _), gref in zip(model.named_parameters(), expected[1:], strict=True):
      expected_by_name[pname] = gref.detach().cpu().numpy()

    def _unpack_jax(out):
      lv, g = out
      mapped = {
        "loss": lv,
        "wte": g["wte"],
        "wpe": g["wpe"],
        "head": g["head"],
        "ln_f.gain": g["ln_f"]["gain"],
        "ln_f.bias": g["ln_f"]["bias"],
      }
      for idx, b in enumerate(g["blocks"]):
        mapped[f"blocks.{idx}.ln1.gain"] = b["ln1"]["gain"]
        mapped[f"blocks.{idx}.ln1.bias"] = b["ln1"]["bias"]
        mapped[f"blocks.{idx}.wq"] = b["wq"]
        mapped[f"blocks.{idx}.wk"] = b["wk"]
        mapped[f"blocks.{idx}.wv"] = b["wv"]
        mapped[f"blocks.{idx}.wo"] = b["wo"]
        mapped[f"blocks.{idx}.ln2.gain"] = b["ln2"]["gain"]
        mapped[f"blocks.{idx}.ln2.bias"] = b["ln2"]["bias"]
        mapped[f"blocks.{idx}.w1"] = b["w1"]
        mapped[f"blocks.{idx}.b1"] = b["b1"]
        mapped[f"blocks.{idx}.w2"] = b["w2"]
        mapped[f"blocks.{idx}.b2"] = b["b2"]
      return mapped

    def check_jax(out):
      got_map = _unpack_jax(out)
      assert set(got_map) == set(expected_by_name)
      for name, ref in expected_by_name.items():
        np.testing.assert_allclose(np.asarray(got_map[name]), ref, rtol=1e-4, atol=3e-6, err_msg=f"grad {name}")

    arms["JAX (jit value_and_grad)"] = time_callable(
      lambda: jax.block_until_ready(_jx_vg(j_params, j_tok, j_tgt, j_msk)), repeats=repeats, check=check_jax
    )
  except ImportError:
    pass
  if residency:
    arms["Parakeet (native module)"]["device_activity"] = residency
  return {"label": "Native PyTorch nanoGPT loss and gradients (16 × 64, width 128, 2 blocks)", "arms": arms}


def _product(a, b):
  return a @ b


def half_contractions(device, repeats, *, cfg=None):
  """Verify the native storage, accumulator and dispatch of dense and batched products."""
  from parakeet.torch import from_torch, to_torch

  cfg = cfg or SCALE_CONFIGS["default"]
  generator = torch.Generator().manual_seed(152)
  optimized = par.jit(_product)
  results = {}
  for dtype in (torch.float16, torch.bfloat16):
    is_bf16 = dtype == torch.bfloat16
    dm = cfg["dense_bf16_m"] if is_bf16 else cfg["dense_m"]
    dk = cfg["dense_bf16_k"] if is_bf16 else cfg["dense_k"]
    dn = cfg["dense_bf16_n"] if is_bf16 else cfg["dense_n"]
    bb = cfg["batch_bf16_b"] if is_bf16 else cfg["batch_b"]
    bm = cfg["batch_bf16_m"] if is_bf16 else cfg["batch_m"]
    bk = cfg["batch_bf16_k"] if is_bf16 else cfg["batch_k"]
    bn = cfg["batch_bf16_n"] if is_bf16 else cfg["batch_n"]
    for label, left, right in (
      ("dense", (dm, dk), (dk, dn)),
      ("batched", (bb, bm, bk), (bb, bk, bn)),
    ):
      # Dyadic inputs make the FP32 sums exact, including across reduction orders.
      a, b = (torch.randint(-16, 17, shape, generator=generator).to(dtype) / 32 for shape in (left, right))
      expected = (a.double() @ b.double()).to(dtype).to(device)
      a, b = a.to(device), b.to(device)
      for operand in (a, b):
        alias = to_torch(from_torch(operand))
        if alias.dtype != dtype or alias.data_ptr() != operand.data_ptr():
          raise AssertionError(f"{dtype} contraction copied or reinterpreted an input")
      cuda = device == "cuda"
      if cuda:
        from parakeet.backends.cuda import CudaDevice

        dev = CudaDevice.get()

      def native(a=a, b=b, label=label, dtype=dtype):
        if cuda:
          before = dev.lt_calls, dev.uploads, dev.downloads, dev.launches
        product = optimized(a, b)
        if not cuda:
          return product
        activity = dev.lt_calls - before[0], dev.uploads - before[1], dev.downloads - before[2]
        if not (par.config.blas and par.config.vendor_libs):
          if activity != (0, 0, 0) or dev.launches <= before[3]:
            raise AssertionError(f"{label} {dtype} requires a resident compiled kernel without cuBLASLt or transfers")
        elif activity != (1, 0, 0):
          spec = optimized.specialize(a, b)
          metadata = [k.device.extra.get("tiled", {}) if k.device else {} for k in spec.module.kernels]
          native_desc = getattr(spec.module, "_cu_descs", None)
          descriptors = (
            [(d.dense_gemm, d.is_tiled, d.has_errors, d.n_dims) for d in native_desc[0]] if native_desc else []
          )
          raise AssertionError(
            f"CUDA native runtime={dev._native is not None}, Lt loaded={getattr(dev._native, 'lt', None) is not None}, "
            f"toolkit error={getattr(dev._native, 'lt_error', None)}, planned storage={[m.get('gemm_storage') for m in metadata]}, descriptors={descriptors}. "
            f"{label} {dtype} requires one resident cuBLASLt contraction: "
            f"observed {dev.lt_calls - before[0]} calls, "
            f"{dev.uploads - before[1]} uploads, {dev.downloads - before[2]} downloads"
          )
        return product

      torch.compiler.reset()
      compiled_prod = torch.compile(_product, fullgraph=True)
      arms = {
        name: time_callable(
          fn,
          repeats=repeats,
          sync=torch.cuda.synchronize if cuda else None,
          check=lambda out, exp=expected: torch.testing.assert_close(out, exp, rtol=0, atol=0),
        )
        for name, fn in (
          ("Parakeet", native),
          ("PyTorch matmul", lambda a=a, b=b: a @ b),
          ("torch.compile", lambda a=a, b=b, c=compiled_prod: c(a, b)),
        )
      }
      try:
        import jax
        import jax.numpy as jnp

        jdev = jax.devices("gpu" if cuda else "cpu")[0]
        jdtype = jnp.float16 if dtype == torch.float16 else jnp.bfloat16
        ja = jax.device_put(jnp.asarray(a.float().cpu().numpy(), dtype=jdtype), jdev)
        jb = jax.device_put(jnp.asarray(b.float().cpu().numpy(), dtype=jdtype), jdev)
        expected_f32 = expected.float().cpu().numpy()

        @jax.jit
        def _jx_prod(lhs, rhs, out_dtype=jdtype):
          return jnp.matmul(lhs, rhs, precision=jax.lax.Precision.HIGHEST, preferred_element_type=jnp.float32).astype(
            out_dtype
          )

        arms["JAX (jit)"] = time_callable(
          lambda fn=_jx_prod, lhs=ja, rhs=jb: jax.block_until_ready(fn(lhs, rhs)),
          repeats=repeats,
          check=lambda out, exp=expected_f32: np.testing.assert_allclose(
            np.asarray(out.astype(jnp.float32)), exp, rtol=0, atol=0
          ),
        )
      except ImportError:
        pass
      fmt = str(dtype).split(".")[-1]
      geometry = " × ".join(map(str, (*left, right[-1])))
      results[f"{label}_{fmt}"] = {"label": f"{fmt} {label} product ({geometry})", "arms": arms}
  return results


def run(device, threads, repeats, *, failure_output=None, scale: str = "default"):
  cfg = make_scale_config(scale, SCALE_CONFIGS)
  torch.set_num_threads(threads)
  torch.set_float32_matmul_precision("highest")
  rng = np.random.default_rng(146)
  pm, pk_dim, pn = cfg["proj_m"], cfg["proj_k"], cfg["proj_n"]
  denom = np.float32(12) if scale == "default" else np.float32(np.sqrt(pk_dim))
  x = rng.standard_normal((pm, pk_dim), dtype=np.float32)
  weight = rng.standard_normal((pn, pk_dim), dtype=np.float32) / denom
  bias = rng.standard_normal(pn, dtype=np.float32)
  expected = np.tanh(x.astype("d") @ weight.T + bias).mean(axis=-1)
  args = tuple(torch.from_numpy(a).to(device) for a in (x, weight, bias))
  cuda = device == "cuda"
  sync = torch.cuda.synchronize if cuda else None

  # Keep the actual first eager intermediates until its numerical check finishes.
  # A second eager evaluation can conceal an intermittent backend discrepancy.
  eager_stages = []
  checked_eager = False

  def first_eager():
    if checked_eager:
      return projection(*args)
    linear, tanh, result = _projection_stages(*args)
    eager_stages.extend((linear, tanh))
    return result

  def check(value, arm):
    if not isinstance(value, torch.Tensor) or value.device.type != device or value.dtype != torch.float32:
      raise AssertionError("compiled tensor output has the wrong framework, device or dtype")
    nonlocal checked_eager
    actual = value.cpu().numpy()
    bad = np.flatnonzero(~np.isclose(actual, expected, rtol=_PROJECTION_RTOL, atol=_PROJECTION_ATOL))
    err_detail = ""
    if len(bad):
      stages = None
      intermediates_source = None
      if arm == "PyTorch eager" and eager_stages:
        stages = tuple(eager_stages)
        intermediates_source = "same_call"
      else:
        try:
          if arm.startswith("Parakeet"):
            linear, activation, _ = par.jit(_projection_stages)(*args)
          elif arm == "torch.compile":
            linear, activation, _ = torch.compile(_projection_stages, fullgraph=True)(*args)
          else:
            linear, activation, _ = _projection_stages(*args)
          stages = (linear, activation)
          intermediates_source = "recomputed_stages"
        except Exception:  # noqa: BLE001
          stages = None
      # Store the exact failing rows, stage attributions, and BLAS/oneDNN config before cleanup.
      detail = _capture_projection_failure(
        arm,
        device,
        threads,
        actual,
        expected,
        args,
        stages=stages,
        intermediates_source=intermediates_source,
      )
      if detail is not None:
        if failure_output is not None:
          write_json(failure_output, {"workloads": {"projection": {"arms": {arm: detail}}}})
        stage_errs = detail.get("stage_max_abs_error")
        if stage_errs is not None:
          err_detail = (
            f" (stage_max_abs_error: linear={stage_errs['linear_vs_f64']:.3e}, "
            f"tanh={stage_errs['tanh_from_linear_vs_f64']:.3e}, "
            f"mean={stage_errs['mean_from_activation_vs_f64']:.3e}, "
            f"source={detail.get('intermediates_source')})"
          )
    if arm == "PyTorch eager":
      checked_eager = True
      eager_stages.clear()
    np.testing.assert_allclose(
      actual,
      expected,
      rtol=_PROJECTION_RTOL,
      atol=_PROJECTION_ATOL,
      err_msg=f"{arm} projection on {device}{err_detail}",
    )

  optimized = par.jit(projection)
  if cuda:
    from parakeet.backends.cuda import CudaDevice
    from parakeet.torch import from_torch, to_torch

    wrapped = from_torch(args[0])
    if to_torch(wrapped).data_ptr() != args[0].data_ptr():
      raise AssertionError("DLPack input was copied")

  def pk():
    if not cuda:
      return optimized(*args)
    dev = CudaDevice.get()
    before = (dev.launches, dev.downloads, dev.uploads)
    out = optimized(*args)
    if dev.launches <= before[0] or (dev.downloads, dev.uploads) != before[1:]:
      raise AssertionError("tensor projection requires resident CUDA execution")
    return out

  from benchmarks.harness import parakeet_only_mode

  parakeet_only = parakeet_only_mode()
  with (
    torch.no_grad(),
    par.options(
      backend="cuda" if cuda else "multicore", num_threads=threads, device_threshold=1, device_fallback="error"
    ),
  ):
    proj_targets = [("Parakeet (native torch.Tensor)", pk)]
    if not parakeet_only:
      compiled = torch.compile(projection, fullgraph=True)
      proj_targets.extend([("PyTorch eager", first_eager), ("torch.compile", lambda: compiled(*args))])
    arms = {
      label: time_callable(f, repeats=repeats, sync=sync, check=lambda value, arm=label: check(value, arm))
      for label, f in proj_targets
    }
    if not parakeet_only:
      try:
        import jax
        import jax.numpy as jnp

        jdev = jax.devices("gpu" if cuda else "cpu")[0]
        jx, jw, jb = jax.device_put((x, weight, bias), jdev)

        @jax.jit
        def _jx_proj(xa, wa, ba):
          return jnp.mean(jnp.tanh(jnp.matmul(xa, wa.T, precision=jax.lax.Precision.HIGHEST) + ba), axis=-1)

        arms["JAX (jit)"] = time_callable(
          lambda: jax.block_until_ready(_jx_proj(jx, jw, jb)),
          repeats=repeats,
          check=lambda out: np.testing.assert_allclose(
            np.asarray(out), expected, rtol=_PROJECTION_RTOL, atol=_PROJECTION_ATOL
          ),
        )
      except ImportError:
        pass
    if cuda:
      stream = torch.cuda.Stream()
      stream.wait_stream(torch.cuda.current_stream())
      with torch.cuda.stream(stream):
        identity = par.jit(_strided_view)(args[0])
        if identity.data_ptr() != args[0].data_ptr() or identity.stride() != args[0].T.stride():
          raise AssertionError("CUDA transposed view lost its shared storage")
        check(pk(), "Parakeet on a secondary CUDA stream")
      torch.cuda.current_stream().wait_stream(stream)
  with par.options(
    backend="cuda" if cuda else "multicore", num_threads=threads, device_threshold=1, device_fallback="error"
  ):
    half = half_contractions(device, repeats, cfg=cfg)
    gradients = hybrid_training(device, repeats, cfg=cfg)
    transformer = native_transformer(device, repeats)
  return {
    "workloads": {
      **half,
      "indexed_vjp": gradients,
      "native_nanogpt": transformer,
      "projection": {"label": f"PyTorch linear, tanh and mean ({pm:,} × {pk_dim} × {pn})", "arms": arms},
    }
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
  parser.add_argument("--scale", choices=tuple(SCALE_CONFIGS), default="default")
  parser.add_argument("--threads", type=int, required=True)
  parser.add_argument("--repeats", type=int, required=True)
  parser.add_argument("--json", type=Path, required=True)
  args = parser.parse_args()
  write_json(args.json, run(args.device, args.threads, args.repeats, failure_output=args.json, scale=args.scale))
