"""One PyTorch projection function under eager, torch.compile and Parakeet."""

import argparse
from pathlib import Path

import numpy as np
import torch

import parakeet as par
from benchmarks.harness import time_callable, write_json


def projection(x, w, b):
  return torch.tanh(torch.nn.functional.linear(x, w, b)).mean(dim=-1)


def _strided_view(x):
  return x.T


def hybrid_training(device, repeats):
  """Differentiate indexed features with duplicate rows using a PyTorch outer loss."""

  @par.torch_op
  def indexed_gate(x, ids, w):
    return np.tanh(x[ids] * w)

  def eager(x, ids, w):
    return torch.tanh(x[ids] * w)

  gen = torch.Generator().manual_seed(151)
  x = torch.randn((4096, 32), generator=gen).to(device).requires_grad_()
  ids = torch.randint(4096, (8192,), generator=gen).to(device)
  w = torch.randn(32, generator=gen).to(device).requires_grad_()
  dy = torch.randn((8192, 32), generator=gen).to(device)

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
      lambda: step(op), repeats=repeats, sync=torch.cuda.synchronize if cuda else None, check=check
    )
  return {"label": "Indexed tanh forward and gradients (8,192 rows × 32 features)", "arms": arms}


def run(device, threads, repeats):
  torch.set_num_threads(threads)
  torch.set_float32_matmul_precision("highest")
  rng = np.random.default_rng(146)
  x = rng.standard_normal((1024, 128), dtype=np.float32)
  weight = rng.standard_normal((256, 128), dtype=np.float32) / np.float32(12)
  bias = rng.standard_normal(256, dtype=np.float32)
  expected = np.tanh(x.astype("d") @ weight.T + bias).mean(axis=-1)
  args = tuple(torch.from_numpy(a).to(device) for a in (x, weight, bias))
  cuda = device == "cuda"
  sync = torch.cuda.synchronize if cuda else None

  def check(value):
    if not isinstance(value, torch.Tensor) or value.device.type != device or value.dtype != torch.float32:
      raise AssertionError("compiled tensor output has the wrong framework, device or dtype")
    np.testing.assert_allclose(value.cpu().numpy(), expected, rtol=5e-5, atol=3e-7)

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

  with (
    torch.no_grad(),
    par.options(
      backend="cuda" if cuda else "multicore", num_threads=threads, device_threshold=1, device_fallback="error"
    ),
  ):
    compiled = torch.compile(projection, fullgraph=True)
    arms = {
      label: time_callable(f, repeats=repeats, sync=sync, check=check)
      for label, f in (
        ("Parakeet (native torch.Tensor)", pk),
        ("PyTorch eager", lambda: projection(*args)),
        ("torch.compile", lambda: compiled(*args)),
      )
    }
    if cuda:
      stream = torch.cuda.Stream()
      stream.wait_stream(torch.cuda.current_stream())
      with torch.cuda.stream(stream):
        identity = par.jit(_strided_view)(args[0])
        if identity.data_ptr() != args[0].data_ptr() or identity.stride() != args[0].T.stride():
          raise AssertionError("CUDA transposed view lost its shared storage")
        check(pk())
      torch.cuda.current_stream().wait_stream(stream)
  with par.options(
    backend="cuda" if cuda else "multicore", num_threads=threads, device_threshold=1, device_fallback="error"
  ):
    gradients = hybrid_training(device, repeats)
  return {
    "workloads": {
      "indexed_vjp": gradients,
      "projection": {"label": "PyTorch linear, tanh and mean (1,024 × 128 × 256)", "arms": arms},
    }
  }


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
  parser.add_argument("--threads", type=int, required=True)
  parser.add_argument("--repeats", type=int, required=True)
  parser.add_argument("--json", type=Path, required=True)
  args = parser.parse_args()
  write_json(args.json, run(args.device, args.threads, args.repeats))
